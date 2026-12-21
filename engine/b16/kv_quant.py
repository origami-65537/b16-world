# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""KV-cache quantization Triton kernels and fallback wrappers."""

import torch

from .triton_compat import _HAS_TRITON, tl, triton

if _HAS_TRITON:
    from triton.language.extra import libdevice as _ld

    @triton.jit
    def _v_chan_amax_kernel(v_ptr, out_ptr, L, H, D, SEG,
                            BL: tl.constexpr, BD: tl.constexpr):
        # per-channel amax over a slice of the sequence for [B,L,H,D];
        # results merged with atomic_max (max is exact — same value as the
        # serial reduction). ``out`` must be pre-zeroed.
        b = tl.program_id(0)
        h = tl.program_id(1)
        s = tl.program_id(2)
        rd = tl.arange(0, BD)
        acc = tl.zeros((BD,), dtype=tl.float32)
        for l0 in range(s * SEG, tl.minimum((s + 1) * SEG, L), BL):
            rl = l0 + tl.arange(0, BL)
            x = tl.load(v_ptr + b * L * H * D + rl[:, None] * H * D
                        + h * D + rd[None, :], mask=rl[:, None] < L, other=0.)
            acc = tl.maximum(acc, tl.max(tl.abs(x.to(tl.float32)), axis=0))
        tl.atomic_max(out_ptr + b * H * D + h * D + rd, acc, mask=rd < D)

    @triton.jit
    def _amax_to_scale_kernel(amax_ptr, out_ptr, N,
                              SCALE_MAX: tl.constexpr, BN: tl.constexpr):
        i = tl.program_id(0) * BN + tl.arange(0, BN)
        a = tl.load(amax_ptr + i, mask=i < N, other=0.)
        tl.store(out_ptr + i, tl.maximum(a, 1e-12) / SCALE_MAX, mask=i < N)

    @triton.jit
    def _v_tppq_kernel(v_ptr, va_ptr, out_ptr, L, H, D, P,
                       VSB, VSS, VSH,
                       SCALE_MAX: tl.constexpr,
                       BD: tl.constexpr, BT: tl.constexpr):
        # NHD [B,L,H,D] -> [B,D,H,P] fp8, tokens permuted inside 16-groups:
        # out pos j of group g holds token g*16 + PERM[j], zero-padded.
        # BT tokens per program widen the store rows from 16B to BT bytes.
        # va is the raw per-channel amax; the scale is divided out inline
        # (saves a separate amax->scale kernel).
        b = tl.program_id(0)
        h = tl.program_id(1)
        g = tl.program_id(2)
        rj = tl.arange(0, BT)
        rd = tl.arange(0, BD)
        perm = ((rj % 16 // 2 & 1) * 8) + (rj % 16 // 2 & 6) + (rj % 16 & 1)
        rt = g * BT + (rj // 16) * 16 + perm
        vs = tl.maximum(tl.load(va_ptr + b * H * D + h * D + rd),
                        1e-12) / SCALE_MAX
        x = tl.load(v_ptr + b * VSB + rt[:, None] * VSS + h * VSH
                    + rd[None, :], mask=rt[:, None] < L, other=0.)
        q = tl.trans((x.to(tl.float32) / vs[None, :]).to(tl.float8e4nv))
        tl.store(out_ptr + b * D * H * P + rd[:, None] * H * P + h * P
                 + g * BT + rj[None, :], q)

    @triton.jit
    def _k_quant_write_kernel(k_ptr, out_ptr, ks_ptr, L, CAP, H, D, NB, OFF,
                              KSB, KSS, KSH,
                              BLKK: tl.constexpr, BD: tl.constexpr):
        """Sage per-block K int8 quantization written directly into cache."""
        b = tl.program_id(0)
        h = tl.program_id(1)
        p = tl.program_id(2)
        rtk = p * BLKK + tl.arange(0, BLKK)
        rd = tl.arange(0, BD)
        xk = tl.load(k_ptr + b * KSB + rtk[:, None] * KSS
                     + h * KSH + rd[None, :], mask=rtk[:, None] < L,
                     other=0.)
        sck = tl.maximum(tl.max(tl.abs(xk.to(tl.float32))), 1e-12) / 127.0
        tl.store(ks_ptr + b * H * NB + h * NB + OFF // BLKK + p, sck)
        qk = _ld.rint(xk.to(tl.float32) / sck)
        opos = (b * CAP * H * D + (OFF + rtk[:, None]) * H * D
                + h * D + rd[None, :])
        tl.store(out_ptr + opos, qk.to(tl.int8), mask=rtk[:, None] < L)

    @triton.jit
    def _k_quant_write_rope_kernel(k_ptr, cos_ptr, sin_ptr, out_ptr, ks_ptr,
                                   L, CAP, H, D, NB, OFF,
                                   KSB, KSS, KSH,
                                   BLKK: tl.constexpr, BD: tl.constexpr):
        """RoPE canonical NHD K in-register, then Sage per-block quantize."""
        b = tl.program_id(0)
        h = tl.program_id(1)
        p = tl.program_id(2)
        rtk = p * BLKK + tl.arange(0, BLKK)
        rd = tl.arange(0, BD)
        rd2 = tl.arange(0, BD // 2)
        valid = rtk < L
        x = tl.load(k_ptr + b * KSB + rtk[:, None] * KSS
                    + h * KSH + rd[None, :], mask=valid[:, None], other=0.)
        x0, x1 = tl.split(tl.reshape(x, (BLKK, BD // 2, 2)))
        cs = tl.load(cos_ptr + rtk[:, None] * (BD // 2) + rd2[None, :],
                     mask=valid[:, None], other=0.)
        sn = tl.load(sin_ptr + rtk[:, None] * (BD // 2) + rd2[None, :],
                     mask=valid[:, None], other=0.)
        yr = (x0 * cs - x1 * sn).to(tl.bfloat16).to(tl.float32)
        yi = (x0 * sn + x1 * cs).to(tl.bfloat16).to(tl.float32)
        xk = tl.interleave(yr, yi)
        sck = tl.maximum(tl.max(tl.abs(xk)), 1e-12) / 127.0
        tl.store(ks_ptr + b * H * NB + h * NB + OFF // BLKK + p, sck)
        qk = _ld.rint(xk / sck)
        opos = (b * CAP * H * D + (OFF + rtk[:, None]) * H * D
                + h * D + rd[None, :])
        tl.store(out_ptr + opos, qk.to(tl.int8), mask=valid[:, None])

    @triton.jit
    def _v_tppq_write_kernel(v_ptr, va_ptr, out_ptr, L, H, D, P, CAP,
                             OFF, VSB, VSS, VSH,
                             SCALE_MAX: tl.constexpr,
                             BD: tl.constexpr, BT: tl.constexpr):
        """V transpose-pad-permute-quantize written directly into cache."""
        b = tl.program_id(0)
        h = tl.program_id(1)
        g = tl.program_id(2)
        rj = tl.arange(0, BT)
        rd = tl.arange(0, BD)
        perm = ((rj % 16 // 2 & 1) * 8) + (rj % 16 // 2 & 6) + (rj % 16 & 1)
        rt = g * BT + (rj // 16) * 16 + perm
        vs = tl.maximum(tl.load(va_ptr + b * H * D + h * D + rd),
                        1e-12) / SCALE_MAX
        x = tl.load(v_ptr + b * VSB + rt[:, None] * VSS + h * VSH
                    + rd[None, :], mask=rt[:, None] < L, other=0.)
        q = tl.trans((x.to(tl.float32) / vs[None, :]).to(tl.float8e4nv))
        opos = (b * D * H * CAP + rd[:, None] * H * CAP + h * CAP
                + OFF + g * BT + rj[None, :])
        tl.store(out_ptr + opos, q)

    @triton.jit
    def _k_quant_ring_kernel(mk_ptr, ck_ptr, out_ptr, ks_ptr,
                             END, W0, N, CAP, H, D, NB, OFF,
                             MSB, MSS, MSH, CSB, CSS, CSH,
                             BLKK: tl.constexpr, BD: tl.constexpr):
        """Quantize aligned blocks around a ring slot without writing master.

        Rows inside ``[W0,W0+N)`` come from the just-computed current chunk;
        boundary rows outside it come from the bf16 master cache."""
        b = tl.program_id(0)
        h = tl.program_id(1)
        p = tl.program_id(2)
        rt = OFF + p * BLKK + tl.arange(0, BLKK)
        rd = tl.arange(0, BD)
        valid = rt < END
        inc = valid & (rt >= W0) & (rt < W0 + N)
        ci = rt - W0
        xm = tl.load(mk_ptr + b * MSB + rt[:, None] * MSS + h * MSH
                     + rd[None, :], mask=(valid & ~inc)[:, None], other=0.)
        xc = tl.load(ck_ptr + b * CSB + ci[:, None] * CSS + h * CSH
                     + rd[None, :], mask=inc[:, None], other=0.)
        xk = tl.where(inc[:, None], xc, xm)
        sck = tl.maximum(tl.max(tl.abs(xk.to(tl.float32))), 1e-12) / 127.0
        tl.store(ks_ptr + b * H * NB + h * NB + OFF // BLKK + p, sck)
        qk = _ld.rint(xk.to(tl.float32) / sck)
        opos = (b * CAP * H * D + rt[:, None] * H * D
                + h * D + rd[None, :])
        tl.store(out_ptr + opos, qk.to(tl.int8), mask=valid[:, None])

    @triton.jit
    def _v_tppq_ring_kernel(mv_ptr, cv_ptr, va_ptr, out_ptr,
                            END, W0, N, H, D, P, CAP, OFF,
                            MSB, MSS, MSH, CSB, CSS, CSH,
                            SCALE_MAX: tl.constexpr,
                            BD: tl.constexpr, BT: tl.constexpr):
        """Ring-source variant of ``_v_tppq_write_kernel``."""
        b = tl.program_id(0)
        h = tl.program_id(1)
        g = tl.program_id(2)
        rj = tl.arange(0, BT)
        rd = tl.arange(0, BD)
        perm = ((rj % 16 // 2 & 1) * 8) + (rj % 16 // 2 & 6) + (rj % 16 & 1)
        rt = OFF + g * BT + (rj // 16) * 16 + perm
        valid = rt < END
        inc = valid & (rt >= W0) & (rt < W0 + N)
        ci = rt - W0
        vs = tl.maximum(tl.load(va_ptr + b * H * D + h * D + rd),
                        1e-12) / SCALE_MAX
        xm = tl.load(mv_ptr + b * MSB + rt[:, None] * MSS + h * MSH
                     + rd[None, :], mask=(valid & ~inc)[:, None], other=0.)
        xc = tl.load(cv_ptr + b * CSB + ci[:, None] * CSS + h * CSH
                     + rd[None, :], mask=inc[:, None], other=0.)
        x = tl.where(inc[:, None], xc, xm)
        q = tl.trans((x.to(tl.float32) / vs[None, :]).to(tl.float8e4nv))
        opos = (b * D * H * CAP + rd[:, None] * H * CAP + h * CAP
                + OFF + g * BT + rj[None, :])
        tl.store(out_ptr + opos, q)

    @triton.jit
    def _k_quant_ring_qmaster_kernel(mk_ptr, ms_ptr, ck_ptr, out_ptr, ks_ptr,
                                     END, W0, N, CAP, H, D, NB, OFF,
                                     MSB, MSS, MSH, MSCB, MSCS,
                                     CSB, CSS, CSH,
                                     FI: tl.constexpr,
                                     BLKK: tl.constexpr, BD: tl.constexpr):
        """Quantize ring blocks whose master rows are compact int8+scale."""
        b = tl.program_id(0)
        h = tl.program_id(1)
        p = tl.program_id(2)
        rt = OFF + p * BLKK + tl.arange(0, BLKK)
        rd = tl.arange(0, BD)
        valid = rt < END
        inc = valid & (rt >= W0) & (rt < W0 + N)
        ci = rt - W0
        qm = tl.load(mk_ptr + b * MSB + rt[:, None] * MSS + h * MSH
                     + rd[None, :], mask=(valid & ~inc)[:, None], other=0)
        ms = tl.load(ms_ptr + b * MSCB + rt * MSCS + h,
                     mask=valid & ~inc, other=0.)
        xm = (qm.to(tl.float32) * ms[:, None]).to(tl.bfloat16).to(tl.float32)
        xc = tl.load(ck_ptr + b * CSB + ci[:, None] * CSS + h * CSH
                     + rd[None, :], mask=inc[:, None], other=0.)
        xk = tl.where(inc[:, None], xc, xm)
        sck = tl.maximum(tl.max(tl.abs(xk.to(tl.float32))), 1e-12) / 127.0
        tl.store(ks_ptr + b * H * NB + h * NB + OFF // BLKK + p, sck)
        qk = _ld.rint(xk.to(tl.float32) / sck)
        if FI:
            opos = (b * H * CAP * D + h * CAP * D
                    + rt[:, None] * D + rd[None, :])
        else:
            opos = (b * CAP * H * D + rt[:, None] * H * D
                    + h * D + rd[None, :])
        tl.store(out_ptr + opos, qk.to(tl.int8), mask=valid[:, None])

    @triton.jit
    def _k_quant_ring_qmaster_rope_kernel(
            mk_ptr, ms_ptr, ck_ptr, cos_ptr, sin_ptr, out_ptr, ks_ptr,
            END, W0, N, CAP, H, D, NB, OFF,
            MSB, MSS, MSH, MSCB, MSCS,
            CSB, CSS, CSH,
            FI: tl.constexpr,
            BLKK: tl.constexpr, BD: tl.constexpr):
        """Compact-master ring K quantization with current-chunk RoPE fused.

        The current input is canonical pre-RoPE K. Even/odd lanes are rotated
        in-register and rounded through bf16 exactly like the standalone rope
        kernel, then block-quantized directly into Sage scratch.
        """
        b = tl.program_id(0)
        h = tl.program_id(1)
        p = tl.program_id(2)
        rt = OFF + p * BLKK + tl.arange(0, BLKK)
        rd = tl.arange(0, BD)
        rd2 = tl.arange(0, BD // 2)
        valid = rt < END
        inc = valid & (rt >= W0) & (rt < W0 + N)
        ci = rt - W0
        nin = valid & ~inc
        # Load both sources contiguously, then split/join the interleaved
        # RoPE pairs in registers. Strided even/odd global accesses are much
        # slower on this part.
        qm = tl.load(mk_ptr + b * MSB + rt[:, None] * MSS + h * MSH
                     + rd[None, :], mask=nin[:, None], other=0)
        ms = tl.load(ms_ptr + b * MSCB + rt * MSCS + h,
                     mask=valid, other=0.)
        xm = (qm.to(tl.float32) * ms[:, None]).to(tl.bfloat16).to(tl.float32)
        xc = tl.load(ck_ptr + b * CSB + ci[:, None] * CSS + h * CSH
                     + rd[None, :], mask=inc[:, None], other=0.).to(tl.float32)
        x0, x1 = tl.split(tl.reshape(xc, (BLKK, BD // 2, 2)))
        cs = tl.load(cos_ptr + ci[:, None] * (BD // 2) + rd2[None, :],
                     mask=inc[:, None], other=0.)
        sn = tl.load(sin_ptr + ci[:, None] * (BD // 2) + rd2[None, :],
                     mask=inc[:, None], other=0.)
        yr = (x0 * cs - x1 * sn).to(tl.bfloat16).to(tl.float32)
        yi = (x0 * sn + x1 * cs).to(tl.bfloat16).to(tl.float32)
        xr = tl.interleave(yr, yi)
        xk = tl.where(inc[:, None], xr, xm)
        sck = tl.maximum(tl.max(tl.abs(xk)), 1e-12) / 127.0
        tl.store(ks_ptr + b * H * NB + h * NB + OFF // BLKK + p, sck)
        qk = _ld.rint(xk / sck)
        if FI:
            opos = (b * H * CAP * D + h * CAP * D
                    + rt[:, None] * D + rd[None, :])
        else:
            opos = (b * CAP * H * D + rt[:, None] * H * D
                    + h * D + rd[None, :])
        tl.store(out_ptr + opos, qk.to(tl.int8), mask=valid[:, None])

    @triton.jit
    def _v_tppq_ring_qmaster_kernel(mv_ptr, ms_ptr, cv_ptr, va_ptr, out_ptr,
                                    END, W0, N, H, D, P, CAP, OFF,
                                    MSB, MSS, MSH, MSCB, MSCS,
                                    CSB, CSS, CSH,
                                    FI: tl.constexpr,
                                    SCALE_MAX: tl.constexpr,
                                    BD: tl.constexpr, BT: tl.constexpr):
        """V ring-source variant whose master rows are compact int8+scale."""
        b = tl.program_id(0)
        h = tl.program_id(1)
        g = tl.program_id(2)
        rj = tl.arange(0, BT)
        rd = tl.arange(0, BD)
        perm = ((rj % 16 // 2 & 1) * 8) + (rj % 16 // 2 & 6) + (rj % 16 & 1)
        rt = OFF + g * BT + (rj // 16) * 16 + perm
        valid = rt < END
        inc = valid & (rt >= W0) & (rt < W0 + N)
        ci = rt - W0
        vs = tl.maximum(tl.load(va_ptr + b * H * D + h * D + rd),
                        1e-12) / SCALE_MAX
        qm = tl.load(mv_ptr + b * MSB + rt[:, None] * MSS + h * MSH
                     + rd[None, :], mask=(valid & ~inc)[:, None], other=0)
        ms = tl.load(ms_ptr + b * MSCB + rt * MSCS + h,
                     mask=valid & ~inc, other=0.)
        xm = (qm.to(tl.float32) * ms[:, None]).to(tl.bfloat16).to(tl.float32)
        xc = tl.load(cv_ptr + b * CSB + ci[:, None] * CSS + h * CSH
                     + rd[None, :], mask=inc[:, None], other=0.)
        x = tl.where(inc[:, None], xc, xm)
        q = tl.trans((x.to(tl.float32) / vs[None, :]).to(tl.float8e4nv))
        if FI:
            opos = (b * H * D * CAP + h * D * CAP
                    + rd[:, None] * CAP + OFF + g * BT + rj[None, :])
        else:
            opos = (b * D * H * CAP + rd[:, None] * H * CAP + h * CAP
                    + OFF + g * BT + rj[None, :])
        tl.store(out_ptr + opos, q)


def kv_quant_write_ring_qmaster(mk8, mks, ck, mv8, mvs, cv,
                                kbuf, sbuf, vbuf, v_amax,
                                off, w0, n, end, scale_max, rope=None,
                                fi_layout=False):
    """Quantize a ring segment from compact int8 master + current bf16.

    With ``rope=(cos, sin)``, ``ck`` is canonical pre-RoPE K and the current
    rows are rotated in the quantization kernel instead of materializing a
    post-RoPE bf16 copy.
    """
    B, CAP, H, D = mk8.shape
    nb = sbuf.shape[-1]
    nblk = (end - off + 63) // 64
    if rope is None:
        _k_quant_ring_qmaster_kernel[(B, H, nblk)](
            mk8, mks, ck, kbuf, sbuf, end, w0, n, CAP, H, D, nb, off,
            mk8.stride(0), mk8.stride(1), mk8.stride(2),
            mks.stride(0), mks.stride(1),
            ck.stride(0), ck.stride(1), ck.stride(2),
            fi_layout, 64, D, num_warps=4)
    else:
        cos, sin = rope
        _k_quant_ring_qmaster_rope_kernel[(B, H, nblk)](
            mk8, mks, ck, cos, sin, kbuf, sbuf, end, w0, n, CAP, H, D,
            nb, off,
            mk8.stride(0), mk8.stride(1), mk8.stride(2),
            mks.stride(0), mks.stride(1),
            ck.stride(0), ck.stride(1), ck.stride(2),
            fi_layout, 64, D, num_warps=4)
    P = nblk * 64
    _v_tppq_ring_qmaster_kernel[(B, H, nblk)](
        mv8, mvs, cv, v_amax, vbuf, end, w0, n, H, D, P, vbuf.shape[-1], off,
        mv8.stride(0), mv8.stride(1), mv8.stride(2),
        mvs.stride(0), mvs.stride(1),
        cv.stride(0), cv.stride(1), cv.stride(2), fi_layout, scale_max,
        D, 64, num_warps=4)

def k_quant_write(k, kbuf, sbuf, off, *, BLKK=64):
    """Quantize NHD K directly into ``kbuf``/``sbuf`` at token ``off``."""
    B, L, H, D = k.shape
    nb = sbuf.shape[-1]
    _k_quant_write_kernel[(B, H, (L + BLKK - 1) // BLKK)](
        k, kbuf, sbuf, L, kbuf.shape[1], H, D, nb, off,
        k.stride(0), k.stride(1), k.stride(2),
        BLKK, D, num_warps=4)

def k_quant_write_rope(k, cos, sin, kbuf, sbuf, off, *, BLKK=64):
    """RoPE canonical NHD K directly into ``kbuf``/``sbuf`` at token ``off``."""
    B, L, H, D = k.shape
    nb = sbuf.shape[-1]
    _k_quant_write_rope_kernel[(B, H, (L + BLKK - 1) // BLKK)](
        k, cos, sin, kbuf, sbuf, L, kbuf.shape[1], H, D, nb, off,
        k.stride(0), k.stride(1), k.stride(2),
        BLKK, D, num_warps=4)

def v_tppq_write(v, vbuf, v_amax, off, scale_max):
    """Quantize NHD V directly into sage's permuted ``vbuf`` at ``off``."""
    B, L, H, D = v.shape
    P = (L + 63) // 64 * 64
    _v_tppq_write_kernel[(B, H, P // 64)](
        v, v_amax, vbuf, L, H, D, P, vbuf.shape[-1], off,
        v.stride(0), v.stride(1), v.stride(2), scale_max,
        D, 64, num_warps=4)

def kv_quant_write_ring(mk, ck, mv, cv, kbuf, sbuf, vbuf, v_amax,
                        off, w0, n, end, scale_max):
    """Directly quantize a ring boundary segment from master+current sources."""
    B, CAP, H, D = mk.shape
    nb = sbuf.shape[-1]
    nblk = (end - off + 63) // 64
    _k_quant_ring_kernel[(B, H, nblk)](
        mk, ck, kbuf, sbuf, end, w0, n, CAP, H, D, nb, off,
        mk.stride(0), mk.stride(1), mk.stride(2),
        ck.stride(0), ck.stride(1), ck.stride(2),
        64, D, num_warps=4)
    P = nblk * 64
    _v_tppq_ring_kernel[(B, H, nblk)](
        mv, cv, v_amax, vbuf, end, w0, n, H, D, P, vbuf.shape[-1], off,
        mv.stride(0), mv.stride(1), mv.stride(2),
        cv.stride(0), cv.stride(1), cv.stride(2), scale_max,
        D, 64, num_warps=4)

def v_channel_scale(v, scale_max):
    """Per-channel quant scale for sage fp8-PV: ``[B,H,D]`` fp32."""
    B, L, H, D = v.shape
    amax = torch.zeros(B, H, D, device=v.device, dtype=torch.float32)
    nsplit = max(1, min(32, L // 128))
    seg = (L + nsplit - 1) // nsplit
    _v_chan_amax_kernel[(B, H, nsplit)](v.contiguous(), amax, L, H, D, seg,
                                        128, triton.next_power_of_2(D),
                                        num_warps=4)
    out = torch.empty(B, H, D, device=v.device, dtype=torch.float32)
    n = B * H * D
    _amax_to_scale_kernel[((n + 1023) // 1024,)](amax, out, n, scale_max,
                                                1024)
    return out

def v_tppq(v, v_amax, scale_max):
    """Transpose-pad-permute-quantize V for the sage sm89 fp8-PV kernel.

    ``v``: ``[B,L,H,D]`` -> ``(v_fp8 [B,D,H,P], v_scale [B,H,D])`` matching
    ``sageattention.quant.per_channel_fp8`` (NHD, smooth_v=False).
    ``v_amax`` is the raw per-channel |v| max (e.g. fused out of
    ``qk_quant``); computed here when not supplied. The kernel writes every
    padded output position, so no zero-init is needed."""
    B, L, H, D = v.shape
    if v.stride(-1) != 1:
        v = v.contiguous()
    if v_amax is None:
        v_amax = v_channel_scale(v, 1.0)
    P = (L + 63) // 64 * 64
    out = torch.empty(B, D, H, P, device=v.device, dtype=torch.float8_e4m3fn)
    _v_tppq_kernel[(B, H, P // 64)](v, v_amax, out, L, H, D, P,
                                    v.stride(0), v.stride(1), v.stride(2),
                                    scale_max, D, 64, num_warps=4)
    return out, v_amax / scale_max
