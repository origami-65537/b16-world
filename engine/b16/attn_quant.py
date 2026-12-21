# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Attention query/key/value quantization Triton kernels."""

import torch

from .triton_compat import _HAS_TRITON, tl, triton

if _HAS_TRITON:
    from triton.language.extra import libdevice as _ld

    @triton.jit
    def _q_quant_rope_bhsd_kernel(q_ptr, cos_ptr, sin_ptr, q8_ptr, qs_ptr,
                                  L, H, D, NQP,
                                  QSB, QSS, QSH,
                                  WARPQ: tl.constexpr, BD: tl.constexpr):
        """BHSD-output variant of ``_q_quant_rope_kernel``."""
        b = tl.program_id(0)
        h = tl.program_id(1)
        p = tl.program_id(2)
        rt = p * WARPQ + tl.arange(0, WARPQ)
        rd = tl.arange(0, BD)
        rd2 = tl.arange(0, BD // 2)
        valid = rt < L
        x = tl.load(q_ptr + b * QSB + rt[:, None] * QSS + h * QSH
                    + rd[None, :], mask=valid[:, None], other=0.).to(tl.float32)
        x0, x1 = tl.split(tl.reshape(x, (WARPQ, BD // 2, 2)))
        cs = tl.load(cos_ptr + rt[:, None] * (BD // 2) + rd2[None, :],
                     mask=valid[:, None], other=0.)
        sn = tl.load(sin_ptr + rt[:, None] * (BD // 2) + rd2[None, :],
                     mask=valid[:, None], other=0.)
        yr = (x0 * cs - x1 * sn).to(tl.bfloat16).to(tl.float32)
        yi = (x0 * sn + x1 * cs).to(tl.bfloat16).to(tl.float32)
        xr = tl.interleave(yr, yi)
        sc = tl.maximum(tl.max(tl.abs(xr)), 1e-12) / 127.0
        tl.store(qs_ptr + b * H * NQP + h * NQP + p, sc)
        qq = _ld.rint(xr / sc)
        tl.store(q8_ptr + b * H * L * D + h * L * D
                 + rt[:, None] * D + rd[None, :], qq.to(tl.int8),
                 mask=valid[:, None])

    @triton.jit
    def _q_quant_rope_kernel(q_ptr, cos_ptr, sin_ptr, q8_ptr, qs_ptr,
                             L, H, D, NQP,
                             QSB, QSS, QSH,
                             WARPQ: tl.constexpr, BD: tl.constexpr):
        """Sage per-warp q int8 quantization with RoPE fused.

        Input q is canonical pre-RoPE NHD. Rotation is rounded through bf16
        exactly like the standalone rope elementwise kernel, then quantized
        per (32-token warp, head) without materializing post-RoPE bf16 q.
        """
        b = tl.program_id(0)
        h = tl.program_id(1)
        p = tl.program_id(2)
        rt = p * WARPQ + tl.arange(0, WARPQ)
        rd = tl.arange(0, BD)
        rd2 = tl.arange(0, BD // 2)
        valid = rt < L
        x = tl.load(q_ptr + b * QSB + rt[:, None] * QSS + h * QSH
                    + rd[None, :], mask=valid[:, None], other=0.).to(tl.float32)
        x0, x1 = tl.split(tl.reshape(x, (WARPQ, BD // 2, 2)))
        cs = tl.load(cos_ptr + rt[:, None] * (BD // 2) + rd2[None, :],
                     mask=valid[:, None], other=0.)
        sn = tl.load(sin_ptr + rt[:, None] * (BD // 2) + rd2[None, :],
                     mask=valid[:, None], other=0.)
        yr = (x0 * cs - x1 * sn).to(tl.bfloat16).to(tl.float32)
        yi = (x0 * sn + x1 * cs).to(tl.bfloat16).to(tl.float32)
        xr = tl.interleave(yr, yi)
        sc = tl.maximum(tl.max(tl.abs(xr)), 1e-12) / 127.0
        tl.store(qs_ptr + b * H * NQP + h * NQP + p, sc)
        qq = _ld.rint(xr / sc)
        tl.store(q8_ptr + b * L * H * D + rt[:, None] * H * D + h * D
                 + rd[None, :], qq.to(tl.int8), mask=valid[:, None])

    @triton.jit
    def _qk_quant_kernel(q_ptr, k_ptr, q8_ptr, k8_ptr, qs_ptr, ks_ptr,
                         v_ptr, va_ptr, Lq, Lk, Lv, H, D, SEG,
                         QSB, QSS, QSH, KSB, KSS, KSH, VSB, VSS, VSH,
                         BLKQ: tl.constexpr, WARPQ: tl.constexpr,
                         BLKK: tl.constexpr, BD: tl.constexpr):
        """One launch for sage-style per-warp q int8 + per-block k int8.
        pid 0..Gq-1 : q warp-groups (WARPQ tokens each, scale idx
        blk*(BLKQ//WARPQ)+w); pid Gq..Gq+Gk-1 : k BLKK-token blocks;
        pid Gq+Gk.. : v per-channel amax slices (atomic_max into ``va``,
        which must be pre-zeroed; pass v_ptr=null when unused)."""
        b = tl.program_id(0)
        h = tl.program_id(1)
        p = tl.program_id(2)
        nw = BLKQ // WARPQ
        nqb = tl.cdiv(Lq, BLKQ)
        nqp = nqb * nw
        rd = tl.arange(0, BD)
        if p < nqp:
            blk = p // nw
            w = p % nw
            rtq = blk * BLKQ + w * WARPQ + tl.arange(0, WARPQ)
            xq = tl.load(q_ptr + b * QSB + rtq[:, None] * QSS
                        + h * QSH + rd[None, :], mask=rtq[:, None] < Lq,
                        other=0.)
            scq = tl.maximum(tl.max(tl.abs(xq.to(tl.float32))), 1e-12) / 127.0
            tl.store(qs_ptr + b * H * nqp + h * nqp + p, scq)
            qq = _ld.rint(xq.to(tl.float32) / scq)
            tl.store(q8_ptr + b * Lq * H * D + rtq[:, None] * H * D + h * D
                     + rd[None, :], qq.to(tl.int8), mask=rtq[:, None] < Lq)
        else:
            p2 = p - nqp
            nkb = tl.cdiv(Lk, BLKK)
            if p2 < nkb:
                rtk = p2 * BLKK + tl.arange(0, BLKK)
                xk = tl.load(k_ptr + b * KSB + rtk[:, None] * KSS
                            + h * KSH + rd[None, :], mask=rtk[:, None] < Lk,
                            other=0.)
                sck = tl.maximum(tl.max(tl.abs(xk.to(tl.float32))), 1e-12) / 127.0
                tl.store(ks_ptr + b * H * nkb + h * nkb + p2, sck)
                qk = _ld.rint(xk.to(tl.float32) / sck)
                tl.store(k8_ptr + b * Lk * H * D + rtk[:, None] * H * D + h * D
                         + rd[None, :], qk.to(tl.int8), mask=rtk[:, None] < Lk)
            else:
                s = p2 - nkb
                acc = tl.zeros((BD,), dtype=tl.float32)
                for l0 in range(s * SEG, tl.minimum((s + 1) * SEG, Lv), 128):
                    rv = l0 + tl.arange(0, 128)
                    xv = tl.load(v_ptr + b * VSB + rv[:, None] * VSS
                                 + h * VSH + rd[None, :],
                                 mask=rv[:, None] < Lv, other=0.)
                    acc = tl.maximum(acc, tl.max(tl.abs(xv.to(tl.float32)),
                                                 axis=0))
                tl.atomic_max(va_ptr + b * H * D + h * D + rd, acc)


def q_quant_rope_bhsd(q, cos, sin, *, WARPQ=32, BLKQ=128):
    """Sage/FlashInfer per-warp q quantization with RoPE fused.

    Input is canonical pre-RoPE NHD; output int8 is contiguous BHSD as
    required by FlashInfer's SM120 block-sparse kernel. Scales keep the
    usual ``[B,H,ceil(L/128)*4]`` layout.
    """
    B, L, H, D = q.shape
    if q.stride(-1) != 1:
        q = q.contiguous()
    q8 = torch.empty((B, H, L, D), device=q.device, dtype=torch.int8)
    nqp = ((L + BLKQ - 1) // BLKQ) * (BLKQ // WARPQ)
    qs = torch.empty((B, H, nqp), device=q.device, dtype=torch.float32)
    _q_quant_rope_bhsd_kernel[(B, H, nqp)](
        q, cos, sin, q8, qs, L, H, D, nqp,
        q.stride(0), q.stride(1), q.stride(2),
        WARPQ=WARPQ, BD=D, num_warps=4)
    return q8, qs

def q_quant_rope(q, cos, sin, *, WARPQ=32, BLKQ=128):
    """Sage per-warp q quantization with RoPE fused (NHD bf16 input)."""
    B, L, H, D = q.shape
    if q.stride(-1) != 1:
        q = q.contiguous()
    q8 = torch.empty(q.shape, device=q.device, dtype=torch.int8)
    nqp = ((L + BLKQ - 1) // BLKQ) * (BLKQ // WARPQ)
    qs = torch.empty((B, H, nqp), device=q.device, dtype=torch.float32)
    _q_quant_rope_kernel[(B, H, nqp)](
        q, cos, sin, q8, qs, L, H, D, nqp,
        q.stride(0), q.stride(1), q.stride(2),
        WARPQ=WARPQ, BD=D, num_warps=4)
    return q8, qs

def qk_quant(q, k, v=None, *, BLKQ=128, WARPQ=32, BLKK=64, scale_max=448.0):
    """Triton replacement for ``sageattention.quant.per_warp_int8`` (NHD).
    Returns ``(q_int8, q_scale, k_int8, k_scale, v_amax)`` — ``v_amax`` is
    the per-channel |v| max ``[B,H,D]`` when ``v`` is given (fused into the
    same launch), else None."""
    B, Lq, H, D = q.shape
    Lk = k.shape[1]
    q8 = torch.empty(q.shape, device=q.device, dtype=torch.int8)
    k8 = torch.empty(k.shape, device=k.device, dtype=torch.int8)
    nqp = ((Lq + BLKQ - 1) // BLKQ) * (BLKQ // WARPQ)
    nk = (Lk + BLKK - 1) // BLKK
    qs = torch.empty((B, H, nqp), device=q.device, dtype=torch.float32)
    ks = torch.empty((B, H, nk), device=k.device, dtype=torch.float32)
    if v is not None:
        Lv = v.shape[1]
        va = torch.zeros(B, H, D, device=q.device, dtype=torch.float32)
        nvs = max(1, min(32, Lv // 128))
        seg = (Lv + nvs - 1) // nvs
    else:
        Lv, va, nvs, seg = 1, qs, 0, 1
    # Inputs are usually unflattened qkv chunks: rows are strided but the
    # head dimension is contiguous. Pass the strides instead of materializing
    # a full contiguous copy of q/k/v for every attention call.
    if q.stride(-1) != 1 or k.stride(-1) != 1 or (v is not None and v.stride(-1) != 1):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous() if v is not None else None
    vv = q if v is None else v
    _qk_quant_kernel[(B, H, nqp + nk + nvs)](
        q, k, q8, k8, qs, ks, vv, va, Lq, Lk, Lv, H, D, seg,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        vv.stride(0), vv.stride(1), vv.stride(2),
        BLKQ, WARPQ, BLKK, D, num_warps=4)
    return q8, qs, k8, ks, va if v is not None else None
