# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Compact int8 KV-cache Triton kernels and custom-op registrations."""

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    triton = tl = None
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _kvi8q_k(x_ptr, q_ptr, s_ptr, S, T, H, W0, SRC,
                 XB, XS, XH, XD,
                 D: tl.constexpr, BS: tl.constexpr):
        # x: strided [N,S,H,D] bf16 -> contiguous q int8 [N,T,H,D] at row
        # W0+off, s fp32 [N,T,H]; per-(token, head) amax scale. Rows SRC..S
        # of x map to W0+row-SRC.
        pid = tl.program_id(0)
        nh = tl.program_id(1)
        n = nh // H
        h = nh % H
        off = pid * BS + tl.arange(0, BS)
        rs = SRC + off
        m = rs < S
        rd = tl.arange(0, D)
        x = tl.load(x_ptr + n * XB + rs[:, None] * XS + h * XH
                    + rd[None, :] * XD, mask=m[:, None], other=0.).to(tl.float32)
        a = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-8) / 127.0
        dst = W0 + off
        tl.store(s_ptr + n * T * H + dst * H + h, a, mask=m)
        q = tl.minimum(tl.maximum(
            x / a[:, None] + 0.5 * tl.where(x >= 0, 1.0, -1.0),
            -127.0), 127.0).to(tl.int8)
        tl.store(q_ptr + n * T * H * D + dst[:, None] * H * D + h * D
                 + rd[None, :], q, mask=m[:, None])

    @triton.jit
    def _kvi8q_rope_k(x_ptr, cos_ptr, sin_ptr, q_ptr, s_ptr, S, T, H, W0,
                      D2: tl.constexpr, BS: tl.constexpr):
        # x: [N,S,H,2*D2] canonical bf16; rotate interleaved RoPE pairs and
        # write compact int8+scale directly, avoiding a full bf16 rope copy.
        pid = tl.program_id(0)
        nh = tl.program_id(1)
        n = nh // H
        h = nh % H
        off = pid * BS + tl.arange(0, BS)
        m = off < S
        rd = tl.arange(0, D2)
        re = 2 * rd
        base = x_ptr + n * S * H * (2 * D2) + off[:, None] * H * (2 * D2) + h * (2 * D2)
        xr = tl.load(base + re[None, :], mask=m[:, None], other=0.).to(tl.float32)
        xi = tl.load(base + re[None, :] + 1, mask=m[:, None], other=0.).to(tl.float32)
        cs = tl.load(cos_ptr + off[:, None] * D2 + rd[None, :], mask=m[:, None], other=0.)
        sn = tl.load(sin_ptr + off[:, None] * D2 + rd[None, :], mask=m[:, None], other=0.)
        yr = (xr * cs - xi * sn).to(tl.bfloat16).to(tl.float32)
        yi = (xr * sn + xi * cs).to(tl.bfloat16).to(tl.float32)
        a = tl.maximum(tl.maximum(tl.max(tl.abs(yr), axis=1),
                                  tl.max(tl.abs(yi), axis=1)), 1e-8) / 127.0
        dst = W0 + off
        tl.store(s_ptr + n * T * H + dst * H + h, a, mask=m)
        qb = q_ptr + n * T * H * (2 * D2) + dst[:, None] * H * (2 * D2) + h * (2 * D2)
        qr = tl.minimum(tl.maximum(yr / a[:, None] + 0.5 * tl.where(yr >= 0, 1.0, -1.0), -127.0), 127.0).to(tl.int8)
        qi = tl.minimum(tl.maximum(yi / a[:, None] + 0.5 * tl.where(yi >= 0, 1.0, -1.0), -127.0), 127.0).to(tl.int8)
        tl.store(qb + re[None, :], qr, mask=m[:, None])
        tl.store(qb + re[None, :] + 1, qi, mask=m[:, None])

    @triton.jit
    def _kvi8d_k(q_ptr, s_ptr, o_ptr, L, T, H,
                 D: tl.constexpr, BS: tl.constexpr):
        # dequant q int8 [N,T,H,D] + s [N,T,H] -> out bf16 [N,L,H,D]
        pid = tl.program_id(0)
        nh = tl.program_id(1)
        n = nh // H
        h = nh % H
        rs = pid * BS + tl.arange(0, BS)
        m = rs < L
        rd = tl.arange(0, D)
        s = tl.load(s_ptr + n * T * H + rs * H + h, mask=m, other=0.)
        q = tl.load(q_ptr + n * T * H * D + rs[:, None] * H * D + h * D
                    + rd[None, :], mask=m[:, None], other=0.).to(tl.float32)
        tl.store(o_ptr + n * L * H * D + rs[:, None] * H * D + h * D
                 + rd[None, :], (q * s[:, None]).to(tl.bfloat16),
                 mask=m[:, None])

    @triton.jit
    def _kvi8d_gather_k(q_ptr, s_ptr, idx_ptr, o_ptr, L, T, H,
                        D: tl.constexpr, BS: tl.constexpr):
        # dequant selected rows q[idx] -> contiguous bf16 [N,L,H,D]
        pid = tl.program_id(0)
        nh = tl.program_id(1)
        n = nh // H
        h = nh % H
        rs = pid * BS + tl.arange(0, BS)
        m = rs < L
        rd = tl.arange(0, D)
        idx = tl.load(idx_ptr + rs, mask=m, other=0)
        s = tl.load(s_ptr + n * T * H + idx * H + h, mask=m, other=0.)
        q = tl.load(q_ptr + n * T * H * D + idx[:, None] * H * D + h * D
                    + rd[None, :], mask=m[:, None], other=0.).to(tl.float32)
        tl.store(o_ptr + n * L * H * D + rs[:, None] * H * D + h * D
                 + rd[None, :], (q * s[:, None]).to(tl.bfloat16),
                 mask=m[:, None])

    @torch.library.custom_op("b16::kv_gather_read_q", mutates_args=())
    def _kv_gather_read_q(k8b: torch.Tensor, ksb: torch.Tensor,
                          v8b: torch.Tensor, vsb: torch.Tensor,
                          idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather+dequant compact rows ``idx`` to bf16 ``[N,L,H,D]`` K/V."""
        T, H, D = k8b.shape[-3], k8b.shape[-2], k8b.shape[-1]
        N = k8b.numel() // (T * H * D)
        L = idx.shape[0]
        k = torch.empty((N, L, H, D), dtype=torch.bfloat16, device=k8b.device)
        v = torch.empty_like(k)
        grid = (triton.cdiv(L, 64), N * H)
        _kvi8d_gather_k[grid](k8b, ksb, idx, k, L, T, H, D=D, BS=64,
                              num_warps=4)
        _kvi8d_gather_k[grid](v8b, vsb, idx, v, L, T, H, D=D, BS=64,
                              num_warps=4)
        return k, v

    @_kv_gather_read_q.register_fake
    def _kv_gather_read_q_fake(k8b, ksb, v8b, vsb, idx):
        N = k8b.numel() // (k8b.shape[-3] * k8b.shape[-2] * k8b.shape[-1])
        out = torch.empty(
            (N, idx.shape[0], k8b.shape[-2], k8b.shape[-1]),
            dtype=torch.bfloat16, device=k8b.device)
        return out, torch.empty_like(out)

    @torch.library.custom_op("b16::kv_write_q",
                             mutates_args=("k8b", "ksb", "v8b", "vsb"))
    def _kv_write_q(k8b: torch.Tensor, ksb: torch.Tensor, v8b: torch.Tensor,
                    vsb: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    w0: int, src: int) -> None:
        """Quantize ``k``/``v`` [N,S,H,D] to int8+per-token-head scales and
        write rows ``src:`` into the ring at ``w0:`` — the VRAM-compact
        storage path of ``KVCache`` (sage/other kernels still see bf16 after
        ``kv_read_q`` dequant)."""
        T, H, D = k8b.shape[-3], k8b.shape[-2], k8b.shape[-1]
        N = k8b.numel() // (T * H * D)  # all leading dims merged
        S = k.shape[-3]
        BS = 64
        grid = (triton.cdiv(S - src, BS), N * H)
        _kvi8q_k[grid](k, k8b, ksb, S, T, H, w0, src,
                       k.stride(-4), k.stride(-3), k.stride(-2), k.stride(-1),
                       D=D, BS=BS, num_warps=4)
        _kvi8q_k[grid](v, v8b, vsb, S, T, H, w0, src,
                       v.stride(-4), v.stride(-3), v.stride(-2), v.stride(-1),
                       D=D, BS=BS, num_warps=4)

    @_kv_write_q.register_fake
    def _kv_write_q_fake(k8b, ksb, v8b, vsb, k, v, w0, src):
        return None

    @torch.library.custom_op("b16::repair_write_q",
                             mutates_args=("k8b", "ksb", "v8b", "vsb"))
    def _repair_write_q(k8b: torch.Tensor, ksb: torch.Tensor,
                        v8b: torch.Tensor, vsb: torch.Tensor,
                        k: torch.Tensor, v: torch.Tensor,
                        cos: torch.Tensor, sin: torch.Tensor,
                        w0: int) -> None:
        """RoPE canonical K and quantize repaired K/V directly into compact ring."""
        G, S, H, D = k.shape
        T = k8b.shape[-3]
        BS = 4
        grid = (triton.cdiv(S, BS), G * H)
        _kvi8q_rope_k[grid](k, cos, sin, k8b, ksb, S, T, H, w0,
                            D2=D // 2, BS=BS, num_warps=4)
        _kvi8q_k[grid](v, v8b, vsb, S, T, H, w0, 0,
                       v.stride(-4), v.stride(-3), v.stride(-2), v.stride(-1),
                       D=D, BS=BS, num_warps=4)

    @_repair_write_q.register_fake
    def _repair_write_q_fake(k8b, ksb, v8b, vsb, k, v, cos, sin, w0):
        return None

    @torch.library.custom_op("b16::kv_read_q", mutates_args=())
    def _kv_read_q(k8b: torch.Tensor, ksb: torch.Tensor, v8b: torch.Tensor,
                   vsb: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequant the first ``n`` ring rows to bf16 ``[N,n,H,D]`` K/V."""
        T, H, D = k8b.shape[-3], k8b.shape[-2], k8b.shape[-1]
        N = k8b.numel() // (T * H * D)
        k = torch.empty((N, n, H, D), dtype=torch.bfloat16, device=k8b.device)
        v = torch.empty_like(k)
        grid = (triton.cdiv(n, 64), N * H)
        _kvi8d_k[grid](k8b, ksb, k, n, T, H, D=D, BS=64, num_warps=4)
        _kvi8d_k[grid](v8b, vsb, v, n, T, H, D=D, BS=64, num_warps=4)
        return k, v

    @_kv_read_q.register_fake
    def _kv_read_q_fake(k8b, ksb, v8b, vsb, n):
        N = k8b.numel() // (k8b.shape[-3] * k8b.shape[-2] * k8b.shape[-1])
        out = torch.empty(
            (N, n, k8b.shape[-2], k8b.shape[-1]),
            dtype=torch.bfloat16, device=k8b.device)
        return out, torch.empty_like(out)

    @torch.library.custom_op("b16::kv_read_q_into",
                             mutates_args=("kout", "vout"))
    def _kv_read_q_into(k8b: torch.Tensor, ksb: torch.Tensor,
                        v8b: torch.Tensor, vsb: torch.Tensor,
                        kout: torch.Tensor, vout: torch.Tensor,
                        n: int) -> None:
        """Dequant one compact KV layer directly into grouped output rows.

        ``kout``/``vout`` are contiguous ``[n, H*D]`` slices of a grouped
        refiner activation, avoiding the temporary per-layer tensors and the
        later ``torch.stack`` copy.
        """
        T, H, D = k8b.shape[-3], k8b.shape[-2], k8b.shape[-1]
        ko = kout.view(1, n, H, D)
        vo = vout.view(1, n, H, D)
        grid = (triton.cdiv(n, 64), H)
        _kvi8d_k[grid](k8b, ksb, ko, n, T, H, D=D, BS=64, num_warps=4)
        _kvi8d_k[grid](v8b, vsb, vo, n, T, H, D=D, BS=64, num_warps=4)

    @_kv_read_q_into.register_fake
    def _kv_read_q_into_fake(k8b, ksb, v8b, vsb, kout, vout, n):
        return None

    @torch.library.custom_op("b16::canon_quant_q", mutates_args=())
    def _canon_quant_q(k: torch.Tensor, v: torch.Tensor) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize canonical capture K/V [N,S,H,D] to compact int8+scale."""
        N, S, H, D = k.shape
        kq = torch.empty(k.shape, device=k.device, dtype=torch.int8)
        vq = torch.empty(v.shape, device=v.device, dtype=torch.int8)
        ks = torch.empty((N, S, H), dtype=torch.float32, device=k.device)
        vs = torch.empty_like(ks)
        grid = (triton.cdiv(S, 64), N * H)
        _kvi8q_k[grid](k, kq, ks, S, S, H, 0, 0,
                       k.stride(-4), k.stride(-3), k.stride(-2), k.stride(-1),
                       D=D, BS=64, num_warps=4)
        _kvi8q_k[grid](v, vq, vs, S, S, H, 0, 0,
                       v.stride(-4), v.stride(-3), v.stride(-2), v.stride(-1),
                       D=D, BS=64, num_warps=4)
        return kq, ks, vq, vs

    @_canon_quant_q.register_fake
    def _canon_quant_q_fake(k, v):
        N, S, H, D = k.shape
        kq = torch.empty_like(k, dtype=torch.int8)
        vq = torch.empty_like(v, dtype=torch.int8)
        ks = torch.empty((N, S, H), dtype=torch.float32, device=k.device)
        return kq, ks, vq, torch.empty_like(ks)




