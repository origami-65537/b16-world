# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Small normalization/rescale Triton kernels."""

import torch

from .triton_compat import _HAS_TRITON, tl, triton

if _HAS_TRITON:

    @triton.jit
    def _add_renorm_kernel(n_ptr, m_ptr, out_ptr, S, D,
                           NH: tl.constexpr, HD: tl.constexpr,
                           BS: tl.constexpr):
        # out = renorm_per_head(n + m, ref=n): per (g,s,head) row
        #   x*=(|ref_h|/(|x_h|+eps)) — one fused pass instead of ~5 aten ops.
        g = tl.program_id(0)
        s0 = tl.program_id(1)
        rs = s0 * BS + tl.arange(0, BS)
        rd = tl.arange(0, HD)
        for h in tl.static_range(NH):
            off = g * S * D + rs[:, None] * D + h * HD + rd[None, :]
            n = tl.load(n_ptr + off, mask=rs[:, None] < S, other=0.).to(tl.float32)
            m = tl.load(m_ptr + off, mask=rs[:, None] < S, other=0.).to(tl.float32)
            x = n + m
            nx = tl.sqrt(tl.sum(x * x, axis=1))
            nr = tl.sqrt(tl.sum(n * n, axis=1))
            out = x * (nr / (nx + 1e-6))[:, None]
            tl.store(out_ptr + off, out.to(out_ptr.dtype.element_ty),
                     mask=rs[:, None] < S)

    @triton.jit
    def _add_gscale_kernel(n_ptr, m_ptr, s_ptr, out_ptr, S, D,
                           BS: tl.constexpr, BD: tl.constexpr):
        # out = (n + m) * s — s is a per-group [G,D] scale broadcast over S.
        g = tl.program_id(0)
        s0 = tl.program_id(1)
        rs = s0 * BS + tl.arange(0, BS)
        rd = tl.arange(0, BD)
        off = g * S * D + rs[:, None] * D + rd[None, :]
        msk = (rs[:, None] < S) & (rd[None, :] < D)
        n = tl.load(n_ptr + off, mask=msk, other=0.).to(tl.float32)
        m = tl.load(m_ptr + off, mask=msk, other=0.).to(tl.float32)
        s = tl.load(s_ptr + g * D + rd, mask=rd < D, other=0.).to(tl.float32)
        tl.store(out_ptr + off, ((n + m) * s[None, :]).to(out_ptr.dtype.element_ty),
                 mask=msk)


def add_renorm(n, m, num_heads, head_dim):
    """``renorm_per_head(n + m, ref=n)`` fused: ``[G,S,D]`` bf16."""
    G, S, D = n.shape
    out = torch.empty_like(m)
    _add_renorm_kernel[(G, triton.cdiv(S, 16))](
        n.contiguous(), m.contiguous(), out, S, D, num_heads, head_dim, 16,
        num_warps=4)
    return out

def add_gscale(n, m, gscale):
    """``(n + m) * gscale`` fused: ``[G,S,D]`` with ``gscale`` ``[G,D]``."""
    G, S, D = n.shape
    out = torch.empty_like(n)
    _add_gscale_kernel[(G, triton.cdiv(S, 16))](
        n.contiguous(), m.contiguous(), gscale.contiguous(), out, S, D,
        16, triton.next_power_of_2(D), num_warps=4)
    return out
