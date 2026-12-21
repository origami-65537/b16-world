# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Three-axis rotary position embedding tables and application kernels."""

from __future__ import annotations

import warnings

import torch

from . import flags


def rope_table(head_dim, grid_t, grid_h, grid_w, *, theta=10000.0, device=None,
               start_frame=0):
    """3-axis complex rotary frequencies ``[T*H*W, head_dim // 2]``."""
    d2 = head_dim // 2
    d6 = head_dim // 6
    sizes = (d2 - 2 * d6, d6, d6)  # time, height, width pair counts
    freqs = []
    for axis, size in enumerate(sizes):
        n = (grid_t, grid_h, grid_w)[axis]
        i = torch.arange(size, dtype=torch.float64, device=device)
        base = theta ** (-i / size)
        pos = torch.arange(n, dtype=torch.float64, device=device)
        if axis == 0:
            pos = pos + start_frame
        freqs.append(torch.polar(torch.ones(n, size, dtype=torch.float64, device=device),
                                 pos[:, None] * base[None, :]))
    out = torch.empty(grid_t, grid_h, grid_w, d2, dtype=torch.complex128, device=device)
    out[..., :sizes[0]] = freqs[0][:, None, None, :]
    out[..., sizes[0]:sizes[0] + sizes[1]] = freqs[1][None, :, None, :]
    out[..., sizes[0] + sizes[1]:] = freqs[2][None, None, :, :]
    return out.reshape(grid_t * grid_h * grid_w, d2)


def rope_cs(freqs):
    """Complex rope table -> ``(cos, sin)`` fp32 tensors ``[seq, head_dim//2]``."""
    return freqs.real.float(), freqs.imag.float()


def _apply_rope(x, cs):
    """``x``: [..., seq, heads, head_dim]; ``cs``: (cos, sin) ``[seq, d//2]`` fp32."""
    return rope_real(x, cs[0][: x.shape[-3]], cs[1][: x.shape[-3]])


try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    triton = tl = None
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _rope_k(x_ptr, cos_ptr, sin_ptr, out_ptr,
                ROWS: tl.constexpr, TOKENS: tl.constexpr, HD: tl.constexpr,
                D2: tl.constexpr, BL: tl.constexpr):
        # rows are flattened [B*L, H*D]; cos/sin index by token (row % TOKENS)
        pid = tl.program_id(0)
        rows = pid * BL + tl.arange(0, BL)
        l_idx = rows % TOKENS
        mask = rows < ROWS
        offs_d = tl.arange(0, D2)
        c = tl.load(cos_ptr + l_idx[:, None] * D2 + offs_d[None, :],
                    mask=mask[:, None], other=0.)
        s = tl.load(sin_ptr + l_idx[:, None] * D2 + offs_d[None, :],
                    mask=mask[:, None], other=0.)
        for h in tl.static_range(HD):
            base = (rows[:, None] * HD + h) * (D2 * 2)
            xr = tl.load(x_ptr + base + 2 * offs_d[None, :],
                         mask=mask[:, None], other=0.).to(tl.float32)
            xi = tl.load(x_ptr + base + 2 * offs_d[None, :] + 1,
                         mask=mask[:, None], other=0.).to(tl.float32)
            o = base + 2 * offs_d[None, :]
            m = mask[:, None]
            tl.store(out_ptr + o, (xr * c - xi * s).to(x_ptr.dtype.element_ty),
                     mask=m)
            tl.store(out_ptr + o + 1,
                     (xr * s + xi * c).to(x_ptr.dtype.element_ty), mask=m)


def _rope_triton(value, cos, sin):
    """Fused RoPE writing a contiguous output."""
    return torch.ops.b16.rope_apply(value, cos.contiguous(),
                                    sin.contiguous())


if _HAS_TRITON:
    from torch.library import triton_op, wrap_triton

    @triton_op("b16::rope_apply", mutates_args=())
    def _rope_triton_op(value: torch.Tensor, cos: torch.Tensor,
                        sin: torch.Tensor) -> torch.Tensor:
        b, seq, h, d = value.shape
        out = torch.empty(
            (b, seq, h, d), dtype=value.dtype, device=value.device)
        BL = 16
        wrap_triton(_rope_k)[(triton.cdiv(b * seq, BL),)](
            value, cos, sin, out,
            ROWS=b * seq, TOKENS=seq, HD=h, D2=d // 2, BL=BL, num_warps=4)
        return out


def rope_real(value, cos, sin=None):
    """RoPE applied to canonical (pre-RoPE) keys with real arithmetic."""
    if sin is None:  # legacy complex-table call
        cos, sin = cos.real.float(), cos.imag.float()
    if (_HAS_TRITON and value.is_cuda and value.is_contiguous()
            and value.dim() == 4 and cos.shape[0] >= value.shape[-3]
            and not torch.compiler.is_compiling()
            and flags.bool_("B16_ROPE_TRITON")):
        try:
            return _rope_triton(
                value, cos[: value.shape[-3]], sin[: value.shape[-3]])
        except Exception as exc:
            warnings.warn(
                f"Triton RoPE failed; falling back to eager RoPE: {exc}",
                RuntimeWarning, stacklevel=2)
    pairs = value.float().unflatten(-1, (-1, 2))
    shape = ([1] * (pairs.ndim - 4)) + [cos.shape[0], 1, cos.shape[1]]
    cos = cos.to(pairs.dtype).reshape(shape)
    sin = sin.to(pairs.dtype).reshape(shape)
    xr, xi = pairs[..., 0], pairs[..., 1]
    out = torch.stack((xr * cos - xi * sin,
                      xr * sin + xi * cos), dim=-1)
    return out.flatten(-2).to(value.dtype)
