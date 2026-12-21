# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Grouped quantized GEMM Triton kernels and fallback wrappers."""

import torch

from .triton_compat import _HAS_TRITON, tl, triton

_WARPS_I8 = 4

if _HAS_TRITON:

    @triton.jit
    def _gmm_fp8_kernel(x_ptr, xs_ptr, w_ptr, ws_ptr, b_ptr, c_ptr, amax_ptr,
                        S, K, N,
                        APPLY_GELU: tl.constexpr, EMIT_AMAX: tl.constexpr,
                        BCAST: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        g = tl.program_id(1)
        nb = tl.cdiv(N, BN)
        pm, pn = pid // nb, pid % nb
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        xs = tl.load(xs_ptr + g)
        ws = tl.load(ws_ptr + g)
        xp = x_ptr + (0 if BCAST else g * S * K) + rm[:, None] * K + rk[None, :]
        wp = w_ptr + g * K * N + rn[None, :] * K + rk[:, None]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kk in range(0, tl.cdiv(K, BK)):
            a = tl.load(xp, mask=rm[:, None] < S, other=0.)
            aq = (a * xs).to(tl.float8e4nv)
            w = tl.load(wp, mask=rn[None, :] < N, other=0.)
            acc += tl.dot(aq, w)
            xp += BK
            wp += BK
        bv = tl.load(b_ptr + g * N + rn, mask=rn < N, other=0.)
        acc = acc * ws + bv[None, :].to(tl.float32)
        if APPLY_GELU:
            inner = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
            acc = 0.5 * acc * (2.0 / (1.0 + tl.exp(-2.0 * inner)))
        if EMIT_AMAX:
            tl.atomic_max(amax_ptr + g, tl.max(tl.abs(acc)))
        tl.store(c_ptr + g * S * N + rm[:, None] * N + rn[None, :],
                 acc.to(tl.bfloat16), mask=(rm[:, None] < S) & (rn[None, :] < N))

    @triton.jit
    def _gmm_i8_kernel(x_ptr, xs_ptr, w_ptr, ws_ptr, b_ptr, c_ptr, amax_ptr,
                       S, K, N,
                       APPLY_GELU: tl.constexpr, EMIT_AMAX: tl.constexpr,
                       BCAST: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                       PREQ: tl.constexpr):
        """int8 twin of ``_gmm_fp8_kernel``: x is quantized in-kernel with
        reciprocal scale ``xs`` (amax -> 127) unless ``PREQ`` (x already
        int8), ``w`` is pre-quantized int8, int32-exact accumulate (~1.6x
        the fp8 path's tensor-core rate)."""
        pid = tl.program_id(0)
        g = tl.program_id(1)
        nb = tl.cdiv(N, BN)
        pm, pn = pid // nb, pid % nb
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        xs = tl.load(xs_ptr + g)
        ws = tl.load(ws_ptr + g)
        xp = x_ptr + (0 if BCAST else g * S * K) + rm[:, None] * K + rk[None, :]
        wp = w_ptr + g * K * N + rn[None, :] * K + rk[:, None]
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for kk in range(0, tl.cdiv(K, BK)):
            if PREQ:
                aq = tl.load(xp, mask=rm[:, None] < S, other=0)
            else:
                a = tl.load(xp, mask=rm[:, None] < S, other=0.)
                aq = tl.minimum(tl.maximum(
                    a.to(tl.float32) * xs + 0.5 * tl.where(a >= 0, 1, -1),
                    -127.0), 127.0).to(tl.int8)
            w = tl.load(wp, mask=rn[None, :] < N, other=0.)
            acc = tl.dot(aq, w, acc, out_dtype=tl.int32)
            xp += BK
            wp += BK
        bv = tl.load(b_ptr + g * N + rn, mask=rn < N, other=0.)
        accf = acc.to(tl.float32) * ws + bv[None, :].to(tl.float32)
        if APPLY_GELU:
            inner = 0.7978845608028654 * (accf + 0.044715 * accf * accf * accf)
            accf = 0.5 * accf * (2.0 / (1.0 + tl.exp(-2.0 * inner)))
        if EMIT_AMAX:
            tl.atomic_max(amax_ptr + g, tl.max(tl.abs(accf)))
        tl.store(c_ptr + g * S * N + rm[:, None] * N + rn[None, :],
                 accf.to(tl.bfloat16), mask=(rm[:, None] < S) & (rn[None, :] < N))

    @triton.jit
    def _gmm_i8_res_kernel(x_ptr, xs_ptr, w_ptr, ws_ptr, b_ptr,
                           n_ptr, gs_ptr, c_ptr, S, K, N,
                           MODE: tl.constexpr,
                           BM: tl.constexpr, BN: tl.constexpr,
                           BK: tl.constexpr):
        """Prequantized int8 grouped GEMM with residual epilogue.

        MODE=1: renorm_per_head(n + gemm, ref=n), requiring BN=head_dim.
        MODE=2: (n + gemm) * per-channel gscale.
        """
        pid = tl.program_id(0)
        g = tl.program_id(1)
        nb = tl.cdiv(N, BN)
        pm, pn = pid // nb, pid % nb
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        ws = tl.load(ws_ptr + g)
        xp = x_ptr + g * S * K + rm[:, None] * K + rk[None, :]
        wp = w_ptr + g * K * N + rn[None, :] * K + rk[:, None]
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for _ in range(0, tl.cdiv(K, BK)):
            aq = tl.load(xp, mask=rm[:, None] < S, other=0)
            w = tl.load(wp, mask=rn[None, :] < N, other=0.)
            acc = tl.dot(aq, w, acc, out_dtype=tl.int32)
            xp += BK
            wp += BK
        bv = tl.load(b_ptr + g * N + rn, mask=rn < N, other=0.)
        accf = acc.to(tl.float32) * ws + bv[None, :].to(tl.float32)
        msk = (rm[:, None] < S) & (rn[None, :] < N)
        off = g * S * N + rm[:, None] * N + rn[None, :]
        n = tl.load(n_ptr + off, mask=msk, other=0.).to(tl.float32)
        y = accf + n
        if MODE == 1:
            nx = tl.sqrt(tl.sum(y * y, axis=1))
            nr = tl.sqrt(tl.sum(n * n, axis=1))
            y = y * (nr / (nx + 1e-6))[:, None]
        else:
            gs = tl.load(gs_ptr + g * N + rn, mask=rn < N, other=0.).to(tl.float32)
            y = y * gs[None, :]
        tl.store(c_ptr + off, y.to(tl.bfloat16), mask=msk)

    @triton.jit
    def _amax_g_kernel(x_ptr, out_ptr, S, K,
                       BM: tl.constexpr, BK: tl.constexpr):
        """Per-layer |x| max over a [G,S,K] tensor via atomic_max."""
        pid = tl.program_id(0)
        g = tl.program_id(1)
        rm = pid * BM + tl.arange(0, BM)
        rk = tl.arange(0, BK)
        m = tl.zeros((BM,), tl.float32)
        xp = x_ptr + g * S * K + rm[:, None] * K + rk[None, :]
        for kk in range(0, tl.cdiv(K, BK)):
            a = tl.load(xp, mask=rm[:, None] < S, other=0.)
            m = tl.maximum(m, tl.max(tl.abs(a.to(tl.float32)), axis=1))
            xp += BK
        tl.atomic_max(out_ptr + g, tl.max(m, axis=0))

    @triton.jit
    def _ln_adaln_kernel(x_ptr, shift_ptr, scale_ptr, out_ptr, amax_ptr,
                         S, K, EPS: tl.constexpr,
                         BM: tl.constexpr, BK: tl.constexpr):
        """out = layer_norm(x) * (1 + scale) + shift per [G,S,K] row + amax emit.

        Loads a whole row block (K <= BK) so mean/var are exact in one pass.
        ``shift``/``scale`` are [G, K]."""
        pid = tl.program_id(0)
        g = tl.program_id(1)
        rm = pid * BM + tl.arange(0, BM)
        rk = tl.arange(0, BK)
        kmask = rk < K
        mmask = rm[:, None] < S
        x = tl.load(x_ptr + g * S * K + rm[:, None] * K + rk[None, :],
                    mask=mmask & kmask[None, :], other=0.).to(tl.float32)
        mean = tl.sum(x, axis=1) / K
        xc = tl.where(kmask[None, :], x - mean[:, None], 0.)
        var = tl.sum(xc * xc, axis=1) / K
        inv = 1.0 / tl.sqrt(var + EPS)
        shift = tl.load(shift_ptr + g * K + rk, mask=kmask, other=0.).to(tl.float32)
        scale = tl.load(scale_ptr + g * K + rk, mask=kmask, other=0.).to(tl.float32)
        out = xc * inv[:, None] * (1.0 + scale[None, :]) + shift[None, :]
        tl.atomic_max(amax_ptr + g, tl.max(tl.abs(out)))
        tl.store(out_ptr + g * S * K + rm[:, None] * K + rk[None, :],
                 out.to(tl.bfloat16), mask=mmask & kmask[None, :])

    @triton.jit
    def _quant_i8_kernel(x_ptr, sa_ptr, out_ptr, G, S, K,
                         BK: tl.constexpr):
        """out[g,s,k] = int8(clamp(round(x[g,s,k]/sa[g]), ±127))."""
        pid = tl.program_id(0)
        g = tl.program_id(1)
        inv = tl.load(sa_ptr + g)
        n = S * K
        off = pid * BK + tl.arange(0, BK)
        m = off < n
        v = tl.load(x_ptr + g * n + off, mask=m, other=0.).to(tl.float32)
        q = tl.minimum(tl.maximum(
            v / inv + 0.5 * tl.where(v >= 0, 1, -1),
            -127.0), 127.0).to(tl.int8)
        tl.store(out_ptr + g * n + off, q, mask=m)

    @triton.jit
    def _quant_i8_cat3_kernel(x1_ptr, x2_ptr, x3_ptr, sa_ptr, out_ptr,
                              G, S, K1, K2, K3, GS1, GS2, GS3,
                              BK: tl.constexpr):
        """out = int8 quant of cat([x1,x2,x3], -1) — one pass, no cat.
        ``GS*`` is each source's group stride (0 for broadcast rows)."""
        pid = tl.program_id(0)
        g = tl.program_id(1)
        inv = tl.load(sa_ptr + g)
        n = S * (K1 + K2 + K3)
        off = pid * BK + tl.arange(0, BK)
        m = off < n
        s = off // (K1 + K2 + K3)
        k = off % (K1 + K2 + K3)
        w1 = k < K1
        w2 = (k >= K1) & (k < K1 + K2)
        p1 = x1_ptr + g * GS1 + s * K1 + k
        p2 = x2_ptr + g * GS2 + s * K2 + k - K1
        p3 = x3_ptr + g * GS3 + s * K3 + k - K1 - K2
        v = tl.where(w1, tl.load(p1, mask=m & w1, other=0.),
                     tl.where(w2, tl.load(p2, mask=m & w2, other=0.),
                              tl.load(p3, mask=m & ~(w1 | w2), other=0.)))
        q = tl.minimum(tl.maximum(
            v.to(tl.float32) / inv + 0.5 * tl.where(v >= 0, 1, -1),
            -127.0), 127.0).to(tl.int8)
        tl.store(out_ptr + g * n + off, q, mask=m)

    @triton.jit
    def _gmm_bf16_kernel(x_ptr, w_ptr, b_ptr, c_ptr, S, K, N,
                         res_ptr, gscale_ptr,
                         APPLY_GELU: tl.constexpr,
                         HAS_RES: tl.constexpr, HAS_GSCALE: tl.constexpr,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        g = tl.program_id(1)
        nb = tl.cdiv(N, BN)
        pm, pn = pid // nb, pid % nb
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        xp = x_ptr + g * S * K + rm[:, None] * K + rk[None, :]
        wp = w_ptr + g * K * N + rk[:, None] * N + rn[None, :]
        for kk in range(0, tl.cdiv(K, BK)):
            a = tl.load(xp, mask=rm[:, None] < S, other=0.)
            w = tl.load(wp, mask=rn[None, :] < N, other=0.)
            acc += tl.dot(a, w)
            xp += BK
            wp += BK * N
        bv = tl.load(b_ptr + g * N + rn, mask=rn < N, other=0.)
        acc += bv[None, :].to(tl.float32)
        cp = c_ptr + g * S * N + rm[:, None] * N + rn[None, :]
        if HAS_RES:
            res = tl.load(res_ptr + g * S * N + rm[:, None] * N + rn[None, :],
                          mask=(rm[:, None] < S) & (rn[None, :] < N), other=0.)
            acc += res.to(tl.float32)
        if HAS_GSCALE:
            gs = tl.load(gscale_ptr + g * N + rn, mask=rn < N, other=0.)
            acc *= gs[None, :].to(tl.float32)
        if APPLY_GELU:
            inner = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
            acc = 0.5 * acc * (2.0 / (1.0 + tl.exp(-2.0 * inner)))
        tl.store(cp, acc.to(c_ptr.dtype.element_ty),
                 mask=(rm[:, None] < S) & (rn[None, :] < N))


def empty_amax(x):
    """Zeroed fp32 ``[G]`` buffer for an ``amax_out`` argument."""
    return torch.zeros(x.shape[0], device=x.device, dtype=torch.float32)

def amax_to_scale(amax, limit=448.0):
    """Raw per-layer amax ``[G]`` -> activation scale ``[G]`` (``limit`` is
    448 for e4m3, 127 for int8)."""
    return amax.clamp_min(1e-12) / limit

def quant_i8_cat3(x1, x2, x3, sa):
    """int8 quant of ``cat([x1,x2,x3], -1)`` without materializing the
    concat (same per-group ``sa`` as :func:`quant_i8`)."""
    G, S, K1 = x1.shape
    K2, K3 = x2.shape[-1], x3.shape[-1]
    out = torch.empty(G, S, K1 + K2 + K3, device=x1.device,
                      dtype=torch.int8)
    if not _HAS_TRITON:
        x = torch.cat([x1, x2, x3], -1)
        return (x.float() / sa[:, None, None]).round_().clamp_(
            -127, 127).to(torch.int8)
    _quant_i8_cat3_kernel[(triton.cdiv(S * (K1 + K2 + K3), 4096), G)](
        x1.contiguous(), x2.contiguous(), x3, sa.float(), out,
        G, S, K1, K2, K3,
        x1.stride(0) if x1.dim() == 3 else 0,
        x2.stride(0) if x2.dim() == 3 else 0,
        x3.stride(0) if x3.dim() == 3 else 0,
        4096, num_warps=8)
    return out

def quant_i8(x, sa):
    """One-pass ``[G,S,K]`` bf16 -> int8 activation quantization with
    per-group scale ``sa`` (amax/127). Replaces the float()/round/clamp/to
    op chain with a single kernel."""
    if not _HAS_TRITON:
        return (x.float() / sa[:, None, None]).round_().clamp_(
            -127, 127).to(torch.int8)
    x = x.contiguous()
    out = torch.empty(x.shape, device=x.device, dtype=torch.int8)
    G, S, K = x.shape
    _quant_i8_kernel[(triton.cdiv(S * K, 4096), G)](
        x, sa.float(), out, G, S, K, 4096, num_warps=8)
    return out

def gmm_i8(x, w8t, xinv, sc, bias, out=None, *, gelu=False, amax_out=None):
    """int8 twin of :func:`gmm_fp8`. ``xinv`` is the reciprocal scale built
    for an amax->127 quantization and ``w8t`` is int8 ``[G, N, K]``. Pass
    ``x`` as pre-quantized int8 (``xinv=None``) when the caller already
    holds it — fused per-tile quantization repeats once per output tile
    column and dominates for wide N."""
    bcast = x.shape[0] == 1 and w8t.shape[0] > 1
    G, S, K = ((w8t.shape[0],) + x.shape[1:]) if bcast else x.shape
    N = w8t.shape[1]
    pre = x.dtype == torch.int8
    if out is None:
        out = torch.empty(G, S, N, device=x.device,
                          dtype=(torch.bfloat16 if pre else x.dtype))
    emit = amax_out is not None
    if amax_out is None:
        amax_out = torch.empty(G, device=x.device, dtype=torch.float32)
    if xinv is None:
        xinv = sc
    BM, BN, BK = 128, 128, 64
    grid = (triton.cdiv(S, BM) * triton.cdiv(N, BN), G)
    _gmm_i8_kernel[grid](x.contiguous(), xinv, w8t, sc, bias, out, amax_out,
                         S, K, N, gelu, emit, bcast, BM, BN, BK, pre,
                         num_warps=_WARPS_I8, num_stages=4)
    return out

def gmm_i8_res(x8, w8t, sc, bias, residual, mode, gscale=None, out=None):
    """Prequantized int8 grouped GEMM with dK/dV residual epilogue.

    ``mode=1`` implements ``renorm_per_head(residual + gemm, ref=residual)``
    for head_dim 128; ``mode=2`` implements ``(residual + gemm) * gscale``.
    """
    G, S, K = x8.shape
    N = w8t.shape[1]
    if out is None:
        out = torch.empty(G, S, N, device=x8.device, dtype=torch.bfloat16)
    if gscale is None:
        gscale = bias
    BM, BN, BK = 64, 128, 128
    grid = (triton.cdiv(S, BM) * triton.cdiv(N, BN), G)
    _gmm_i8_res_kernel[grid](x8.contiguous(), sc.float(), w8t, sc.float(),
                             bias.reshape(bias.shape[0], -1).contiguous(),
                             residual.contiguous(), gscale.contiguous(), out,
                             S, K, N, mode, BM, BN, BK,
                             num_warps=4, num_stages=3)
    return out

def gmm_fp8(x, w8t, xinv, sc, bias, out=None, *, gelu=False, amax_out=None):
    """Grouped fp8 GEMM with fused activation quantization.
    ``x`` may be ``[1, S, K]`` to broadcast one input across all groups.

    ``x``: ``[G, S, K]`` bf16 activations; ``w8t``: ``[G, N, K]`` fp8 e4m3
    weights (K-contiguous); ``xinv``: ``[G]`` fp32 reciprocal activation
    scales; ``sc``: ``[G]`` fp32 product scales ``xscale*wscale``;
    ``bias``: ``[G, 1, N]`` or ``[G, N]``. Returns ``[G, S, N]`` bf16.

    ``gelu`` applies tanh-approx GELU to the dequantized output in the
    epilogue. ``amax_out`` is an fp32 ``[G]`` buffer (zeroed by the caller)
    filled with the output's per-layer amax — feed it through ``_to_scale``
    for the next GEMM's activation scale.
    """
    bcast = x.shape[0] == 1 and w8t.shape[0] > 1
    G, S, K = ((w8t.shape[0],) + x.shape[1:]) if bcast else x.shape
    N = w8t.shape[1]
    if out is None:
        out = torch.empty(G, S, N, device=x.device, dtype=x.dtype)
    emit = amax_out is not None
    if amax_out is None:
        amax_out = torch.empty(G, device=x.device, dtype=torch.float32)
    BM, BN, BK = 64, 128, 64
    grid = (triton.cdiv(S, BM) * triton.cdiv(N, BN), G)
    _gmm_fp8_kernel[grid](x.contiguous(), xinv, w8t, sc, bias, out, amax_out,
                          S, K, N, gelu, emit, bcast, BM, BN, BK, num_warps=4)
    return out

def ln_adaln(x, shift, scale, eps=1e-5):
    """Fused ``layer_norm(x) * (1 + scale) + shift`` + output amax.

    ``x``: ``[G, S, K]``; ``shift``/``scale``: ``[G, 1, K]`` or ``[G, K]``.
    Returns ``(out, amax)`` with ``amax`` an fp32 ``[G]`` tensor."""
    G, S, K = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    amax = torch.zeros(G, device=x.device, dtype=torch.float32)
    BK = triton.next_power_of_2(K)
    _ln_adaln_kernel[(triton.cdiv(S, 16), G)](
        x, shift.reshape(G, K).contiguous(), scale.reshape(G, K).contiguous(),
        out, amax, S, K, eps, 16, BK, num_warps=4)
    return out, amax

def act_amax(x):
    """Raw per-layer |x| max for a ``[G, S, K]`` tensor (fp32 [G])."""
    if not _HAS_TRITON:
        return x.detach().abs().amax(dim=(1, 2)).float()
    x = x.contiguous()
    amax = empty_amax(x)
    _amax_g_kernel[(triton.cdiv(x.shape[1], 64), x.shape[0])](
        x, amax, x.shape[1], x.shape[2], 64, 64, num_warps=4)
    return amax

def act_scales(x, limit=448.0):
    """Per-layer activation scales for a ``[G, S, K]`` tensor (fp32 [G])."""
    return amax_to_scale(act_amax(x), limit)

def _gmm_grid(G, S, N, BM, BN):
    return (triton.cdiv(S, BM) * triton.cdiv(N, BN), G)

def gmm_bf16(x, w, b, *, gelu=False, res=None, gscale=None,
             BM=64, BN=128, BK=64, warps=4):
    """Grouped bf16 GEMM ``[G,S,K] @ w [G,K,N] + b [G,N]``."""
    G, S, K = x.shape
    N = w.shape[2]
    out = torch.empty(G, S, N, device=x.device, dtype=x.dtype)
    _gmm_bf16_kernel[_gmm_grid(G, S, N, BM, BN)](
        x.contiguous(), w.contiguous(), b.contiguous(), out, S, K, N,
        res.contiguous() if res is not None else out,
        gscale.contiguous() if gscale is not None else out,
        gelu, res is not None, gscale is not None, BM, BN, BK,
        num_warps=warps)
    return out
