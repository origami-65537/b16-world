# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Triton int8 GEMM for the DiT Linears.

Consumer Blackwell runs int8/int32-accumulate tensor-core MMA at roughly
1.6x the cuBLASLt fp8/fp32-accumulate rate (~160 TF vs ~98 TF measured on
these shapes). Int32 accumulation is exact, so there is no fp16-accumulator
overflow risk, and int8 per-row quantization is the same accuracy class as
the e4m3 encoding it replaces. Same math structure as
``torch._scaled_mm`` — scales + bias + bf16 out.
"""
import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _mmi8(a_ptr, b_ptr, c_ptr, bias_ptr, M, N, K,
              sam, sak, sbk, sbn, scm, scn,
              sa_ptr, sb_ptr,
              SA_ROW: tl.constexpr, SB_ROW: tl.constexpr,
              HAS_BIAS: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
              GM: tl.constexpr):
        pid = tl.program_id(0)
        nm = tl.cdiv(M, BM)
        nn = tl.cdiv(N, BN)
        width = GM * nn
        gid = pid // width
        gsz = tl.minimum(nm - gid * GM, GM)
        pm = gid * GM + ((pid % width) % gsz)
        pn = (pid % width) // gsz
        om = pm * BM + tl.arange(0, BM)
        on = pn * BN + tl.arange(0, BN)
        ok = tl.arange(0, BK)
        ap = a_ptr + om[:, None] * sam + ok[None, :] * sak
        bp = b_ptr + on[:, None] * sbn + ok[None, :] * sbk
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for _ in range(0, tl.cdiv(K, BK)):
            aa = tl.load(ap, mask=om[:, None] < M, other=0.)
            bb = tl.load(bp, mask=on[:, None] < N, other=0.)
            acc = tl.dot(aa, bb.T, acc, out_dtype=tl.int32)
            ap += BK * sak
            bp += BK * sbk
        if SA_ROW:
            s_a = tl.load(sa_ptr + om, mask=om < M, other=0.)
        else:
            s_a = tl.load(sa_ptr) + tl.zeros((BM,), dtype=tl.float32)
        if SB_ROW:
            s_b = tl.load(sb_ptr + on, mask=on < N, other=0.)
        else:
            s_b = tl.load(sb_ptr) + tl.zeros((BN,), dtype=tl.float32)
        accf = acc.to(tl.float32) * (s_a[:, None] * s_b[None, :])
        if HAS_BIAS:
            accf = accf + tl.load(bias_ptr + on,
                                  mask=on < N, other=0.).to(tl.float32)
        cp = c_ptr + om[:, None] * scm + on[None, :] * scn
        tl.store(cp, accf.to(tl.bfloat16),
                 mask=(om[:, None] < M) & (on[None, :] < N))

    @triton.jit
    def _mmi8_gelu_q(a_ptr, b_ptr, c_ptr, bias_ptr, M, N, K,
                     sam, sak, sbk, sbn, scm, scn,
                     sa_ptr, sb_ptr, sq_ptr,
                     SA_ROW: tl.constexpr, SB_ROW: tl.constexpr,
                     SQ_ROW: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     GM: tl.constexpr):
        """int8 GEMM with tanh-GELU + static int8 requantization in epilogue.

        Used for FFN up-projections: the bf16 hidden activation never leaves
        the kernel, so the separate memory-bound gelu+quant pass disappears.
        ``sq`` is the downstream layer's calibrated activation scale."""
        pid = tl.program_id(0)
        nm = tl.cdiv(M, BM)
        nn = tl.cdiv(N, BN)
        width = GM * nn
        gid = pid // width
        gsz = tl.minimum(nm - gid * GM, GM)
        pm = gid * GM + ((pid % width) % gsz)
        pn = (pid % width) // gsz
        om = pm * BM + tl.arange(0, BM)
        on = pn * BN + tl.arange(0, BN)
        ok = tl.arange(0, BK)
        ap = a_ptr + om[:, None] * sam + ok[None, :] * sak
        bp = b_ptr + on[:, None] * sbn + ok[None, :] * sbk
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for _ in range(0, tl.cdiv(K, BK)):
            aa = tl.load(ap, mask=om[:, None] < M, other=0.)
            bb = tl.load(bp, mask=on[:, None] < N, other=0.)
            acc = tl.dot(aa, bb.T, acc, out_dtype=tl.int32)
            ap += BK * sak
            bp += BK * sbk
        if SA_ROW:
            s_a = tl.load(sa_ptr + om, mask=om < M, other=0.)
        else:
            s_a = tl.load(sa_ptr) + tl.zeros((BM,), dtype=tl.float32)
        if SB_ROW:
            s_b = tl.load(sb_ptr + on, mask=on < N, other=0.)
        else:
            s_b = tl.load(sb_ptr) + tl.zeros((BN,), dtype=tl.float32)
        accf = acc.to(tl.float32) * (s_a[:, None] * s_b[None, :])
        accf = accf + tl.load(bias_ptr + on, mask=on < N, other=0.).to(tl.float32)
        inner = 0.7978845608028654 * (accf + 0.044715 * accf * accf * accf)
        y = 0.5 * accf * (2.0 / (1.0 + tl.exp(-2.0 * inner)))
        if SQ_ROW:
            s_q = tl.load(sq_ptr + om, mask=om < M, other=1.)
        else:
            s_q = tl.load(sq_ptr) + tl.zeros((BM,), dtype=tl.float32)
        q = y / s_q[:, None]
        q = tl.minimum(tl.maximum(
            q + 0.5 * tl.where(q >= 0, 1, -1), -127.0), 127.0).to(tl.int8)
        cp = c_ptr + om[:, None] * scm + on[None, :] * scn
        tl.store(cp, q, mask=(om[:, None] < M) & (on[None, :] < N))

    _HAVE = True
except Exception:  # triton unavailable — caller keeps the cutlass path
    _HAVE = False

_BM, _BN, _BK, _GM, _WARPS, _STAGES = 128, 128, 64, 8, 8, 4


def _cfg(M, N, K, gelu=False):
    """Shape-specialized launch config from the sm120 int8 sweep.

    Integer tensor-core accumulation is exact, so changing only tile shape or
    pipeline depth cannot alter the result. The defaults remain the best
    general config for the dominant projection shapes.
    """
    if gelu and K == 1536 and N == 8960:
        return 64, 256, 64, 8, 8, 3
    if not gelu and K == 1536 and N in (1536, 4608):
        return 128, 128, 64, 8, 8, 3
    return _BM, _BN, _BK, _GM, _WARPS, _STAGES


def available():
    return _HAVE


def int8_mm(a8, w8, scale_a, scale_b, bias, out=None):
    """``a8`` [M, K] int8 row-major, ``w8`` [N, K] int8 row-major,
    ``scale_a`` scalar-or-[M,1] float32, ``scale_b`` scalar-or-[1,N]
    float32, ``bias`` [N] or None. Returns [M, N] bf16."""
    M, K = a8.shape
    N = w8.shape[0]
    if out is None:
        out = torch.empty(M, N, device=a8.device, dtype=torch.bfloat16)
    sa = scale_a.reshape(-1)
    sb = scale_b.reshape(-1)
    if sa.dtype != torch.float32:
        sa = sa.float()
    if sb.dtype != torch.float32:
        sb = sb.float()
    bm, bn, bk, gm, warps, stages = _cfg(M, N, K)
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _mmi8[grid](a8, w8, out, bias if bias is not None else a8,
                M, N, K,
                a8.stride(0), a8.stride(1),
                w8.stride(1), w8.stride(0),
                out.stride(0), out.stride(1),
                sa, sb,
                SA_ROW=sa.numel() > 1, SB_ROW=sb.numel() > 1,
                HAS_BIAS=bias is not None,
                BM=bm, BN=bn, BK=bk, GM=gm,
                num_warps=warps, num_stages=stages)
    return out


def int8_mm_gelu_quant(a8, w8, scale_a, scale_b, bias, scale_q, out=None):
    """FFN up GEMM: ``int8(gelu(a8 @ w8 + bias) / scale_q)``.

    ``scale_q`` is the calibrated activation scale of the following down
    projection. Shapes and scales follow ``int8_mm``; output is int8.
    """
    M, K = a8.shape
    N = w8.shape[0]
    if out is None:
        out = torch.empty(M, N, device=a8.device, dtype=torch.int8)
    sa = scale_a.reshape(-1)
    sb = scale_b.reshape(-1)
    sq = scale_q.reshape(-1)
    if sa.dtype != torch.float32:
        sa = sa.float()
    if sb.dtype != torch.float32:
        sb = sb.float()
    if sq.dtype != torch.float32:
        sq = sq.float()
    bm, bn, bk, gm, warps, stages = _cfg(M, N, K, gelu=True)
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _mmi8_gelu_q[grid](a8, w8, out, bias,
                       M, N, K,
                       a8.stride(0), a8.stride(1),
                       w8.stride(1), w8.stride(0),
                       out.stride(0), out.stride(1),
                       sa, sb, sq,
                       SA_ROW=sa.numel() > 1, SB_ROW=sb.numel() > 1,
                       SQ_ROW=sq.numel() > 1,
                       BM=bm, BN=bn, BK=bk, GM=gm,
                       num_warps=warps, num_stages=stages)
    return out
