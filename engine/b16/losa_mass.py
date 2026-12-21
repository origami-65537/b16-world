# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Online block-mass construction for the LoSA path.

The kernel measures exact softmax block masses for the already-quantized
Q/K tensors used by the sparse attention call. It deliberately uses a fixed
exponent offset instead of a running row maximum: the offset cancels when
row contributions are divided by the row denominator, and measured b16
attention logits are far below the fp32 overflow range. Keeping this to one
QK pass matters because the mass pass is periodic maintenance work outside
the steady-state sparse attention critical path.
"""

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU test environments
    triton = tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _losa_mass_kernel(q8, qs, k8, ks, u, den, flag,
                          L, S, H, NQP, NKB, LPAD,
                          qsb, qsh, qsl,
                          ksb, ksh, ksl,
                          SM: tl.constexpr, BASE: tl.constexpr,
                          BQ: tl.constexpr, BK: tl.constexpr,
                          BD: tl.constexpr):
        if tl.load(flag) == 0:
            return
        qb = tl.program_id(0)
        h = tl.program_id(1)
        b = tl.program_id(2)
        rows = qb * BQ + tl.arange(0, BQ)
        rd = tl.arange(0, BD)
        qmask = rows < L
        qbase = q8 + b * qsb + h * qsh
        q = tl.load(qbase + rows[:, None] * qsl + rd[None, :],
                    mask=qmask[:, None], other=0)
        qsc = tl.load(qs + (b * H + h) * NQP + rows // 32,
                      mask=qmask, other=1.0)
        denom = tl.zeros((BQ,), tl.float32)
        kbase = k8 + b * ksb + h * ksh
        ubase = u + (b * H + h) * NKB * LPAD + rows
        for kb in range(NKB):
            keys = kb * BK + tl.arange(0, BK)
            kmask = keys < S
            k = tl.load(kbase + keys[:, None] * ksl + rd[None, :],
                        mask=kmask[:, None], other=0)
            z = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
            ksc = tl.load(ks + (b * H + h) * NKB + kb)
            z = z * qsc[:, None] * ksc * SM - BASE
            # Clamp only the extreme overflow tail. Observed b16 logits are
            # roughly [-15, 23]; this guard is far outside the useful range.
            z = tl.minimum(z, 80.0)
            p = tl.exp2(z * 1.4426950408889634)
            p = tl.where(qmask[:, None] & kmask[None, :], p, 0.0)
            rowsum = tl.sum(p, axis=1)
            denom += rowsum
            # u is [B,H,NKB,LPAD], so rows for a fixed key block are contiguous.
            tl.store(ubase + kb * LPAD, rowsum, mask=qmask)
        tl.store(den + (b * H + h) * L + rows, denom, mask=qmask)

    @triton.jit
    def _losa_mass_reduce_kernel(u, den, mass, flag,
                                 L, H, NKB, LPAD, NQB,
                                 BQ: tl.constexpr):
        if tl.load(flag) == 0:
            return
        qb = tl.program_id(0)
        kb = tl.program_id(1)
        hb = tl.program_id(2)
        rows = qb * BQ + tl.arange(0, BQ)
        mask = rows < L
        x = tl.load(u + (hb * NKB + kb) * LPAD + rows, mask=mask, other=0.0)
        d = tl.load(den + hb * L + rows, mask=mask, other=1.0)
        val = tl.sum(tl.where(mask, x / d, 0.0), axis=0)
        tl.store(mass + (hb * NQB + qb) * NKB + kb, val)


def mass_bhsd(q8, qs, k8, ks, u, den, mass, flag):
    """Fill ``mass`` [B,H,QB,KB] from BHSD int8 Q/K and their scales.

    ``u`` and ``den`` are caller-owned scratch buffers so this function can be
    captured in CUDA graphs without allocation. ``flag`` is an int32 CUDA
    scalar tensor read by the kernels at replay time; zero makes both kernels
    exit immediately, letting one captured graph serve both refresh and
    non-refresh chunks.
    """
    if not _HAS_TRITON:
        raise RuntimeError("LoSA online mass construction requires Triton")
    B, H, L, D = q8.shape
    S = k8.shape[2]
    NQP, NKB = qs.shape[-1], ks.shape[-1]
    nqb = (L + 63) // 64
    grid = (nqb, H, B)
    _losa_mass_kernel[grid](
        q8, qs, k8, ks, u, den, flag,
        L, S, H, NQP, NKB, u.shape[-1],
        q8.stride(0), q8.stride(1), q8.stride(2),
        k8.stride(0), k8.stride(1), k8.stride(2),
        D ** -0.5, 20.0, 64, 64, D, num_warps=4)
    _losa_mass_reduce_kernel[(nqb, NKB, H * B)](
        u, den, mass, flag, L, H, NKB, u.shape[-1], nqb,
        64, num_warps=4)
    return mass


def select_mask(mass, threshold):
    """Return full descending order and per-query-block counts for ``mass``.

    The full permutation is retained even when ``count`` is small. Besides
    avoiding a variable-width static CUDA-graph input, this makes the same
    index buffer a valid dense permutation when a ring-slot phase has not been
    measured yet (count is simply set to the number of key blocks).
    """
    threshold = float(threshold)
    if not 0.0 < threshold <= 1.0:
        raise ValueError("LoSA mass threshold must be in (0, 1]")
    order = torch.argsort(mass, dim=-1, descending=True)
    ss = torch.gather(mass, -1, order)
    cs = ss.cumsum(-1) / ss.sum(-1, keepdim=True).clamp_min(1e-9)
    cnt = (cs < threshold).sum(-1) + 1
    cnt = cnt.clamp(max=mass.shape[-1])
    return order.to(torch.int32), cnt.to(torch.int32)
