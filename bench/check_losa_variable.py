# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Validate FlashInfer variable-count sparse attention on sm120 layouts.

This is a kernel diagnostic, not a pipeline benchmark. It compares random and
sorted per-query-block selections against a dequantized reference, including
the FlashInfer 16-token physical permutation.
"""
import torch
from flashinfer.cute_dsl.sparse.bsa_attn_sm120 import bsa_attn_sm120_blk64_sage_fwd
from flashinfer.cute_dsl.sparse.bsa_utils.sage_quant_sm120 import quantize_sage_qkv_sm120


def check_order(order, tensors, shapes):
    q8, k8, v8, qs, ks, vs = tensors
    B, H, Sq, Sk, D = shapes
    qb, kb = (Sq + 63) // 64, (Sk + 63) // 64
    idx = torch.empty(B, H, qb, kb, device="cuda", dtype=torch.int32)
    cnt = torch.empty(B, H, qb, device="cuda", dtype=torch.int32)
    for h in range(H):
        for bq in range(qb):
            p = torch.randperm(kb, device="cuda", dtype=torch.int32)
            c = int(torch.randint(1, kb + 1, (1,)).item())
            if order == "sorted":
                p = torch.sort(p).values
            idx[0, h, bq] = p
            cnt[0, h, bq] = c

    out = torch.empty(B, H, Sq, D, device="cuda", dtype=torch.bfloat16)
    ws = torch.empty(1, device="cuda", dtype=torch.uint8)
    bsa_attn_sm120_blk64_sage_fwd(
        q8, k8, v8, qs, ks, vs, idx, kb, q2k_block_nums=cnt,
        softmax_scale=D ** -0.5, out=out, tma_descriptor_workspace=ws,
        uniform_block_count=False, contiguous_block_indices=False,
        backend="cake")
    torch.cuda.synchronize()

    errs = []
    for h in [0, 2, 3]:
        qsc = qs[0, h].repeat_interleave(32)[:Sq]
        ksc = ks[0, h].repeat_interleave(64)[:Sk]
        qf = q8[0, h].float() * qsc[:, None]
        kf = k8[0, h].float() * ksc[:, None]
        for r in [0, 1, 63, 64, 127, 255]:
            bq = r // 64
            c = int(cnt[0, h, bq])
            sel = idx[0, h, bq, :c].long()
            z = qf[r] @ kf.T * (D ** -0.5)
            zsel = z.reshape(kb, 64)[sel].reshape(-1)
            p = zsel.softmax(-1)
            rows = (sel[:, None] * 64 + torch.arange(64, device=sel.device)).reshape(-1)
            local = rows % 64
            row_mod = local % 16
            phys = ((rows // 64) * 64 + (local // 16) * 16
                    + (row_mod // 8) * 2 + ((row_mod // 2) % 4) * 4 + row_mod % 2)
            vfc = v8[0, h].float()[:, phys] * vs[0, h][:, None]
            ref = (vfc * p[None, :]).sum(1)
            got = out[0, h, r].float()
            err = (got - ref).abs().max().item()
            rel = err / ref.abs().max().clamp_min(1e-6).item()
            errs.append((h, r, c, err, rel))
    maxrel = max(x[-1] for x in errs)
    print(order, errs, "maxrel", maxrel)
    assert torch.isfinite(out).all()
    assert maxrel < 0.05, f"{order} sparse attention maxrel {maxrel} exceeds 0.05"


def main():
    torch.manual_seed(3)
    B, H, Sq, Sk, D = 1, 4, 256, 1024, 128
    q = torch.randn(B, H, Sq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, Sk, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, H, Sk, D, device="cuda", dtype=torch.bfloat16)
    q8, k8, v8hps, qs, ks, vs = quantize_sage_qkv_sm120(q, k, v)
    v8 = v8hps.transpose(2, 3).contiguous() if v8hps.shape[2] == Sk else v8hps
    print("shapes", q8.shape, k8.shape, v8.shape, qs.shape, ks.shape, vs.shape)
    tensors = (q8, k8, v8, qs, ks, vs)
    for order in ["random", "sorted"]:
        check_order(order, tensors, (B, H, Sq, Sk, D))


if __name__ == "__main__":
    main()
