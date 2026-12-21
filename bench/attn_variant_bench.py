"""Attention backend variant sweep on demo shapes.

Measures the real per-frame attention cost of each available backend at
cf=18 cache sizes, so the speed difference between stream-fixed sage CUDA
kernels (fp8/int8 variants), vendored tri8 triton, and sdpa is measured
directly instead of inferred.

Demo shape: b=1, heads=12, dim=128, q_len=6032 (4 frames x 1508),
kv_len grows with cache; at cf=18 steady state kv ~ 6032*4.5 + sink.
We sweep kv_len in {6032, 12k, 18k, 24k, 33k}.

Run AFTER installing the stream-fixed sageattention build:
    python attn_variant_bench.py
"""
import os
import sys

import torch
from kernel_common import cuda_bench


def bench(fn, iters=30):
    return cuda_bench(fn, iters=iters)


def main():
    dev = "cuda"
    B, H, D = 1, 12, 128
    qlen = 6032
    # demo steady state: cache_frames=18 latent frames INCLUDING the
    # sink frames, 1508 tokens/frame -> 27144. 6032 = one chunk (no cache).
    kv_lens = [6032, 12064, 18096, 27144]

    print(f"gpu: {torch.cuda.get_device_name(0)}")
    try:
        import sageattention
        print(f"sageattention file: {sageattention.__file__}")
    except ImportError:
        print("sageattention not installed")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))

    results = {}
    for kv in kv_lens:
        q = torch.randn(B, qlen, H, D, device=dev, dtype=torch.bfloat16)
        k = torch.randn(B, kv, H, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(B, kv, H, D, device=dev, dtype=torch.bfloat16)
        flops = 4.0 * qlen * kv * H * D  # qk + pv, forward only
        print(f"\n== q_len={qlen} kv_len={kv}  ({flops/1e9:.1f} GFLOP/call)")

        def timeit(name, fn):
            try:
                ms = bench(fn)
                tf = flops / (ms * 1e-3) / 1e12
                # one chunk = 4 steps x 30 blocks of attention and yields
                # 16 RGB output frames (4 latent frames).
                per_chunk = ms * 4 * 30
                per_frame = per_chunk / 16
                print(f"{name:40s} {ms:8.3f} ms/call  {tf:6.1f} TFLOPS "
                      f"~{per_chunk:7.1f} ms/chunk ~{per_frame:6.1f} ms/frame")
                results[(name, kv)] = ms
            except Exception as ex:
                print(f"{name:40s} FAILED: {str(ex)[:80]}")

        timeit("sdpa", lambda: torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)))

        try:
            from sageattention import sageattn
            timeit("sageattn auto (cuda sm89)", lambda: sageattn(
                q, k, v, tensor_layout="NHD"))
        except Exception as ex:
            print(f"sageattn import failed: {ex}")

        try:
            from sageattention import sageattn_qk_int8_pv_fp16_cuda
            timeit("sage qk_int8_pv_fp16_cuda", lambda:
                   sageattn_qk_int8_pv_fp16_cuda(q, k, v, tensor_layout="NHD"))
        except Exception as ex:
            print(f"qk_int8_pv_fp16_cuda: {str(ex)[:60]}")

        try:
            from sageattention import sageattn_qk_int8_pv_fp8_cuda
            timeit("sage qk_int8_pv_fp8_cuda", lambda:
                   sageattn_qk_int8_pv_fp8_cuda(q, k, v, tensor_layout="NHD"))
        except Exception as ex:
            print(f"qk_int8_pv_fp8_cuda: {str(ex)[:60]}")

        try:
            import b16.dit as _b16dit  # registers b16::sage_attention
            # the custom op silently falls back to plain sageattn when the
            # direct (fp8gmm prequant) path is unavailable — say which one
            # is being measured or the numbers are uninterpretable.
            direct = (_b16dit._sage_direct() is not None
                      if hasattr(_b16dit, "_sage_direct") else False)
            label = ("demo direct sage customop"
                     if direct else "demo sage customop (FALLBACK path)")
            timeit(label, lambda:
                   torch.ops.b16.sage_attention(q, k, v))
        except Exception as ex:
            print(f"demo direct sage customop: {str(ex)[:60]}")

        try:
            from b16.tri8_attn import forward as tri8_fwd
            from b16.tri8_quant import per_block_int8

            def tri8():
                q8, qs, k8, ks = per_block_int8(
                    q, k, tensor_layout="NHD", sm_scale=D ** -0.5)
                out = tri8_fwd(q8, k8, v.to(torch.float16), qs, ks,
                               tensor_layout="NHD", output_dtype=torch.float16)
                out = out[0] if isinstance(out, tuple) else out
                # demo _tri8_call converts the fp16 output back to the
                # bf16 input dtype; include that cost.
                return out.to(torch.bfloat16)
            timeit("tri8 vendored (incl quant+cast)", tri8)
        except Exception as ex:
            print(f"tri8 vendored: {str(ex)[:60]}")

    print("\n== ms/call summary (rows kv_len, cols backend) ==")
    names = sorted({n for n, _ in results})
    print("kv_len   " + "".join(f"{n[:18]:>20s}" for n in names))
    for kv in kv_lens:
        row = f"{kv:7d} "
        for n in names:
            ms = results.get((n, kv))
            row += f"{ms:20.3f}" if ms is not None else f"{'-':>20s}"
        print(row)


if __name__ == "__main__":
    main()
