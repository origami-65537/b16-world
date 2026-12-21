# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Micro-benchmarks for the dominant b16 kernels on the real shapes.

GEMM: fp8 _scaled_mm (rowwise) vs bf16 matmul on the DiT Linear shapes.
Attn: sage2 / sdpa on [B,H,L,D] self-attn shapes.

Run with the venv that has torch+CUDA (fork .venv or .venv313).
Env: B16_STEPS_ITERS (default 50)
"""

import torch
from bench_env import env_int
from kernel_common import cuda_bench

torch.manual_seed(0)
DEV = "cuda"


ITERS = env_int("B16_STEPS_ITERS", 50, minimum=1)


def bench(fn, warm=10):
    return cuda_bench(fn, iters=ITERS, warm=warm)


def fp8q(x, rowwise=True):
    x = x.float()
    m = x.abs().amax(dim=-1, keepdim=True) if rowwise else x.abs().amax()
    s = m.clamp_min(1e-12) / torch.finfo(torch.float8_e4m3fn).max
    return (x / s).clamp(-448, 448).to(torch.float8_e4m3fn), s


def gemm_shape(M, K, Nn):
    a = torch.randn(M, K, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(Nn, K, device=DEV, dtype=torch.bfloat16)
    ae, ascale = fp8q(a)
    we, wscale = fp8q(w)
    t_bf = bench(lambda: a @ w.t())
    t_fp8 = bench(lambda: torch._scaled_mm(
        ae, we.t(), scale_a=ascale, scale_b=wscale.t(),
        out_dtype=torch.bfloat16))
    def fp8_mm_with_quant():
        ae_now, ascale_now = fp8q(a)
        return torch._scaled_mm(
            ae_now, we.t(), scale_a=ascale_now, scale_b=wscale.t(),
            out_dtype=torch.bfloat16)

    t_fp8q = bench(fp8_mm_with_quant)
    flops = 2 * M * K * Nn
    print(f"GEMM [{M}x{K}]x[{K}x{Nn}]: bf16 {t_bf:.3f}ms ({flops/t_bf/1e9:.0f} TF)  "
          f"fp8 {t_fp8:.3f}ms ({flops/t_fp8/1e9:.0f} TF)  "
          f"fp8+quant {t_fp8q:.3f}ms")


def attn(Lq, Lkv):
    B, H, D = 1, 12, 128
    q = torch.randn(B, Lq, H, D, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(B, Lkv, H, D, device=DEV, dtype=torch.bfloat16)
    v = torch.randn(B, Lkv, H, D, device=DEV, dtype=torch.bfloat16)
    res = {}
    try:
        from sageattention import sageattn
        res["sage2"] = bench(lambda: sageattn(
            q, k, v, tensor_layout="NHD", is_causal=False))
    except ImportError:
        pass
    res["sdpa"] = bench(lambda: torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)))
    flops = 4 * B * H * Lq * Lkv * D
    for name, ms in res.items():
        print(f"attn q={Lq} kv={Lkv} {name}: {ms:.3f}ms ({flops/ms/1e9:.0f} TF)")


def main():
    print(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}")
    # DiT 1.3B shapes: dim=1536, ffn=8960, heads=12, Lq=1508 (4 latent frames)
    gemm_shape(1508, 1536, 4608)   # fused qkv
    gemm_shape(1508, 1536, 1536)   # attn.o
    gemm_shape(1508, 1536, 8960)   # ffn.0
    gemm_shape(1508, 8960, 1536)   # ffn.2
    attn(1508, 6032)               # self-attn vs full KV cache
    attn(6032, 6032)               # if q were full-length
    attn(1508, 512)                # cross-attn vs text ctx


if __name__ == "__main__":
    main()
