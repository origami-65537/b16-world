"""Tensor-core roofline sweep for the RTX 5060 Ti (sm120).

Blackwell consumer tensor-core throughput depends on the accumulator type.
NVIDIA's Blackwell whitepaper describes FP16/FP8 as double-rate with FP16
accumulation on GeForce parts; FP32 accumulation is half-rate. Consequently
``torch._scaled_mm`` (an FP32-accumulation cuBLAS path) measuring ~100 TFLOPS
does not contradict the ~189 TFLOPS FP8+FP16-accumulate dense peak derived
from NVIDIA's RTX 5060 Ti specifications. This sweep reports both paths:
cuBLAS/_scaled_mm for the paths PyTorch normally selects, plus a small Triton
FP8 GEMM that explicitly selects FP32 or FP16 accumulation.

Run: python tflops_sweep.py
"""
import torch
from kernel_common import cuda_bench

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - torch cuda installs normally have it
    _HAS_TRITON = False

torch.backends.cuda.matmul.allow_tf32 = True


def bench(fn, iters=50):
    return cuda_bench(fn, iters=iters)


def flops(m, n, k):
    return 2.0 * m * n * k


def report(name, ms, m, n, k):
    tf = flops(m, n, k) / (ms * 1e-3) / 1e12
    print(f"{name:55s} {ms:8.3f} ms  {tf:7.1f} TFLOPS")
    return tf


if _HAS_TRITON:

    @triton.jit
    def _mm_fp8_acc(a_ptr, b_ptr, c_ptr, M, N, K,
                    ACC_FP16: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """FP8 A[M,K] x B[N,K]^T GEMM, exact multiples only (no masks)."""
        pid = tl.program_id(0)
        nn = tl.cdiv(N, BN)
        pm = pid // nn
        pn = pid % nn
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        if ACC_FP16:
            acc = tl.zeros((BM, BN), dtype=tl.float16)
        else:
            acc = tl.zeros((BM, BN), dtype=tl.float32)
        ap = a_ptr + rm[:, None] * K + rk[None, :]
        bp = b_ptr + rn[None, :] * K + rk[:, None]
        for _ in range(tl.cdiv(K, BK)):
            a = tl.load(ap)
            b = tl.load(bp)
            if ACC_FP16:
                acc = tl.dot(a, b, acc, out_dtype=tl.float16)
            else:
                acc = tl.dot(a, b, acc, out_dtype=tl.float32)
            ap += BK
            bp += BK
        cp = c_ptr + rm[:, None] * N + rn[None, :]
        tl.store(cp, acc.to(tl.bfloat16))


def bench_triton_fp8(m, n, k, acc_fp16, bm, bn, bk, warps, stages):
    a = torch.randn(m, k, device="cuda").clamp(-1, 1).to(torch.float8_e4m3fn)
    b = torch.randn(n, k, device="cuda").clamp(-1, 1).to(torch.float8_e4m3fn)
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)

    def call():
        _mm_fp8_acc[grid](a, b, out, m, n, k, acc_fp16, bm, bn, bk,
                          num_warps=warps, num_stages=stages)

    return bench(call, iters=30)


def main():
    dev = "cuda"
    print(f"gpu: {torch.cuda.get_device_name(0)}")
    print(f"capability: {torch.cuda.get_device_capability(0)}")

    results = {}
    # shapes: demo-ish sizes plus big square. K sweep matters because
    # tensor-core peak needs enough K per output tile.
    shapes = [
        (6032, 1536, 1536, "qkv-proj-like M=6032"),
        (6032, 8960, 1536, "ffn-up-like"),
        (6032, 1536, 8960, "ffn-down-like"),
        (8192, 8192, 8192, "big square"),
        (4096, 4096, 4096, "mid square"),
    ]

    for m, n, k, tag in shapes:
        print(f"\n== {tag}: M={m} N={n} K={k}")

        # fp16/bf16 cublas. PyTorch/cuBLAS uses FP32 accumulation here on
        # GeForce even when the inputs/outputs are fp16.
        a16 = torch.randn(m, k, device=dev, dtype=torch.float16)
        b16 = torch.randn(n, k, device=dev, dtype=torch.float16)
        ms = bench(lambda: a16 @ b16.t())
        report("fp16 cublas fp32-acc", ms, m, n, k)

        ab = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        bb = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
        ms = bench(lambda: ab @ bb.t())
        report("bf16 cublas fp32-acc", ms, m, n, k)

        # fp8 e4m3 via torch._scaled_mm — fast path requires mat1 row-major
        # and mat2 column-major. b [n,k] row-major contiguous passed as b.t()
        # IS the correct column-major mat2 layout. scale=1. This is an
        # FP32-accumulation path regardless of output dtype.
        af = torch.randn(m, k, device=dev).clamp(-1, 1).to(torch.float8_e4m3fn)
        bf_row = torch.randn(n, k, device=dev).clamp(-1, 1).to(torch.float8_e4m3fn)
        one = torch.ones((), device=dev)
        try:
            ms = bench(lambda: torch._scaled_mm(af, bf_row.t(), one, one,
                                                out_dtype=torch.bfloat16))
            t = report("fp8 e4m3 _scaled_mm fp32-acc correct-layout", ms, m, n, k)
            results.setdefault("fp8_scaled_mm_fp32acc", []).append((tag, t))
        except Exception as ex:
            print(f"fp8 _scaled_mm correct-layout failed: {str(ex)[:80]}")
        try:
            # wrong-layout control: mat2 row-major contiguous [k,n] — should
            # be rejected or fall back to a slow path.
            bf_kn_rowmajor = bf_row.t().contiguous()  # [k,n] row-major
            ms = bench(lambda: torch._scaled_mm(af, bf_kn_rowmajor, one, one,
                                                out_dtype=torch.bfloat16))
            report("fp8 e4m3 _scaled_mm WRONG-layout control", ms, m, n, k)
        except Exception as ex:
            print(f"fp8 wrong-layout control rejected (expected): "
                  f"{str(ex)[:60]}")

        # int8 tensor core: torch._int_mm (requires m>16,k%8==0,n%8==0 etc.)
        try:
            ai = torch.randint(-127, 127, (m, k), device=dev, dtype=torch.int8)
            bi = torch.randint(-127, 127, (n, k), device=dev, dtype=torch.int8)
            ms = bench(lambda: torch._int_mm(ai, bi.t()))
            t = report("int8 torch._int_mm int32-acc", ms, m, n, k)
            results.setdefault("int8_intmm", []).append((tag, t))
        except Exception as ex:
            print(f"int8 _int_mm failed: {ex}")

    if _HAS_TRITON:
        # Exact-multiple padded shapes. Padding is deliberate: this is a
        # hardware roofline measurement, and masked fp8 loads are awkward in
        # Triton because fp8 has no castable scalar zero in this version.
        triton_shapes = [
            (6144, 8960, 1536, "padded ffn-up-like"),
            (6144, 1536, 8960, "padded ffn-down-like"),
            (8192, 8192, 8192, "big square"),
        ]
        configs = [
            (128, 128, 128, 8, 3),
            (128, 256, 64, 4, 2),
        ]
        print("\n== explicit fp8 accumulator sweep (Triton)")
        for m, n, k, tag in triton_shapes:
            print(f"-- {tag}: M={m} N={n} K={k}")
            for acc_fp16, acc_name in [(False, "fp32-acc"), (True, "fp16-acc")]:
                vals = []
                for bm, bn, bk, warps, stages in configs:
                    if m % bm or n % bn or k % bk:
                        continue
                    try:
                        ms = bench_triton_fp8(m, n, k, acc_fp16,
                                              bm, bn, bk, warps, stages)
                        vals.append((ms, bm, bn, bk, warps, stages))
                    except Exception as ex:
                        print(f"triton fp8 {acc_name} cfg{bm}x{bn}x{bk} failed: "
                              f"{str(ex)[:60]}")
                if vals:
                    ms, bm, bn, bk, warps, stages = min(vals)
                    t = report(f"triton fp8 {acc_name} best cfg{bm}x{bn}x{bk}",
                               ms, m, n, k)
                    results.setdefault(f"fp8_triton_{acc_name}", []).append((tag, t))

    print("\n== summary ==")
    for key, vals in results.items():
        best = max(t for _, t in vals)
        print(f"{key}: peak observed {best:.1f} TFLOPS")


if __name__ == "__main__":
    main()
