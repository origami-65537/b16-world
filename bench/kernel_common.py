# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Shared CUDA timing helper for kernel-level benchmark diagnostics."""
import torch


def cuda_bench(fn, *, iters, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters
