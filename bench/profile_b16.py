# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Per-stage latency profile of the b16 pipeline on saved e2e tensors.

Times every DiT forward, KVRefiner call, decoder call, and the enclosing
pipeline step with CUDA events. ``python bench/profile_b16.py kernel`` uses
torch.profiler for a kernel-level breakdown instead. Usage and environment are
documented in ``bench/README.md``; common pipeline construction lives in
``harness.py``.
"""
import gc
import sys
from collections import defaultdict

import torch
from harness import HarnessConfig, build_pipeline, load_fixture, start_pipeline


class Timed:
    """Wrap a callable; each call records a CUDA event pair in `stats[key]`."""

    def __init__(self, stats, key, fn):
        self.stats, self.key, self.fn = stats, key, fn

    def __call__(self, *a, **k):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        r = self.fn(*a, **k)
        e.record()
        self.stats[self.key].append((s, e))
        return r


def elapsed_ms(pairs, start=0):
    return sum(s.elapsed_time(e) for s, e in pairs[start:])


def kernel():
    cfg = HarnessConfig.from_env(chunks_default=4, warmup_default=2)
    _, cond, ctx, rays = load_fixture(cfg)
    pipe = build_pipeline(cfg, cond, ctx, rays)
    start_pipeline(pipe, cond, ctx, seed=0)

    for i in range(min(cfg.warmup, len(rays))):
        pipe.step(rays[i].to(cfg.device))
    torch.cuda.synchronize()
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False) as prof:
        for i in range(cfg.warmup, min(cfg.warmup + cfg.chunks, len(rays))):
            pipe.step(rays[i].to(cfg.device))
        torch.cuda.synchronize()
    averages = prof.key_averages()
    rows = sorted(averages, key=lambda event: -event.device_time_total)
    total = sum(event.device_time_total for event in averages)
    print(f"total CUDA {total / 1e3:.1f} ms over "
          f"{min(cfg.chunks, len(rays) - cfg.warmup)} chunks")
    for event in rows[:28]:
        print(f"{event.device_time_total / 1e3:9.2f} ms  x{event.count:<5} "
              f"{event.key[:100]}")


def stage():
    cfg = HarnessConfig.from_env(chunks_default=10, warmup_default=2)
    _, cond, ctx, rays = load_fixture(cfg)
    pipe = build_pipeline(cfg, cond, ctx, rays)
    start_pipeline(pipe, cond, ctx, seed=0)

    stats = defaultdict(list)
    pipe.dit.forward = Timed(stats, "dit", pipe.dit.forward)
    pipe.refiner = Timed(stats, "refiner", pipe.refiner)
    pipe.decoder = Timed(stats, "decoder", pipe.decoder)
    gc.collect()
    torch.cuda.empty_cache()

    for i in range(cfg.warmup):
        pipe.step(rays[i].to(cfg.device),
                  next_rays=rays[i + 1].to(cfg.device) if i + 1 < len(rays) else None)
    stats.clear()
    torch.cuda.reset_peak_memory_stats()

    step_pairs = []
    for i in range(cfg.warmup, cfg.warmup + cfg.chunks):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        pipe.step(rays[i].to(cfg.device),
                  next_rays=rays[i + 1].to(cfg.device) if i + 1 < len(rays) else None)
        e.record()
        step_pairs.append((s, e))
    torch.cuda.synchronize()

    total = elapsed_ms(step_pairs)
    dit = elapsed_ms(stats["dit"])
    ref = elapsed_ms(stats["refiner"])
    dec_ms = elapsed_ms(stats["decoder"])
    frames = cfg.chunks * 16
    print(f"chunks {cfg.chunks} ({frames} frames): total {total:.0f} ms  "
          f"{total / frames:.1f} ms/frame  {frames / (total / 1000):.2f} fps")
    for name, ms in (("dit (all calls)", dit), ("refiner", ref),
                     ("decoder", dec_ms), ("other/overhead", total - dit - ref - dec_ms)):
        print(f"  {name:16s} {ms:8.0f} ms   {ms / total * 100:5.1f}%   "
              f"{ms / frames:6.2f} ms/frame")
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


def main():
    if len(sys.argv) == 1:
        stage()
    elif len(sys.argv) == 2 and sys.argv[1] == "kernel":
        kernel()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
