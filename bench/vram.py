# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""VRAM inspection harnesses.

    python bench/vram.py live                    # live-tensor census
    python bench/vram.py snapshot                # record and analyze allocator history
    python bench/vram.py analyze outputs/snap.pickle
"""
import collections
import gc
import sys

from bench_env import env_int
from bench_paths import output_path


def analyze(path):
    import pickle
    snap = pickle.load(open(path, "rb"))
    traces = snap.get("device_traces", [])
    if not traces:
        print("no device_traces in snapshot")
        return
    live = {}
    peak_at = collections.Counter()
    max_live = 0
    for dev_tr in traces:
        for ev in dev_tr:
            if ev["action"] == "alloc":
                live[ev["addr"]] = (ev["size"], ev["frames"])
            elif ev["action"] in ("free_requested", "free_completed"):
                live.pop(ev["addr"], None)
            cur = sum(size for size, _ in live.values())
            if cur > max_live:
                max_live = cur
                peak_at = collections.Counter()
                for size, frames in live.values():
                    if frames:
                        tail = frames[-2:] if len(frames) > 1 else frames[-1:]
                        key = " <- ".join(
                            f.get("name", f.get("filename", "?")) for f in tail)
                    else:
                        key = "?"
                    peak_at[key] += size
    print(f"live-at-peak {max_live/2**30:.2f} GiB")
    for name, size in peak_at.most_common(40):
        print(f"  {size/2**20:9.1f} MiB  {name}")


def _pipeline():
    import torch  # noqa: F401
    from harness import HarnessConfig, build_pipeline, load_fixture, start_pipeline

    cfg = HarnessConfig.from_env(chunks_default=1, warmup_default=0)
    _, cond, ctx, rays = load_fixture(cfg)
    pipe = build_pipeline(cfg, cond, ctx, rays)
    start_pipeline(pipe, cond, ctx, seed=0)
    return cfg, pipe, rays


def snapshot():
    import torch

    cfg, pipe, rays = _pipeline()
    for i in range(2):
        pipe.step(rays[i].to(cfg.device))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.memory._record_memory_history(
        enabled="all", context="all", stacks="python", max_entries=400000)
    lo = env_int("B16_SNAP_LO", 2)
    hi = env_int("B16_SNAP_HI", 5)
    for i in range(lo, min(hi, len(rays))):
        pipe.step(rays[i].to(cfg.device))
    torch.cuda.synchronize()
    out = output_path("B16_SNAP", "b16_vram_snapshot.pickle")
    torch.cuda.memory._dump_snapshot(out)
    print("snapshot:", out,
          "peak", torch.cuda.max_memory_allocated() / 2**30, "GiB")
    return out


def _mem_line(i):
    import torch
    print(f"  after chunk {i}: alloc {torch.cuda.memory_allocated()/2**30:.2f} "
          f"reserv {torch.cuda.memory_reserved()/2**30:.2f} "
          f"peak {torch.cuda.max_memory_allocated()/2**30:.2f}")


def live():
    import torch

    cfg, pipe, rays = _pipeline()
    for i in range(4):
        pipe.step(rays[i].to(cfg.device))
        gc.collect()
        torch.cuda.empty_cache()
        _mem_line(i)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    print("allocated after steady:", torch.cuda.memory_allocated() / 2**30,
          "GiB; reserved:", torch.cuda.memory_reserved() / 2**30, "GiB")

    stor = {}
    tper = collections.Counter()
    for obj in gc.get_objects():
        try:
            if not torch.is_tensor(obj) or obj.device.type != "cuda":
                continue
            storage = obj.untyped_storage()
            ptr = storage.data_ptr()
        except Exception:
            continue
        if ptr not in stor or storage.nbytes() > stor[ptr][0]:
            stor[ptr] = (storage.nbytes(), str(obj.dtype), str(obj.shape))
        tper[(str(obj.dtype), str(obj.shape))] += storage.nbytes()
    total = sum(v[0] for v in stor.values())
    print(f"total live storages {total/2**30:.2f} GiB in {len(stor)} blocks")
    buckets = collections.Counter()
    for nbytes, dtype, shape in stor.values():
        buckets[f"{nbytes/2**20:8.1f}MiB {dtype} e.g.{shape[:60]}"] += nbytes
    for key, value in buckets.most_common(30):
        print(f"{value/2**20:9.1f} MiB  {key}")
    print("--- by (dtype, shape) ---")
    for (dtype, shape), value in tper.most_common(30):
        print(f"{value/2**20:9.1f} MiB  {dtype} {shape}")

    torch.cuda.reset_peak_memory_stats()
    for i in range(4, min(14, len(rays))):
        pipe.step(rays[i].to(cfg.device))
        _mem_line(i)
    print("steady peak:", torch.cuda.max_memory_allocated() / 2**30, "GiB")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    if mode == "live":
        live()
    elif mode == "snapshot":
        analyze(snapshot())
    elif mode == "analyze" and len(sys.argv) == 3:
        analyze(sys.argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
