# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Render the b16 pipeline to an mp4 for visual inspection.

    B16_OUT=outputs/out.mp4 python bench/render_mp4.py

Common model/pipeline environment is shared with the other benchmarks via
``harness.py``.
"""
import torch
from bench_paths import output_path
from harness import HarnessConfig, build_pipeline, load_fixture, start_pipeline


def main():
    import imageio.v2 as imageio

    cfg = HarnessConfig.from_env(chunks_default=8, warmup_default=0)
    out = output_path("B16_OUT", "b16_render.mp4")
    _, cond, ctx, rays = load_fixture(cfg)
    pipe = build_pipeline(cfg, cond, ctx, rays)
    start_pipeline(pipe, cond, ctx, seed=0)

    frames = []
    for i in range(min(cfg.chunks, len(rays))):
        px = pipe.step(
            rays[i].to(cfg.device),
            next_rays=rays[i + 1].to(cfg.device) if i + 1 < len(rays) else None,
        )[0].cpu().float() / 2 + 0.5
        frames.append(px[3:] if i == 0 else px)
        print(f"chunk {i} done", flush=True)
    arr = (torch.cat(frames).clamp(0, 1) * 255).byte()
    imageio.mimsave(out, arr.permute(0, 2, 3, 1).numpy(), fps=16)
    print("wrote", out, arr.shape[0], "frames")


if __name__ == "__main__":
    main()
