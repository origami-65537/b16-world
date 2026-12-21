# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Quality gate: compare a b16 run against a saved baseline.

Runs ``B16_CHUNKS`` chunks of the b16 pipeline with the given optimization
levers and reports per-chunk PSNR + SSIM. It also writes seeded side-by-side
frame grids because quality must never be judged by numbers alone.

Reference modes: set ``B16_SAVE_REF=/path.pt`` to save this run as the
comparison baseline; otherwise ``B16_BASELINE=/path.pt`` loads one.
"""
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from bench_paths import ROOT
from harness import HarnessConfig, build_pipeline, load_fixture, start_pipeline


def ssim(a, b):
    """Standard 11x11 gaussian SSIM on [..., C, H, W] float tensors."""
    import math
    kernel = torch.tensor(
        [math.exp(-(x - 5) ** 2 / (2 * 1.5 ** 2)) for x in range(11)],
        dtype=torch.float32, device=a.device)
    kernel = kernel / kernel.sum()
    k2d = kernel[:, None] @ kernel[None, :]

    def conv(x):
        c = x.shape[-3]
        return F.conv2d(x, k2d.expand(c, 1, 11, 11), padding=5, groups=c)

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ma, mb = conv(a), conv(b)
    sa, sb = conv(a * a) - ma * ma, conv(b * b) - mb * mb
    sab = conv(a * b) - ma * mb
    num = (2 * ma * mb + c1) * (2 * sab + c2)
    den = (ma * ma + mb * mb + c1) * (sa + sb + c2)
    return (num / den).mean()


def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return float("inf") if mse == 0 else 10 * torch.log10(
        torch.tensor(1.0 / mse)).item()


def grid_png(frames_a, frames_b, path):
    """2-row grid: reference frames on top, b16 below. Frames are [T,3,H,W] in [0,1]."""
    rows = []
    for f in (frames_a, frames_b):
        rows.append(torch.cat(list(f), dim=-1))
    img = torch.cat(rows, dim=-2).clamp(0, 1)
    arr = (img.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    try:
        import cv2
        cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    except ImportError:
        from PIL import Image
        Image.fromarray(arr).save(str(path))


def main():
    cfg = HarnessConfig.from_env(chunks_default=8, warmup_default=0)
    _, cond, ctx, rays = load_fixture(cfg)
    save_ref = os.environ.get("B16_SAVE_REF")
    base = None
    if not save_ref and os.environ.get("B16_BASELINE"):
        base = torch.load(os.environ["B16_BASELINE"],
                          map_location="cpu", weights_only=False)
    if not save_ref and base is None:
        raise ValueError(
            "quality comparison needs B16_BASELINE; use B16_SAVE_REF to "
            "create a baseline first")

    if base is not None and base.shape[0] == 0:
        raise ValueError("B16_BASELINE contains no frames")

    pipe = build_pipeline(cfg, cond, ctx, rays)
    start_pipeline(pipe, cond, ctx, seed=0)

    grid_dir = Path(os.environ.get("B16_GRID_DIR", str(ROOT / "outputs" / "b16_quality")))
    grid_dir.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(1234)
    pick = torch.randperm(16, generator=rng)[:4].sort().values

    if save_ref:
        frames_out = []
        for i in range(cfg.chunks):
            f = pipe.step(rays[i].to(cfg.device))[0]
            frames_out.append(f[3:] if i == 0 else f)
        torch.save(torch.cat(frames_out).cpu(), save_ref)
        print(f"saved baseline {sum(f.shape[0] for f in frames_out)} frames -> {save_ref}")
        return

    out = []
    frames = b = None
    for i in range(cfg.chunks):
        frames = b = None
        if cfg.device == "cuda":
            torch.cuda.empty_cache()
        frames = pipe.step(rays[i].to(cfg.device))[0].float()
        if i == 0:
            frames = frames[3:]
        n = frames.shape[0]
        s0 = 0 if i == 0 else 13 + (i - 1) * 16
        n = min(n, base.shape[0] - s0)
        if n <= 0:
            print(f"chunk {i:2d}: baseline exhausted; stopping comparison", flush=True)
            break
        frames = (frames[:n] + 1) / 2
        b = (base[s0:s0 + n].to(cfg.device).float() + 1) / 2
        line = f"chunk {i:2d}: baseline PSNR {psnr(frames, b):6.2f} dB   " \
               f"SSIM {ssim(frames, b).item():.4f}"
        out.append((i, psnr(frames, b), ssim(frames, b).item()))
        print(line, flush=True)
        idx = pick[pick < n]
        grid_png(b[idx].cpu(), frames[idx].cpu(), grid_dir / f"chunk{i:02d}.png")

    exact = sum(x[1] == float("inf") for x in out)
    ps = [x[1] for x in out if x[1] != float("inf")]
    ss = [x[2] for x in out]
    mean_ps = sum(ps) / len(ps) if ps else float("inf")
    min_ps = min(ps) if ps else float("inf")
    print(f"== {os.path.basename(cfg.io)} levers COMPILE={cfg.compile_mode} ATTN={cfg.attn} "
          f"QGEMM={cfg.quant_gemm} STEPS={cfg.steps} CACHE={cfg.cache}: "
          f"mean PSNR {mean_ps:.2f} dB  "
          f"min {min_ps:.2f}  exact chunks {exact}/{len(out)}  "
          f"mean SSIM {sum(ss) / len(ss):.4f}  "
          f"min {min(ss):.4f}")
    print(f"grids: {grid_dir}")


if __name__ == "__main__":
    main()
