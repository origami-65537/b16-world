# b16-world

[日本語README](README_ja.md)

A real-time(-ish) interactive world-model engine for Blackwell consumer GPUs,
built piece-by-piece from [Apple's FastFrames](https://github.com/apple-aiml-research/ml-fastframes)
and the [LingBot-World v2](https://github.com/robbyant/lingbot-world-v2) demo
pipeline. Validated reference measurements on an RTX 5060 Ti:

![Interactive Stonehenge demo with keyboard camera control](docs/demo.webp)

*Benchmark hardware: RTX 5060 Ti 16 GB.*

| config | latency | fps | peak VRAM |
|---|---|---|---|
| steps=3, cache=18, ring+preq | 72.9 ms/frame | ~13.7 | 10.37 GiB |
| steps=4, cache=18, ring+preq + online LoSA | 70.8 ms/frame | ~14.1 | 10.77 GiB |
| steps=4, cache=14, ring+preq + online LoSA | 64.8 ms/frame | ~15.4 | 9.59 GiB |
| steps=3, cache=18, ring+preq + online LoSA | 57.4 ms/frame | ~17.4 | 10.76 GiB |

All rows use quantized GEMM with static scales, pinned upstream SageAttention,
CUDA graphs, compact int8 KV/capture, and the fused refiner repair path.
Online-LoSA rows start sparse attention at chunk 6 and refresh masks every 4
chunks. One chunk is 16 output frames. steps=3 is the speed/quality sweet spot;
steps=4 is the reference recipe, while steps=2 is measurable but accumulates
visible smear.

## Quick start

Prerequisites: Linux x86-64, an sm120 NVIDIA GPU, a complete CUDA 12.8
toolkit (`CUDA_HOME` set to it, or installed at `$HOME/cuda-env` or
`/usr/local/cuda` for auto-detection), `uv`, Hugging Face network access,
and about 35 GB of free disk. LingBot-World v2 weights are non-commercial.

The full setup — CUDA toolkit, Python environment, the pinned SageAttention
build with its mandatory CUDA-graph validation, and checkpoint download —
is in [docs/INSTALL.md](docs/INSTALL.md). With everything in place:

```bash
./scripts/run_interactive_server.sh
# open http://127.0.0.1:8160/
```

If the prepared checkpoints live elsewhere:

```bash
B16_CHECKPOINT_ROOT=/path/to/checkpoints ./scripts/run_interactive_server.sh
```

The default `stonehenge` preset is bundled as `bench/stonehenge_preset.pt.xz`;
no multi-GB fixture download is needed for the default scene. First startup
compiles kernels and takes a few minutes. Camera input is sampled once per
chunk boundary (16 output frames = 1 second of video); this is not a
per-frame low-latency control loop. Browser image upload and offline custom
presets are documented in [app/README.md](app/README.md).

## Hardware support

RTX 5060 Ti 16 GB/sm120 is the validated reference. The intended support
envelope is 16 GB+ sm120 GeForce cards — RTX 5060 Ti, 5070 Ti, 5080, and
5090 — but only the 5060 Ti numbers are validated here. As a rough 16 fps
feasibility guide, the GPU needs about 400 GB/s or more memory bandwidth and
fp8/int8 tensor throughput in the ~180 TFLOPS/TOPS class; kernel support and
visual quality still decide whether a port is actually usable.

RTX 5070-class 12 GB cards are below the support line. The Stonehenge pipeline
peak is around 10.4–10.8 GiB, so they may be feasible only with offline or
pre-start precomputed initial-image conditioning; runtime image upload uses
additional VAE encoder memory and is not part of that estimate.

sm89/Ada is an experimental non-LoSA port, and ROCm is unsupported. See the
porting notes in [docs/INSTALL.md](docs/INSTALL.md).

## Layout

- `engine/` — causal DiT, rolling KV cache, KV refiner, pixel decoder, and
  quantized/Triton/SageAttention kernels.
- `app/` — websocket demo server and camera-control UI.
- `bench/` — profiling, quality gates, VRAM tools, and reproduction commands.
- `docs/` — installation ([INSTALL.md](docs/INSTALL.md)), flags
  ([FLAGS.md](docs/FLAGS.md)), cache invariants
  ([CACHE_STATE.md](docs/CACHE_STATE.md)), and porting notes.

## Development

The UI and websocket protocol can be exercised without a GPU or model
weights via `app/b16_app/mock_server.py`, and the CPU unit tests run with
`pytest` plus `ruff check .`. [AGENTS.md](AGENTS.md) maps common tasks to
the documents that govern them and lists the correctness rules (CUDA-graph
validation, visual inspection, flag registry) that apply to engine work.

## Configuration and quality

The interactive launcher selects `B16_PROFILE=demo-losa`; use
`B16_PROFILE=demo` for the non-LoSA validated demo path. Individual `B16_*`
overrides are for controlled experiments. WASD movement and left/right yaw are
the upstream-aligned controls. R/F vertical movement and up/down pitch are
available only after enabling `extra controls` in the Esc settings; they are
outside the upstream interactive action distribution and may degrade quality.
Keyboard rotation speed is adjustable with `B16_CAMERA_TURN_DEG` (degrees
per latent frame; default `3.0`). cf18 ring+preq requires enough warmup for
every ring position. Quality-changing options such as LoSA, timesparse cache,
and refiner skipping require long-run visual inspection, not just latency or
PSNR/SSIM. See [docs/FLAGS.md](docs/FLAGS.md) and
[bench/README.md](bench/README.md). When reporting fps/VRAM, record the
commit, GPU, library versions, effective `B16_*` flags, and warmup/measured
chunks — `bench/report_config.py` captures the machine/configuration half as
JSON:

```bash
mkdir -p outputs
.venv/bin/python bench/report_config.py > outputs/b16-config-report.json
```

## References

- Gene Chou et al.,
  [FastFrames: Video Generation at Interactive Latency](https://arxiv.org/abs/2611.23226) —
  the upstream FastFrames paper.
- Zelin Gao et al.,
  [Infinite Worlds with Versatile Interactions](https://arxiv.org/abs/2607.07534) —
  the LingBot-World v2 technical report.
- Enhuai Liu et al.,
  [LoSA: Near-Lossless Sparse Attention for Training-Free Video Diffusion Acceleration](https://arxiv.org/abs/2608.12032) —
  the algorithmic reference for b16-world's oracle/online LoSA modes;
  implementation details are in [docs/FLAGS.md](docs/FLAGS.md) and
  [docs/CACHE_STATE.md](docs/CACHE_STATE.md).

## License and model weights

Newly written original code is Apache-2.0 except where file headers say
otherwise. Some engine files are derived from Apple FastFrames sample code and
carry the Apple Sample Code License notice in their headers/packaged licenses.
The bundled `.pt.xz` data artifacts are not Apache-2.0 project code.
`bench/stonehenge_preset.pt.xz` is derived LingBot data and
conservatively CC BY-NC-SA 4.0; `app/b16_app/presets/greatwall.pt.xz` is a
derived LingBot example artifact under the same CC BY-NC-SA 4.0 terms.
See `NOTICE`; Stonehenge provenance is documented in
`bench/STONEHENGE_PRESET.md`.

Model weights are not bundled in this repository. LingBot-World v2 DiT weights
are CC BY-NC-SA 4.0 and non-commercial only. The install flow downloads a
separate preconverted umT5 mirror (Apache-2.0, repackaged from the
`ai-toolkit` conversion of Google's umT5-XXL) and the Wan2.1 VAE under its
upstream license. Keep weights in a local checkpoint directory and point the
launcher at it.
