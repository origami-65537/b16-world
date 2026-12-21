# bench

GPU latency, VRAM, rendering, and quality tools for the engine.

## Standard fixture

The default input is the committed compressed Stonehenge fixture
`stonehenge_preset.pt.xz`. It contains `cond`, `ctx`, camera `poses`, and
`intrinsics`; large Pluecker ray tensors are reconstructed at load time by the
benchmark harness. Reconstruction follows the upstream camera math; any
difference from the historical materialized fixture is at floating-point
rounding level, not a different camera path. No multi-GB fixture download or
vendor checkout is needed for the standard latency/VRAM/render benchmarks.

Override the input only for controlled experiments:

```bash
B16_IO=/path/to/fixture.pt .venv/bin/python bench/profile_b16.py
```

Legacy fixtures with materialized `rays` still load, but vendor output is not
part of the standard reproduction contract.

## Main entry points

- `profile_b16.py` — per-stage latency + peak VRAM; `profile_b16.py kernel`
  for torch.profiler kernel breakdown
- `render_mp4.py` — render benchmark output for visual inspection
- `interactive_probe.py` — interactive-server timing probe; `--save-frames`
  writes per-frame JPEGs and `--actions forward,yaw_right` holds combined input
- `quality.py` — PSNR/SSIM plus seeded side-by-side grids against a saved
  baseline; always inspect the grids, not just numbers
- `vram.py live` / `vram.py snapshot` — live-tensor and allocator analysis
- `report_config.py` — machine/effective-configuration JSON report
- `make_losa_phase_masks.py` / `check_losa_variable.py` — LoSA oracle-mask and
  FlashInfer validation helpers
- `microbench.py`, `sage_graph_test.py`, `attn_variant_bench.py`,
  `tflops_sweep.py` — kernel diagnostics, not pipeline benchmarks

`harness.py` owns shared checkpoint loading, quantization calibration, compile
modes, and refiner/decoder assembly. Benchmark entry points share the demo
defaults `B16_STEPS=4` and `B16_CACHE=18`; explicit benchmark commands should
set the values they intend to measure.

## Measurement report

Store the machine/effective-configuration report beside each benchmark or
render output:

```bash
mkdir -p outputs
.venv/bin/python bench/report_config.py > outputs/b16-config-report.json
```

`outputs/` is gitignored. fps/VRAM claims still need the fixture identity,
warmup/measured chunk counts, compile mode, and visual inspection of the
output; latency or PSNR/SSIM alone is not enough.

## Periodic GPU validation

CPU CI is only a lint/unit-test supplement. The upstream checkout is needed
only for the numeric-parity test, not for the standard benchmark fixture:

```bash
mkdir -p "$HOME/b16-upstream"
git clone https://github.com/robbyant/lingbot-world-v2 "$HOME/b16-upstream/lingbot-world-v2"
git -C "$HOME/b16-upstream/lingbot-world-v2" checkout 1895d300d8ac936401689b26389f51cbd36530eb
```

On a machine with checkpoints, that pinned upstream checkout, and a CUDA 12.8
toolkit installed, run:

```bash
B16_PYTHON="$PWD/.venv/bin/python" scripts/run_gpu_validation.sh
```

The script runs full pytest with `B16_UPSTREAM_DIR`/`B16_CKPT_DIR` exported,
then demo-shaped ring+preq and online-LoSA render smokes. Set
`B16_VALIDATE_COMPILE=1` to include the slower CUDA-graph compile smoke, or
`B16_VALIDATE_LOSA=0` when FlashInfer validation is intentionally out of scope.
Do not export `B16_COMPILE` in the outer shell for this script: it leaks into
the full pytest run and fails harness-default tests that expect unmanaged
compile settings — use the `B16_VALIDATE_COMPILE=1` switch instead.

## Canonical latency reproduction

Assume checkpoints are installed as in `../docs/INSTALL.md` and `CKPT` points
at that root:

```bash
export CKPT="$PWD/checkpoints"
```

step3/cf18 ring+preq, steady chunks 9–11:

```bash
PYTHONPATH=engine PYTORCH_ALLOC_CONF=expandable_segments:True \
B16_DIT_DIR=$CKPT/lingbot-world-v2-1.3b-causal-fast/transformers \
B16_AUX_DIR=$CKPT/lingbot-1.3b \
B16_CHUNKS=3 B16_WARMUP=9 B16_COMPILE=reduce-overhead B16_COMPILE_AUX=1 \
B16_ATTN=sage B16_QUANT_GEMM=1 B16_QUANT_GEMM_STATIC=1 \
B16_STEPS=3 B16_CACHE=18 B16_RING_CACHE=1 B16_SAGE_PREQ=1 \
.venv/bin/python bench/profile_b16.py
```

Use `B16_WARMUP=7` for cache=14 so every ring position is compiled before
measurement.

steps=4/cf18 online LoSA reproduction:

```bash
PYTHONPATH=engine PYTORCH_ALLOC_CONF=expandable_segments:True \
B16_DIT_DIR=$CKPT/lingbot-world-v2-1.3b-causal-fast/transformers \
B16_AUX_DIR=$CKPT/lingbot-1.3b \
B16_CHUNKS=12 B16_WARMUP=10 B16_COMPILE=reduce-overhead B16_COMPILE_AUX=1 \
B16_ATTN=sage B16_QUANT_GEMM=1 B16_QUANT_GEMM_STATIC=1 \
B16_STEPS=4 B16_CACHE=18 B16_RING_CACHE=1 B16_SAGE_PREQ=1 \
B16_KV_I8=1 B16_CAPTURE_I8=1 B16_LOSA=online B16_LOSA_START=6 \
B16_LOSA_REFRESH_EVERY=4 \
.venv/bin/python bench/profile_b16.py
```

Use `B16_CACHE=14 B16_WARMUP=9` for cache=14, or `B16_STEPS=3` to
reproduce the steps=3 row. These warmup counts cover every ring position and
the first sparse physical-slot reuse. The first denoise step on refresh chunks
measures exact block masses, stores one mask per physical ring slot, and uses
dense attention until that slot has been measured. Online LoSA currently
requires `B16_AGE_CACHE=0`.

## Sol-Attn spike result

Closed PR [#91](https://github.com/origami-65537/b16-world-dev/pull/91)
evaluated a rectangular Sol-Attn spike against the b16 rolling-cache shape.
It is not a migration candidate today: tau=1.3 did not clearly beat the
same-shape LoSA kernel, tau=2.0 only reached speed-comparable territory, and
both routed settings drifted much farther from the dense reference than the
Sage control (mean PSNR 19.73/17.96 vs 28.36 dB over 8 chunks). The spike
scripts and raw measurements remain in PR #91 for reference, while the engine
stays on LoSA.

## Quality comparison

Create a trusted baseline once:

```bash
PYTHONPATH=engine B16_CHUNKS=8 B16_SAVE_REF=outputs/b16-baseline.pt \
.venv/bin/python bench/quality.py
```

Compare later runs against it:

```bash
PYTHONPATH=engine B16_CHUNKS=8 B16_BASELINE=outputs/b16-baseline.pt \
.venv/bin/python bench/quality.py
```

The grids in `outputs/b16_quality/` are part of the result. A good PSNR/SSIM
number with corrupted grids is not a pass.

For server-side visual controls, capture a deterministic short sequence and
inspect the JPEGs rather than relying on throughput alone:

```bash
.venv/bin/python bench/interactive_probe.py --chunks 6 --prompt preset:stonehenge \
  --actions forward,yaw_right --save-frames outputs/capture-stonehenge
```

`preset:stonehenge` uses the bundled fixture; any other `preset:<name>`
requires a matching file in the preset directory (see `../app/README.md`).
