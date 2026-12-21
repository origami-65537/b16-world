# AGENTS.md — task map and correctness rules for agentic work

Guidance for coding agents working in this repository. Read the row matching
your task before editing, then the correctness rules below — they exist
because each one has already burned engineering time.

## Task → documentation map

| Task | Read first |
|---|---|
| Environment setup, CUDA toolkit, porting (sm89/ROCm) | [docs/INSTALL.md](docs/INSTALL.md) |
| Runtime flags, speed/quality tuning | [docs/FLAGS.md](docs/FLAGS.md), [bench/README.md](bench/README.md) |
| Demo server, browser UI, camera controls, image presets | [app/README.md](app/README.md), `app/b16_app/make_preset.py` |
| KV cache, ring/prequantized layout, cache invariants | [docs/CACHE_STATE.md](docs/CACHE_STATE.md) |
| Kernel/attention/quantization work | `engine/b16/` module docstrings, `bench/microbench.py` |
| Benchmark reproduction, fps/VRAM claims | [bench/README.md](bench/README.md) |
| UI/protocol work without a GPU | `app/b16_app/mock_server.py`, `pytest` + `ruff check .` |

## Correctness rules (do not skip)

1. **SageAttention must be the pinned upstream source build.** PyPI/v2.2.0
   sm89 kernels omit current-stream launches; under CUDA-graph capture
   attention silently drops out of the graph, producing black output with
   deceptively fast fps. Always build with `scripts/build_sageattention.sh`
   and confirm `bench/sage_graph_test.py` prints `PASS` before trusting any
   speed or visual result.
2. **Numbers alone never pass.** Any speed/kernel/quality change requires
   visual inspection of generated frames (or `bench/quality.py` grids) in
   addition to latency/PSNR/SSIM. A good metric with corrupted output is a
   failure.
3. **`engine/b16/flags.py` is the single source of truth for runtime
   flags.** Renamed or removed flags (e.g. `B16_FP8`) and invalid
   combinations fail fast at startup — do not reintroduce legacy names in
   docs or scripts, and register new flags there rather than reading
   `os.environ` directly.
4. **Model-native quality limits are not engine bugs.** Wall penetration,
   creature/character identity drift, and eye/outline smear in realistic
   close-up portraits (flat-shaded 2D anime hides latent error and looks
   better) are properties of the LingBot-World v2 model itself. Quantization,
   LoSA, seed, or prompt tuning will not fix them — do not go hunting for an
   engine regression. Conversely, never declare a quality root cause
   "confirmed" without a control run.
5. **Early-session fps dip is expected.** Dense cache fill and the first
   online-LoSA measurement slow the first chunks; steady-state throughput is
   the only meaningful regression signal. Measure after warmup covering every
   ring position (and the first sparse slot reuse for LoSA).
6. **Text-only starts drift.** Starts without an image/preset use zero image
   conditioning and drift more than the `stonehenge` default; that is a
   debugging path, not a quality reference.
7. **Do not export `B16_COMPILE` around `scripts/run_gpu_validation.sh`.**
   It leaks into the full pytest run and fails harness-default tests. Use
   `B16_VALIDATE_COMPILE=1` instead (see [bench/README.md](bench/README.md)).
8. **The Wan VAE half-resolution fallback is degraded output.** fp32
   diffusers-VAE encoding matches the original Wan VAE bit-for-bit; the
   stripe/ghost artifacts historically came from the silent half-res encode
   fallback. Never use fallback output as a quality reference — preset
   encoding (`make_preset`) rejects it for that reason.
9. **Benchmark claims need context.** Report commit SHA, GPU, effective
   `B16_*` flags (`bench/report_config.py` captures them), warmup/measured
   chunk counts, and compile mode alongside any fps/VRAM number.
10. **CPU tests are a supplement, not validation.** `pytest`/`ruff` run
    without a GPU, but kernel/graph/numerics validation requires the periodic
    GPU run (`scripts/run_gpu_validation.sh`).

## Licensing boundary

Files derived from Apple FastFrames (`engine/b16/refiner.py`,
`engine/b16/pixel_decoder.py`, `engine/b16/conditioning.py`) retain Apple
Sample Code License notices in their headers alongside
`engine/b16/licenses/AppleSampleCode.txt` — keep those headers and packaged
license texts intact. Upstream LingBot `wan` code and model weights must never
be copied into this repository. The bundled `.pt.xz` preset artifacts are
data artifacts, not Apache-2.0 project code; keep their `NOTICE` license and
provenance terms intact and never relicense them. New original code is
Apache-2.0. See `NOTICE`.
