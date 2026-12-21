# Runtime flag inventory

This file inventories the `B16_*` environment switches currently referenced
by the engine, app, benchmarks, and tests. It is intentionally explicit about
whether a flag is part of the validated interactive demo, a debug or
implementation selector, internal, or only a benchmark harness input.
Measured quality-changing options outside the canonical interactive demo are
comparison or debug tradeoffs rather than untriaged experiments.

## Demo path

Demo/server flags in this section are parsed by `engine/b16/flags.py`.
Invalid types, out-of-range numeric values, and known-incompatible flag combinations fail fast; legacy aliases are not accepted. Servers validate the complete registry at startup, and values are frozen for the process lifetime after first use/validation.

The validated demo-like profile is intentionally narrow: cf18, ring cache, Sage preq/direct, compact int8 KV/capture, quantized GEMM with static scales, and the default Triton/fused kernels. Values outside that profile are fallback, comparison, or unvalidated configurations rather than equally supported demo choices.

`B16_PROFILE` selects a validated bundle before individual environment overrides are applied. `demo` is steps3/cf18, ring+preq, compact int8 KV/capture, Sage attention, quantized GEMM with static scales, and CUDA-graph compile. `demo-losa` adds online LoSA starting at chunk 6 with FlashInfer-primary layout and refresh every 4 chunks. Explicit `B16_*` environment values still override the corresponding profile value; `flags.effective_snapshot()` reports the frozen value and source layer (`registry-default`, `profile:<name>`, `environment`, or `harness-override`) for every registered flag.

| flag | default | meaning |
|---|---:|---|
| `B16_PROFILE` | `reference` | Validated runtime profile: `reference` (registry defaults), `demo`, or `demo-losa`. |
| `B16_QUANT_GEMM` | `0`; reproduction commands set `1` | DiT quantized GEMM scope; preferred implementation is Triton int8, with fp8 E4M3 as fallback. Renamed from `B16_FP8`; the old spelling is rejected explicitly rather than silently ignored. |
| `B16_QUANT_GEMM_STATIC` | unset/off | Use calibrated static scales rather than dynamic calibration. Renamed from `B16_FP8_STATIC`. This controls quantized-GEMM activation scales only; Sage preq V-scale calibration is independent. |
| `B16_ATTN` | `auto`, or `tri8` for CUDA-graph compile modes in the shared benchmark harness; reproduction commands set `sage` | Attention backend (`auto`, `sdpa`, `sage`, or `tri8`); explicit `sage` fails instead of silently falling back when unavailable. |
| `B16_COMPILE` | unset/`0` | DiT compile mode (`0`, `1`, `default`, `reduce-overhead`, `max-autotune`, `max-autotune-no-cudagraphs`); `reduce-overhead` enables CUDA graphs. |
| `B16_COMPILE_AUX` | unset/`0` | Compile refiner/decoder auxiliaries with the same strict mode values as `B16_COMPILE`. |
| `B16_STEPS` | `4` | Denoise steps per chunk. 3 is the speed/quality sweet spot; 4 is the upstream recipe. |
| `B16_CACHE` | `18` | KV cache length in frames. cf18 is the validated coherent configuration. |
| `B16_RING_CACHE` | `0` | Fixed-position rolling ring KV slots. Requires `(cache_frames - sink_frames)` to be a positive multiple of the chunk length; misaligned configurations fail during startup validation. |
| `B16_SAGE_PREQ` | `0` | Prequantized Sage self-attention rolling-K/V cache path. It applies only to `auto`/`sage` self-attention; explicit `sdpa`/`tri8` uses the unquantized cache path. Static text cross-attention prequantization is automatic when supported. The derived cache also needs calibrated per-layer Sage V scales; the server and shared benchmark harness measure them in the same two-chunk eager calibration pass whenever this preq path is enabled, independently of `B16_QUANT_GEMM_STATIC`, and fail at startup if Sage attention was not actually observed. |
| `B16_KV_I8` | auto-on for ring+preq | Compact int8+scale ring master; `0` selects bf16 master. |
| `B16_CAPTURE_I8` | default on | Compressed int8 canonical capture for the refiner. |
| `PYTORCH_ALLOC_CONF=expandable_segments:True` | unset | Recommended on 16 GB cards for cf18 ring+preq to avoid allocator fragmentation. |

## Debug/comparison quality/speed tradeoffs

These flags change the model computation and therefore require visual
validation, not just latency numbers.

| flag | default | status |
|---|---:|---|
| `B16_REFINER_EVERY` | `1` | Run the refiner every N chunks. Skipped chunks still write final noisy K/V to the compact master. Comparison/debug quality-speed tradeoff; not part of the canonical interactive demo profile. |
| `B16_AGE_CACHE` | `0` | `timesparse` uses the temporal-keyframe cf18 attention cache. Comparison/debug quality-speed tradeoff, not part of the canonical interactive demo profile. Validated only for CUDA, `B16_CACHE=18`, ring cache, Sage preq/direct, and non-`0` compact int8 KV. Unsupported combinations fail during startup validation. |
| `B16_REFINER_GROUP` | implementation default | Refiner grouped-head width/tuning knob used by benchmarks. |
| `B16_REFINER_KEEP_BF16` | off | Keep additional bf16 refiner tensors for debugging. |
| `B16_KV_FP8EMU` | off | FP8-emulation KV debug path. |
| `B16_DEBUG_NAN` | off | Extra NaN debugging in the pipeline. |
| `B16_VRAM_TRIM_GB` | `1.25` | Reserved-minus-allocated VRAM threshold in GiB for occasional cache trimming; `0` disables. |

## LoSA block-sparse attention

LoSA is a validated opt-in attention mode for the interactive demo. It requires
`flashinfer-python==0.7.1` and the complete CUDA 12.8 toolkit environment
documented in `docs/INSTALL.md`. Interactive model-server startup validates
the required flag combination: `B16_ATTN=auto|sage`, `B16_RING_CACHE=1`,
`B16_SAGE_PREQ=1`, `B16_SAGE_DIRECT=1`, and `B16_KV_I8!=0`. The rolling
local window must also contain whole chunks (cf18 satisfies
`(18 - 6) % 4 == 0`). Oracle mode
additionally requires `B16_LOSA_MASK`. Every LoSA mode requires
`B16_AGE_CACHE=0` because LoSA always uses the FlashInfer-primary cache layout.

| flag | default | meaning |
|---|---:|---|
| `B16_LOSA` | `0` | `dense`, `oracle`, or `online` block-sparse attention mode. |
| `B16_LOSA_START` | `0` | First chunk index at which LoSA becomes active. |
| `B16_LOSA_MASK` | unset | Comma-separated oracle phase-mask files. |
| `B16_LOSA_MASS_THRESHOLD` | `0.975` | Exact attention mass retained by online mask selection. Oracle masks use the threshold baked in at generation time by `LOSA_MASS_THRESHOLD` (default `0.99`). |
| `B16_LOSA_REFRESH_EVERY` | `4` | Minimum online mask refresh period in chunks, rotating physical ring slots. |

Oracle mask generation also uses `LOSA_TARGET_CHUNKS`, `LOSA_MASK_OUTFMT`,
and `LOSA_MASS_THRESHOLD` in `bench/make_losa_phase_masks.py`.

## Model/data/app configuration

| flag | meaning |
|---|---|
| `B16_CHECKPOINT_ROOT` | Shared benchmark/server checkpoint root; defaults to `checkpoints/` in the repository. |
| `B16_DIT_DIR` | DiT checkpoint directory. |
| `B16_AUX_DIR` | Auxiliary checkpoint directory containing `kv_refiner.safetensors` and `pixel_decoder.safetensors`. |
| `B16_DEVICE` | Torch device override. |
| `B16_IO` | Benchmark input fixture. The standard compressed fixture stores `cond`, `ctx`, camera `poses`/`intrinsics`; legacy materialized `rays` fixtures are also accepted. |
| `B16_OUT` | Output mp4/image path for render scripts. |
| `B16_T5_ID`, `B16_VAE_ID`, `B16_VAE_SUBFOLDER` | Hugging Face model ids/subfolders. |
| `B16_HOST`, `B16_PORT` | App server bind host/port; host defaults to loopback `127.0.0.1` (set `0.0.0.0` explicitly for remote access), and port `0` requests an OS-assigned ephemeral port. |
| `B16_PYTHON` | Python executable override in `scripts/run_interactive_server.sh`. |
| `B16_MOCK_MS` | Mock-server artificial delay. |
| `B16_SERVER_WARMUP_CHUNKS` | Override server compile/CUDA-graph warmup length; default covers ring eviction and, for LoSA, first sparse ring-slot reuse. |
| `B16_STONEHENGE_PRESET` | Override the preset tensor path used when the prompt is `stonehenge`/`preset:stonehenge`. Defaults to the bundled compressed `bench/stonehenge_preset.pt.xz`, with legacy uncompressed/full-fixture fallbacks for local benchmark checkouts. |
| `B16_IMAGE_PRESET` | Precomputed custom image preset created by `python -m b16_app.make_preset`; used when the browser prompt is `preset:custom`/`preset:image`/`preset`. |
| `B16_PRESET_DIR` | Directory for named custom presets. `preset:greatwall` loads `greatwall.pt.xz` (or `.pt`) here; default is `outputs/presets/` beside the app source tree. Names are limited to letters, digits, `_`, and `-`. |
| `B16_CAMERA_TURN_DEG` | Keyboard rotation degrees per latent frame; default `3.0`. Translation remains direction-only because live camera rays are normalized per chunk. |
| `B16_CAL_PROMPT` | Server calibration prompt. |
| `B16_CROSS_ATTN` | Cross-attention fixture selector in benchmark scripts. |
| `B16_STEP_IDX` | Comma-separated denoise-step indices used by benchmark render/probe scripts. |

## Debug/implementation selectors

These switches select or disable implementation kernels. They are useful for
bisecting numerical or CUDA-graph/kernel bugs, but they are not free demo
configuration dimensions: the validated demo path leaves them at `1`.
Invalid combinations can be slower or numerically different and require GPU
validation.

| flag | default | meaning |
|---|---:|---|
| `B16_SAGE_DIRECT` | `1` | Direct Sage preq path; `0` is a debug fallback. |
| `B16_FFN_GELUQ` | default on | FFN up-GEMM gelu+int8 epilogue; `0` disables. It is effective only when the Triton int8 path and calibrated static activation scales are both present; otherwise the normal FFN runs. |
| `B16_ROPE_QMASTER` | `1` | Fuse RoPE into ring qmaster quantization; `0` disables for debugging. |
| `B16_ROPE_TRITON` | default on where available | Triton RoPE implementation selector. |
| `B16_QK_TRITON` | `1` | QK/RoPE Triton implementation selector. |
| `B16_TRITON_MM` | `1` | Triton grouped GEMM implementation in fp8/refiner code; strict `0` disables it. |
| `B16_REFINER_GEMM` | `auto` | Refiner GEMM implementation: `auto` uses grouped int8 when available and otherwise tensorwise fp8; explicit modes are `bf16`, `int8`, `fp8`, and `fp8-rowwise`. |

## Benchmark/test harness inputs

These flags configure measurement or debugging harnesses rather than the
engine semantics. They should not normally be copied into application launch
commands.

| flag | use |
|---|---|
| `B16_CHUNKS`, `B16_WARMUP` | Number of measured/warmup chunks in profiling and rendering. |
| `B16_BASELINE`, `B16_SAVE_REF`, `B16_GRID_DIR` | Quality comparison references and grid-output locations. |
| `B16_UPSTREAM_DIR`, `B16_CKPT_DIR` | Pinned upstream numeric-parity test inputs. |
| `B16_SNAP`, `B16_SNAP_LO`, `B16_SNAP_HI` | VRAM snapshot range in `bench/vram.py snapshot`. |
| `B16_STEPS_ITERS` | Microbenchmark iteration count. |

## Usage rule of thumb

For the validated demo-like path, copy commands from `bench/README.md`
verbatim and change only checkpoint/input/output locations. Do not combine
`B16_AGE_CACHE`, LoSA, refiner-interval, and debug flags unless the
combination is explicitly documented and visually validated.
