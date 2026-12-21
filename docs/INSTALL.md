# Installation on Linux + Blackwell GPUs

This is the reference environment for reproducing the interactive server and
the reported 5060 Ti numbers. RTX 5060 Ti 16 GB is validated. The intended
sm120 support envelope is 16 GB+ RTX 5060 Ti/5070 Ti/5080/5090 cards, but
their performance numbers are not yet validated here. RTX 5070-class 12 GB
cards, sm89/Ada, and ROCm are outside this validated install contract; see
the porting notes below before attempting those ports.

## Validated host baseline

- Linux x86-64 with an NVIDIA driver compatible with CUDA 12.8
  (the development box used driver 595.99.02; a newer CUDA-12.8-capable
  driver should also work)
- Python 3.10 for the exact locked reproduction (newer Python versions may
  work, but then the lockfile/direct wheel URLs do not apply)
- PyTorch `2.9.1+cu128`
- CUDA toolkit **12.8** with `nvcc`, `ptxas`, `nvvm/bin/cicc`, headers and
  runtime libraries (CUDA 12.8.93 validated)
- gcc/g++ 13.4 or another gcc version supported by CUDA 12.8; gcc 15 is not
- `flashinfer-python==0.7.1` for LoSA sparse attention
- SageAttention upstream commit `cd00653e84f8ad2e456c71d8ce1a915b13a960f3`;
  older v2.2.0/PyPI builds omit current-stream CUDA launches and are not valid
  for CUDA-graph execution
- at least about 35 GB free disk for the Python environment, CUDA toolkit,
  checkpoints and JIT/build caches; 16 GB VRAM for the interactive profile

Python dependency constraints have two different roles. CUDA-facing or
model-behavior-sensitive components remain exact in `pyproject.toml`: PyTorch
`2.9.1+cu128`, transformers `5.20.2`, diffusers `0.33.1` and FlashInfer
`0.7.1` are part of the validated numerical/toolchain contract. Pure-Python
support packages use bounded compatible ranges there; their exact versions are
not intrinsic requirements. For a clean reproduction,
`requirements-cu128.lock` is authoritative and pins the complete validated
transitive dependency set. Dependencies used only by benchmark or upstream-parity
harnesses are in the `bench` extra rather than the base engine install.

Do not mix CUDA 12.x and 13.x toolkit pieces. FlashInfer JIT resolves all of
`nvcc`, `ptxas`, `cicc`, headers and `libcudart` from `CUDA_HOME`; a partial
or mixed toolkit fails at first use.

## 1. Install a complete CUDA 12.8 toolkit

Any complete CUDA 12.8 toolkit is acceptable. A small user-local conda/mamba
toolkit avoids changing system CUDA:

```bash
micromamba create -y -p "$HOME/cuda-env" -c nvidia -c conda-forge \
    cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-cccl=12.8
micromamba install -y -p "$HOME/cuda-env" -c conda-forge \
    gcc_linux-64=13 gxx_linux-64=13

# conda toolkits normally provide lib/ but some Linux CUDA build paths probe
# lib64/. FlashInfer's JIT linker is one of them.
[ -e "$HOME/cuda-env/lib64" ] || ln -s lib "$HOME/cuda-env/lib64"
```

If using a system CUDA installation instead, set `CUDA_HOME` to that toolkit
and make sure its host compiler is supported. The launcher and build scripts
use `$CUDA_HOME` when set, and otherwise auto-detect `$HOME/cuda-env` or
`/usr/local/cuda` when they contain `nvcc`. Check before continuing:

```bash
export CUDA_HOME="$HOME/cuda-env"
# Needed by manual FlashInfer/benchmark builds when the system default gcc is too new.
if [ -x "$CUDA_HOME/bin/x86_64-conda-linux-gnu-g++" ]; then
    export NVCC_PREPEND_FLAGS="-ccbin $CUDA_HOME/bin/x86_64-conda-linux-gnu-g++"
fi
"$CUDA_HOME/bin/nvcc" --version
ls "$CUDA_HOME/bin/ptxas" "$CUDA_HOME/nvvm/bin/cicc" "$CUDA_HOME/lib64/libcudart.so"
```

## 2. Create the Python environment

[`uv`](https://docs.astral.sh/uv/) is recommended because `pyproject.toml`
uses uv's PyTorch CUDA index mapping. From the b16-world repository root:

```bash
uv venv --seed --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements-cu128.lock
uv pip install --python .venv/bin/python --no-deps -e .
```

`requirements-cu128.lock` is the fully resolved Python 3.10 dependency set for
the `demo`, `bench` and `losa` extras, including transitive dependencies and
the PyTorch CUDA 12.8 index. If you intentionally want to re-resolve rather
than reproduce the validated set, use
`uv pip install --python .venv/bin/python -e '.[demo,bench,losa]'` instead.
For development add the `dev` extra.

Do not install the `attn` extra as a shortcut for demo use. It is
intentionally empty because the validated CUDA-stream fix is only in the
pinned upstream source revision; use the script in the next step.

## 3. Build upstream SageAttention

SageAttention v2.2.0's sm89 CUDA kernels omit the current CUDA stream. Under
`torch.compile(mode="reduce-overhead")` those launches are invalid during
CUDA-graph capture and attention can silently drop out of the captured graph.
Upstream merged the corresponding current-stream fix in PR380; build the
pinned post-fix source revision:

```bash
./scripts/build_sageattention.sh .venv/bin/python
```

The script downloads the pinned upstream commit
`cd00653e84f8ad2e456c71d8ce1a915b13a960f3` (upstream PR380 included), builds
for `TORCH_CUDA_ARCH_LIST=12.0`
by default, and installs into the selected Python environment. It needs a GPU
build host with enough RAM; parallel nvcc jobs are intentionally limited
(`EXT_PARALLEL=1`, `MAX_JOBS=3`). Override those variables on larger machines.

Validate the result before benchmarking or trusting fps numbers:

```bash
PYTHONPATH=engine CUDA_VISIBLE_DEVICES=0 .venv/bin/python bench/sage_graph_test.py
```

It must print `PASS`. If it does not, speed numbers are meaningless because
attention may be absent from the CUDA graph.

## 4. Download checkpoints

Model weights are not bundled in this repository; the commands below download
them separately from Hugging Face. LingBot-World v2 is
CC BY-NC-SA 4.0 and non-commercial only. The commands below use the same
layout expected by `scripts/run_interactive_server.sh` (`./checkpoints`):

```bash
mkdir -p checkpoints

# FastFrames KV refiner and pixel decoder for the LingBot 1.3B model.
.venv/bin/hf download apple/FastFrames-S \
    --include 'lingbot-1.3b/*' --local-dir checkpoints

# LingBot-World v2 1.3B causal-fast DiT (non-commercial license).
.venv/bin/hf download robbyant/lingbot-world-v2-1.3b-causal-fast \
    --local-dir checkpoints/lingbot-world-v2-1.3b-causal-fast/transformers

# Preconverted umT5-XXL encoder in the flat BF16 HF layout used by b16.
# This avoids downloading and converting the Wan-format T5 checkpoint.
.venv/bin/hf download 65537k/umt5-xxl-encoder-bf16 \
    --revision 0003bcfba0df5453877a4a0dcb45ff43cf0a52d5 \
    --local-dir checkpoints/umt5-xxl-bf16-hf
```

`hf download` reuses the Hugging Face cache, so re-runs and interrupted
downloads do not re-fetch completed files. The 14B repo also hosts
`Wan2.1_VAE.pth` and `google/umt5-xxl/*`; those are only needed by upstream's
own demo pipeline, not by the b16 server, benchmarks, or the parity test, so
they are intentionally not part of this setup. The umT5 mirror repackages the
weight shards/config from the Apache-2.0 `ai-toolkit/umt5_xxl_encoder`
conversion of the Apache-2.0 `google/umt5-xxl` encoder into the flat
fast-tokenizer layout used by b16; tokenizer files are likewise derived from
`google/umt5-xxl`. The mirror is pinned by commit for reproducibility.

Precomputed image presets use the Wan2.1 diffusers VAE in fp32 and reject
the half-resolution fallback so degraded presets are not produced silently.
Browser runtime upload may still use that fallback because the interactive
pipeline is already resident; the VAE can be left as the default HF id and
downloaded lazily, or pre-populated with:

```bash
.venv/bin/hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --include 'vae/*'
```

The expected checkpoint layout is:

```text
checkpoints/
  lingbot-1.3b/
    kv_refiner.safetensors
    pixel_decoder.safetensors
  lingbot-world-v2-1.3b-causal-fast/transformers/
    config.json
    model-00001-of-00006.safetensors ...
  umt5-xxl-bf16-hf/
    config.json
    tokenizer files
    model-00001-of-00003.safetensors ...
    model.safetensors.index.json
```

## 5. Run the interactive server

```bash
./scripts/run_interactive_server.sh
# open http://127.0.0.1:8160/
```

The reference launcher uses steps=3, cache-frames=18, ring/prequantized int8
KV, quantized GEMM with static scales, pinned upstream SageAttention, CUDA graphs
and online LoSA with the FlashInfer physical layout. On the validated 5060 Ti
host this reaches about 17 fps in steady state, including browser JPEG encode.
First startup is slower: Sage/FlashInfer/TorchInductor kernels are compiled or
loaded from cache, and the server deliberately warms LoSA's first sparse ring
reuse before accepting interactive traffic.

The default prompt is `stonehenge`. Unlike a plain text-only start, this uses
the compressed bundled fixture `bench/stonehenge_preset.pt.xz` (SHA-256
`4aab90efdd995612d48cf6686749180ebd3b59fd85feac55c9405efec9e1b2c9`) as the
initial scene conditioning. Text-only starts remain available for debugging
but use zero image conditioning and drift more than image/preset starts.

Useful overrides:

```bash
B16_PORT=8161 ./scripts/run_interactive_server.sh
B16_CHECKPOINT_ROOT=/mnt/models/b16-checkpoints ./scripts/run_interactive_server.sh
CUDA_HOME=/opt/cuda-12.8 ./scripts/run_interactive_server.sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ./scripts/run_interactive_server.sh
```

Browser usage — controls, HUD, chunk-boundary input timing, image upload,
and offline custom presets — is documented in
[../app/README.md](../app/README.md).

## 6. Engine benchmark reproduction

Benchmark commands are in [../bench/README.md](../bench/README.md). They use
the same checkpoint layout and environment as the server. The key correctness
rules are:

- run `bench/sage_graph_test.py` first;
- use `TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor_$USER` if `/tmp` is
  a small tmpfs;
- measure only after enough warmup chunks for every ring position and, for
  online LoSA, the first sparse physical-slot reuse;
- report the commit SHA and all effective `B16_*` environment variables with
  any fps number (`bench/report_config.py` captures them);
- inspect the generated video, not just latency.

The standard benchmark input is the committed compressed fixture
`bench/stonehenge_preset.pt.xz`; no multi-GB fixture or vendor checkout is
required. It stores compact conditioning and camera arrays, while benchmark
harnesses reconstruct large per-chunk camera-ray tensors lazily. Quality
reference videos or saved baseline tensors remain local/generated artifacts.

## Porting notes

sm89/Ada is a plausible experimental port for the non-LoSA path because the
SageAttention kernel family is already the sm89 implementation and the Triton
kernels are JIT compiled. Rebuild with `TORCH_CUDA_ARCH_LIST=8.9`, run
`bench/sage_graph_test.py`, keep `B16_LOSA=0`, and re-measure the Triton/quant
paths before trusting performance. LoSA is separate kernel work: the current
implementation directly uses FlashInfer's sm120 block-sparse kernel, so JIT
architecture flags do not port it.

ROCm is unsupported. The PyTorch model structure can be reused, but CUDA
graphs, SageAttention, Triton quantized kernels, and FlashInfer LoSA are the
real porting work. Start with an eager bf16/SDPA correctness baseline, then
add int8/fp8-class quantized GEMM/attention; lower-precision formats are
outside the validated quality envelope. LoSA or equivalent sparse attention
may be necessary for realtime operation, but that should be decided from
measured arithmetic intensity rather than assumed.

## Troubleshooting

- **`Unsupported .version ...` from ptxas**: mixed CUDA toolkits. Use one
  complete CUDA 12.8 `CUDA_HOME`; do not copy `cicc`/`ptxas` between versions.
- **`unsupported GNU version` / C++ header errors**: the host compiler is too
  new. Use conda gcc/g++ 13 as shown above.
- **`cannot find -lcudart` from FlashInfer**: `CUDA_HOME/lib64` is missing;
  create the `lib64 -> lib` symlink for conda toolkits.
- **OOM only when starting from an uploaded image**: the Wan VAE encoder runs
  after the interactive CUDA-graph pipeline is resident. The server retries at
  half spatial resolution. For full-quality/reproducible starts, precompute a
  custom preset with `python -m b16_app.make_preset` as shown in
  [../app/README.md](../app/README.md).
- **slow first chunk/session**: first use includes kernel compilation. Warmup
  is intentional; steady-state fps must be measured after it.
