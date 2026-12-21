#!/usr/bin/env bash
# Reproducible GPU validation gate: full pytest plus demo-shaped smokes.
# Override paths/modes with B16_* environment variables before invoking.
set -Eeuo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${B16_PYTHON:-$ROOT/.venv/bin/python}
CKPT=${B16_CHECKPOINT_ROOT:-$ROOT/checkpoints}
OUT_DIR=${B16_VALIDATION_OUT_DIR:-$ROOT/outputs}

# Path variables are validated before cd'ing into the repository. Resolve
# caller-relative paths now so they still point at the same files afterwards.
abspath() {
    # Lexically anchor caller-relative paths without resolving symlinks. In
    # particular, .venv/bin/python is often a symlink to the base interpreter;
    # resolving it would strip the virtual environment from subprocesses.
    if [[ $1 == /* ]]; then
        printf '%s\n' "$1"
    else
        printf '%s/%s\n' "$PWD" "$1"
    fi
}
if [[ $PYTHON != */* ]]; then
    resolved_python=$(command -v -- "$PYTHON" 2>/dev/null || true)
    if [[ -n $resolved_python ]]; then
        PYTHON=$resolved_python
    fi
fi
PYTHON=$(abspath "$PYTHON")
CKPT=$(abspath "$CKPT")
OUT_DIR=$(abspath "$OUT_DIR")

export B16_DIT_DIR=${B16_DIT_DIR:-$CKPT/lingbot-world-v2-1.3b-causal-fast/transformers}
export B16_AUX_DIR=${B16_AUX_DIR:-$CKPT/lingbot-1.3b}
export B16_IO=${B16_IO:-$ROOT/bench/stonehenge_preset.pt.xz}
export B16_CKPT_DIR=${B16_CKPT_DIR:-$B16_DIT_DIR}
export B16_UPSTREAM_DIR=${B16_UPSTREAM_DIR:-$HOME/b16-upstream/lingbot-world-v2}
B16_DIT_DIR=$(abspath "$B16_DIT_DIR")
B16_AUX_DIR=$(abspath "$B16_AUX_DIR")
B16_IO=$(abspath "$B16_IO")
B16_CKPT_DIR=$(abspath "$B16_CKPT_DIR")
B16_UPSTREAM_DIR=$(abspath "$B16_UPSTREAM_DIR")

if [[ -z ${CUDA_HOME:-} ]]; then
    for cuda_candidate in "$HOME/cuda-env" /usr/local/cuda; do
        if [[ -x $cuda_candidate/bin/nvcc ]]; then
            export CUDA_HOME=$cuda_candidate
            break
        fi
    done
fi
if [[ -n ${CUDA_HOME:-} ]]; then
    CUDA_HOME=$(abspath "$CUDA_HOME")
    export CUDA_HOME
fi
if [[ -n ${CUDA_HOME:-} && -x $CUDA_HOME/bin/x86_64-conda-linux-gnu-g++ ]]; then
    export NVCC_PREPEND_FLAGS="-ccbin $CUDA_HOME/bin/x86_64-conda-linux-gnu-g++"
fi
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$HOME/.cache/b16-flashinfer-cu128}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export PYTHONPATH="$ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

missing=0
for path in "$PYTHON" "$B16_DIT_DIR" "$B16_AUX_DIR" "$B16_IO" "$B16_CKPT_DIR" "$B16_UPSTREAM_DIR"; do
    if [[ ! -e $path ]]; then
        echo "missing validation input: $path" >&2
        missing=1
    fi
done
if [[ ! -x $PYTHON ]]; then
    echo "python is not executable: $PYTHON" >&2
    missing=1
fi
if [[ -z ${CUDA_HOME:-} || ! -x $CUDA_HOME/bin/nvcc ]]; then
    echo "CUDA nvcc not found; set CUDA_HOME to a complete CUDA 12.8 toolkit" >&2
    missing=1
fi
if [[ ! -f $B16_UPSTREAM_DIR/wan/modules/model_fast.py ]]; then
    echo "upstream parity source is incomplete: $B16_UPSTREAM_DIR/wan/modules/model_fast.py" >&2
    missing=1
fi
if [[ ! -f $B16_CKPT_DIR/model.safetensors.index.json ]]; then
    echo "upstream parity checkpoint is incomplete: $B16_CKPT_DIR/model.safetensors.index.json" >&2
    missing=1
fi
if (( missing )); then
    cat >&2 <<'MSG'
Set B16_PYTHON, B16_CHECKPOINT_ROOT (or B16_DIT_DIR/B16_AUX_DIR), B16_IO,
B16_CKPT_DIR, and B16_UPSTREAM_DIR for this machine. The upstream checkout
must be the commit pinned by tests/test_parity_upstream.py.
MSG
    exit 1
fi

mkdir -p "$OUT_DIR"
cd "$ROOT"

echo "== GPU full pytest (including pinned upstream parity) =="
"$PYTHON" -m pytest -q --tb=short -rf

# These values used to have shell-level defaults. Keep empty exports
# equivalent to unset so they cannot leak through as invalid empty strings
# now that the canonical bundle comes from B16_PROFILE.
for optional_override in \
    B16_ATTN B16_QUANT_GEMM B16_QUANT_GEMM_STATIC B16_STEPS B16_CACHE \
    B16_RING_CACHE B16_SAGE_PREQ B16_KV_I8 B16_CAPTURE_I8; do
    if [[ -v $optional_override && -z ${!optional_override} ]]; then
        unset "$optional_override"
    fi
done

VALIDATION_PROFILE=${B16_PROFILE:-demo}
if [[ $VALIDATION_PROFILE != demo ]]; then
    echo "run_gpu_validation.sh validates the canonical demo backend profile;" >&2
    echo "unset B16_PROFILE or use B16_PROFILE=demo" >&2
    exit 1
fi

COMMON_ENV=(
    "PYTHONPATH=$ROOT/engine"
    "PYTORCH_ALLOC_CONF=$PYTORCH_ALLOC_CONF"
    "B16_DIT_DIR=$B16_DIT_DIR"
    "B16_AUX_DIR=$B16_AUX_DIR"
    "B16_IO=$B16_IO"
    "B16_CHUNKS=${B16_CHUNKS:-8}"
    "B16_PROFILE=$VALIDATION_PROFILE"
    # Functional smokes default to eager execution; compile is exercised by
    # the separate opt-in compile smoke below.
    "B16_COMPILE=${B16_COMPILE:-0}"
    "B16_COMPILE_AUX=${B16_COMPILE_AUX:-0}"
)

echo "== demo-shaped ring+preq smoke (default 8 chunks covers ring overwrite/preq) =="
env "${COMMON_ENV[@]}" B16_OUT="$OUT_DIR/gpu-validation-ring.mp4" \
    "$PYTHON" bench/render_mp4.py

if [[ ${B16_VALIDATE_LOSA:-1} != 0 ]]; then
    echo "== online LoSA smoke =="
    env "${COMMON_ENV[@]}" B16_LOSA="${B16_LOSA:-online}" \
        B16_OUT="$OUT_DIR/gpu-validation-losa.mp4" \
        "$PYTHON" bench/render_mp4.py
fi

if [[ ${B16_VALIDATE_COMPILE:-0} != 0 ]]; then
    echo "== CUDA-graph compile smoke =="
    env "${COMMON_ENV[@]}" B16_COMPILE=reduce-overhead B16_COMPILE_AUX=1 \
        B16_OUT="$OUT_DIR/gpu-validation-compile.mp4" \
        "$PYTHON" bench/render_mp4.py
fi

echo "GPU validation completed"
