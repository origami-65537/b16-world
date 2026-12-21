#!/usr/bin/env bash
# Reference launcher for the 17 fps-class interactive LoSA server.
# Override any B16_* / CUDA_HOME / checkpoint path before invoking as needed.
set -Eeuo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${B16_PYTHON:-$ROOT/.venv/bin/python}
CKPT=${B16_CHECKPOINT_ROOT:-$ROOT/checkpoints}
if [[ -z ${CUDA_HOME:-} ]]; then
    for cuda_candidate in "$HOME/cuda-env" /usr/local/cuda; do
        if [[ -x $cuda_candidate/bin/nvcc ]]; then
            CUDA_HOME=$cuda_candidate
            break
        fi
    done
    CUDA_HOME=${CUDA_HOME:-$HOME/cuda-env}
fi

export PATH="$ROOT/.venv/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$ROOT/engine:$ROOT/app${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME
if [[ -x $CUDA_HOME/bin/x86_64-conda-linux-gnu-g++ ]]; then
    export NVCC_PREPEND_FLAGS="-ccbin $CUDA_HOME/bin/x86_64-conda-linux-gnu-g++"
fi
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$HOME/.cache/b16-flashinfer-cu128}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_${USER:-$(id -un)}}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}

# Checkpoints. See docs/INSTALL.md for download commands.
export B16_DIT_DIR=${B16_DIT_DIR:-$CKPT/lingbot-world-v2-1.3b-causal-fast/transformers}
export B16_AUX_DIR=${B16_AUX_DIR:-$CKPT/lingbot-1.3b}
export B16_T5_ID=${B16_T5_ID:-$CKPT/umt5-xxl-bf16-hf}
export B16_VAE_ID=${B16_VAE_ID:-Wan-AI/Wan2.1-T2V-1.3B-Diffusers}

# Interactive server bind/device and validated demo runtime profile.
# Individual B16_* overrides still win over values supplied by the profile.
export B16_HOST=${B16_HOST:-127.0.0.1}
export B16_PORT=${B16_PORT:-8160}
export B16_DEVICE=${B16_DEVICE:-cuda}
export B16_PROFILE=${B16_PROFILE:-demo-losa}

if [[ ! -x $PYTHON ]]; then
    echo "python not executable: $PYTHON" >&2
    echo "Create .venv first; see docs/INSTALL.md." >&2
    exit 1
fi
for required in "$B16_DIT_DIR" "$B16_AUX_DIR"; do
    if [[ ! -e $required ]]; then
        echo "missing checkpoint path: $required" >&2
        echo "Download checkpoints first; see docs/INSTALL.md." >&2
        exit 1
    fi
done
effective_losa=$("$PYTHON" -c 'from b16 import flags; print(flags.enum("B16_LOSA"))')
if [[ $effective_losa != 0 && ! -x $CUDA_HOME/bin/nvcc ]]; then
    echo "LoSA/FlashInfer needs CUDA nvcc at $CUDA_HOME/bin/nvcc" >&2
    echo "Install a complete CUDA 12.8 toolkit first; see docs/INSTALL.md." >&2
    exit 1
fi

echo "serving http://$B16_HOST:$B16_PORT/"
exec "$PYTHON" -m b16_app.server "$@"
