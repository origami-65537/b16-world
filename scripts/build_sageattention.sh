#!/usr/bin/env bash
# Build and install the pinned upstream SageAttention revision whose CUDA
# kernels launch on the current stream, as required by torch.compile
# reduce-overhead/CUDA graphs. Usage:
#   ./scripts/build_sageattention.sh /path/to/venv/bin/python
set -Eeuo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${1:-${PYTHON:-python}}
SAGE_COMMIT=cd00653e84f8ad2e456c71d8ce1a915b13a960f3  # upstream main with PR380 stream fix
WORKDIR=${SAGE_BUILD_DIR:-$HOME/.cache/b16-sageattention-build}
SRC="$WORKDIR/sageattention-$SAGE_COMMIT"
if [[ -z ${CUDA_HOME:-} ]]; then
    for cuda_candidate in "$HOME/cuda-env" /usr/local/cuda; do
        if [[ -x $cuda_candidate/bin/nvcc ]]; then
            CUDA_HOME=$cuda_candidate
            break
        fi
    done
    # Keep a deterministic path for the error message when neither exists.
    CUDA_HOME=${CUDA_HOME:-$HOME/cuda-env}
fi

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "python not executable: $PYTHON" >&2
    exit 1
fi
PYTHON=$(command -v "$PYTHON")
if [[ $PYTHON != /* ]]; then
    # Keep venv symlinks intact: resolving them would lose the venv's
    # site-packages. Only make a caller-relative path absolute before cd.
    PYTHON="$PWD/$PYTHON"
fi
if [[ ! -x $CUDA_HOME/bin/nvcc ]]; then
    echo "CUDA nvcc not found at $CUDA_HOME/bin/nvcc" >&2
    echo "Install the CUDA 12.8 toolkit first; see docs/INSTALL.md." >&2
    exit 1
fi

mkdir -p "$WORKDIR" "$SRC"
if [[ ! -f $SRC/setup.py ]]; then
    echo "downloading SageAttention upstream ($SAGE_COMMIT)"
    curl -L --fail --retry 3 \
        "https://github.com/thu-ml/SageAttention/archive/$SAGE_COMMIT.tar.gz" \
        | tar -xz --strip-components=1 -C "$SRC"
fi

cd "$SRC"

# conda cuda-env has lib/ but not lib64/; torch cpp_extension and FlashInfer
# both probe lib64 on Linux.
if [[ -d $CUDA_HOME/lib && ! -e $CUDA_HOME/lib64 ]]; then
    ln -s lib "$CUDA_HOME/lib64"
fi

export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
if [[ -x $CUDA_HOME/bin/x86_64-conda-linux-gnu-g++ ]]; then
    export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:+$NVCC_APPEND_FLAGS }-ccbin $CUDA_HOME/bin/x86_64-conda-linux-gnu-g++"
fi
# conda CUDA packages keep runtime headers under targets/x86_64-linux/include;
# torch cpp_extension host compilation does not add that directory itself.
if [[ -d $CUDA_HOME/targets/x86_64-linux/include ]]; then
    export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
fi
NVIDIA_INCLUDE_DIRS=$("$PYTHON" - <<'PY'
import pathlib
import sysconfig
root = pathlib.Path(sysconfig.get_paths()["purelib"]) / "nvidia"
print(":".join(str(p) for p in sorted(root.glob("*/include")) if p.is_dir()))
PY
)
if [[ -n $NVIDIA_INCLUDE_DIRS ]]; then
    export CPATH="$NVIDIA_INCLUDE_DIRS${CPATH:+:$CPATH}"
fi
# sm120 compilation units are memory-hungry; keep parallelism bounded.
export EXT_PARALLEL=${EXT_PARALLEL:-1}
export MAX_JOBS=${MAX_JOBS:-3}
# Build for the local Blackwell GPU even when shell CUDA visibility is odd.
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-12.0}

"$PYTHON" - <<'PY'
import torch
print(f"building with torch {torch.__version__}")
PY

# These are build-time tools only. Keep them version-flexible: upgrading the
# build frontend is safer than downgrading packages shared by the runtime.
BUILD_REQUIREMENTS=(setuptools wheel packaging ninja)
if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PYTHON" "${BUILD_REQUIREMENTS[@]}"
    uv pip install --python "$PYTHON" --no-build-isolation .
else
    "$PYTHON" -m pip install "${BUILD_REQUIREMENTS[@]}"
    "$PYTHON" -m pip install --no-build-isolation .
fi
echo "installed upstream SageAttention $SAGE_COMMIT for $PYTHON"
echo "validate with: PYTHONPATH=$ROOT/engine CUDA_VISIBLE_DEVICES=0 $PYTHON $ROOT/bench/sage_graph_test.py"
