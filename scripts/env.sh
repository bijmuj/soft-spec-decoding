# Scratch-only environment for the compute server. Source this, do not execute it:
#
#     source scripts/env.sh
#
# The server's home quota is 4 GB, so nothing but the git checkout is allowed to live there. Every cache that
# would normally land in $HOME is redirected under $SCRATCH. Override SCRATCH for a different account:
#
#     SCRATCH=/scratch/bnp253 source scripts/env.sh
#
# What each variable redirects:
#   uv        UV_CACHE_DIR, UV_PYTHON_INSTALL_DIR, UV_TOOL_DIR, UV_TOOL_BIN_DIR   (~/.cache/uv, ~/.local/share/uv)
#   pip       PIP_CACHE_DIR, PYTHONUSERBASE                                        (~/.cache/pip, ~/.local)
#   Python    PYTHONPYCACHEPREFIX  keeps __pycache__ out of the repo (also on home)
#   HuggingFace HF_HOME + explicit subdirs   (~/.cache/huggingface: models, datasets, Xet chunks)
#   torch     TORCH_HOME, TRITON_CACHE_DIR, TORCHINDUCTOR_CACHE_DIR, CUDA_CACHE_PATH
#   misc      XDG_CACHE_HOME, MPLCONFIGDIR, TMPDIR   (/tmp is often small and sometimes in RAM)

: "${SCRATCH:=/scratch/bnp253}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SCRATCH REPO

# Checkouts and environments
export GISTER_ROOT="${GISTER_ROOT:-$SCRATCH/gister}"   # data/, ckpt/, results/, logs/, tokens/
export VENV="${VENV:-$SCRATCH/venv}"
mkdir -p "$GISTER_ROOT" "$SCRATCH/tmp" "$SCRATCH/pip/cache" "$SCRATCH/uv/cache" "$SCRATCH/uv/python" \
         "$SCRATCH/uv/tools" "$SCRATCH/uv/bin" "$SCRATCH/pycache" "$SCRATCH/hf" "$SCRATCH/torch" \
         "$SCRATCH/xdg"

# uv: package cache, managed CPython builds, `uv tool` installs
export UV_CACHE_DIR="$SCRATCH/uv/cache"
export UV_PYTHON_INSTALL_DIR="$SCRATCH/uv/python"
export UV_PYTHON_BIN_DIR="$SCRATCH/uv/bin"
export UV_TOOL_DIR="$SCRATCH/uv/tools"
export UV_TOOL_BIN_DIR="$SCRATCH/uv/bin"
# The uv binary itself is installed here too (scripts/server_setup.md step 2), so put it on PATH.
case ":$PATH:" in
    *":$SCRATCH/uv/bin:"*) ;;
    *) export PATH="$SCRATCH/uv/bin:$PATH" ;;
esac

# pip: wheel cache and any accidental `--user` install
export PIP_CACHE_DIR="$SCRATCH/pip/cache"
export PYTHONUSERBASE="$SCRATCH/pyuser"
export PIP_DISABLE_PIP_VERSION_CHECK=1

# Python bytecode and imports (PYTHONPATH lets scripts/ see the gister package without installing it)
export PYTHONPYCACHEPREFIX="$SCRATCH/pycache"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

# Hugging Face: one root, plus the subdirectories older tools still read
export HF_HOME="$SCRATCH/hf"
export HF_HUB_CACHE="$SCRATCH/hf/hub"
export HF_DATASETS_CACHE="$SCRATCH/hf/datasets"
export HF_ASSETS_CACHE="$SCRATCH/hf/assets"
export HF_XET_CACHE="$SCRATCH/hf/xet"
export TRANSFORMERS_CACHE="$SCRATCH/hf/hub"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

# torch / triton / CUDA JIT caches
export TORCH_HOME="$SCRATCH/torch"
export TRITON_CACHE_DIR="$SCRATCH/triton"
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/inductor"
export CUDA_CACHE_PATH="$SCRATCH/cuda"
export CUDA_CACHE_MAXSIZE=2147483648

# Everything else
export XDG_CACHE_HOME="$SCRATCH/xdg"
export MPLCONFIGDIR="$SCRATCH/xdg/matplotlib"
export TMPDIR="$SCRATCH/tmp"

activate() {  # source this instead of `$VENV/bin/activate` when you want the venv on PATH
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
}
