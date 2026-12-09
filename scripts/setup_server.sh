#!/usr/bin/env bash
# One-time server setup: a venv and every package under $SCRATCH, nothing in the 4 GB home.
#
#   bash scripts/setup_server.sh
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash scripts/setup_server.sh
#   SCRATCH=/scratch/bnp253 bash scripts/setup_server.sh
#
# No `pip install -e .`: an editable install writes build metadata into the repo, and PYTHONPATH (set by
# scripts/env.sh) already puts the checkout on the import path. Nothing here writes to $HOME.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

echo "scratch   $SCRATCH"
echo "repo      $REPO"
echo "venv      $VENV"
echo "torch from $TORCH_INDEX_URL"

# 1. Interpreter + venv, both under $SCRATCH (uv would otherwise use ~/.local/share/uv and ~/.cache/uv).
uv venv --python "$PYTHON_VERSION" "$VENV"

# 2. torch first, from the index that matches the server's CUDA driver.
uv pip install --python "$VENV/bin/python" torch --index-url "$TORCH_INDEX_URL"

# 3. Everything else from PyPI.
uv pip install --python "$VENV/bin/python" -r "$REPO/requirements.txt"

# 4. Check that the stack imports and sees the GPU.
"$VENV/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
import gister, gister.models.stage1, gister.selection  # noqa: F401
print("gister imports ok from", gister.__file__)
PY

echo
echo "setup done. In every new shell:"
echo "  source $REPO/scripts/env.sh && activate"
echo "then:"
echo "  python scripts/download_data.py"
echo "  python scripts/download_pretrained.py"
echo "  python scripts/cache_states.py --name cache --layers 18,24,30,36"
echo "  python scripts/eval_stage1.py --name gist_hf_z2048"
