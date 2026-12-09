#!/usr/bin/env bash
# Check that the scratch-only setup really keeps $HOME clean, and show what is using the space.
#
#   bash scripts/verify_isolation.sh          # expects a 4 GB home quota; warns above LIMIT_MB (default 500)
#
# Run it after setup, after a first cache, and after a training run. The checkout itself is expected in $HOME; the
# caches, datasets, checkpoints and __pycache__ are not.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

LIMIT_MB="${LIMIT_MB:-500}"

echo "== environment"
for name in GISTER_ROOT VENV UV_CACHE_DIR UV_PYTHON_INSTALL_DIR PIP_CACHE_DIR PYTHONPYCACHEPREFIX HF_HOME \
            TORCH_HOME TMPDIR SCRATCH; do
    printf '%-24s %s\n' "$name" "${!name:-<unset>}"
done

echo
echo "== home, top level (MB)"
du -sm "$HOME"/* "$HOME"/.[!.]* 2>/dev/null | sort -rn | head -15 || true

echo
echo "== the usual leaks, must not exist or be empty"
for path in "$HOME/.cache" "$HOME/.local/lib" "$HOME/.local/share/uv" "$HOME/.cache/huggingface" \
            "$HOME/.cache/torch" "$HOME/.nv"; do
    if [ -e "$path" ]; then
        printf '%-40s %s MB\n' "$path" "$(du -sm "$path" | cut -f1)"
    else
        printf '%-40s absent\n' "$path"
    fi
done

echo
total_mb=$(du -sm "$HOME" 2>/dev/null | cut -f1)
repo_mb=$(du -sm "$REPO" 2>/dev/null | cut -f1)
echo "home total ${total_mb} MB (repo ${repo_mb} MB), scratch ${SCRATCH} $(du -sm "$SCRATCH" 2>/dev/null | cut -f1) MB"

if [ "$((total_mb - repo_mb))" -gt "$LIMIT_MB" ]; then
    echo "FAIL: $((total_mb - repo_mb)) MB outside the checkout is more than ${LIMIT_MB} MB"
    exit 1
fi
echo "OK: nothing significant outside the checkout in $HOME"
