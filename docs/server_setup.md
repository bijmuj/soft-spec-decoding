# Setting up on the compute server (4 GB home, 8 TB scratch)

Goal: `/home/bnp253` holds the git checkout and nothing else; every package, model, dataset, checkpoint, cache and
temporary file lives under `/scratch/bnp253`. Everything below is a one-time setup followed by two commands per
shell (`source scripts/env.sh && activate`).

## 1. Directory layout

```
/home/bnp253/soft-spec-decoding        the checkout (git only, ~1 MB)
/scratch/bnp253/venv                   the Python environment (~8 GB with the CUDA build of torch)
/scratch/bnp253/uv/                    uv's wheel cache and its managed CPython
/scratch/bnp253/pip/cache              pip wheel cache (only if you fall back to pip)
/scratch/bnp253/hf/                    HF_HOME: hub (Qwen3-8B, ~16 GB), datasets, Xet chunks, assets
/scratch/bnp253/gister/                GISTER_ROOT: data/, ckpt/, results/, logs/, tokens/
/scratch/bnp253/gister/cache/          the state cache: 4.2 GB per cached layer
/scratch/bnp253/gister/ckpt/           autoencoder and predictor checkpoints
/scratch/bnp253/{torch,triton,cuda}/   JIT and compiled-kernel caches
/scratch/bnp253/{tmp,pycache,xdg}/     TMPDIR, PYTHONPYCACHEPREFIX, XDG_CACHE_HOME
```

`scripts/env.sh` creates all of these and exports the variables that point at them. Source it, do not execute it.

## 2. Why each variable

Defaults that would land in home, and what replaces them:

| Tool | Default location | Variable set by `scripts/env.sh` |
|---|---|---|
| uv | `~/.cache/uv` | `UV_CACHE_DIR` |
| uv-managed Python | `~/.local/share/uv/python` | `UV_PYTHON_INSTALL_DIR` |
| `uv tool`, `uvx` | `~/.local/share/uv/tools`, `~/.local/bin` | `UV_TOOL_DIR`, `UV_TOOL_BIN_DIR` |
| pip wheels | `~/.cache/pip` | `PIP_CACHE_DIR` |
| pip `--user` | `~/.local/lib` | `PYTHONUSERBASE` (+ `PYTHONNOUSERSITE=1`) |
| Python bytecode | `__pycache__/` next to the source, i.e. in the repo on home | `PYTHONPYCACHEPREFIX` |
| Hugging Face | `~/.cache/huggingface` | `HF_HOME` plus `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `HF_ASSETS_CACHE`, `HF_XET_CACHE` |
| `transformers` v4 fallback | `~/.cache/huggingface/transformers` | `TRANSFORMERS_CACHE` |
| torch hub | `~/.cache/torch` | `TORCH_HOME` |
| Triton kernels | `~/.triton` | `TRITON_CACHE_DIR` |
| torch.compile | `~/.cache/torchinductor` | `TORCHINDUCTOR_CACHE_DIR` |
| CUDA JIT | `~/.nv/ComputeCache` | `CUDA_CACHE_PATH`, `CUDA_CACHE_MAXSIZE=2 GB` |
| HF datasets / misc | `~/.cache/huggingface/datasets` | `HF_DATASETS_CACHE` |
| matplotlib, XDG tools | `~/.cache` | `XDG_CACHE_HOME`, `MPLCONFIGDIR` |
| temp files | `/tmp` (often small or tmpfs) | `TMPDIR=/scratch/bnp253/tmp` |

`GISTER_ROOT=/scratch/bnp253/gister` is what moves `data/`, `ckpt/`, `results/`, `logs/` and `tokens/` off the
checkout (see `gister/paths.py`). `PYTHONPATH` is set to the checkout so `python scripts/xxx.py` can import
`gister` without an editable install - an editable install writes `*.egg-info` into the repo, i.e. into home.

## 3. One-time setup

```bash
cd /home/bnp253
git clone git@github.com:bijmuj/soft-spec-decoding.git && cd soft-spec-decoding
git checkout layer-select

# 1. uv itself. The default installer writes to ~/.local/bin, so point it at scratch and skip the shell rc edits.
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/scratch/bnp253/uv/bin \
    UV_UNMANAGED_INSTALL=/scratch/bnp253/uv/bin sh

# 2. Everything else. setup_server.sh sources env.sh, which puts $SCRATCH/uv/bin on PATH.
bash scripts/setup_server.sh
bash scripts/verify_isolation.sh              # fails if anything significant ended up outside the checkout
```

`setup_server.sh` creates the venv with `uv venv --python 3.12` (uv downloads a CPython into
`UV_PYTHON_INSTALL_DIR`), installs torch from `TORCH_INDEX_URL` (default `cu128`), then everything else from
`requirements.txt`, then prints versions and GPU visibility. Pick the torch index that matches the driver
(`nvidia-smi`): `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash scripts/setup_server.sh`.

No `pip install -e .`, on purpose: `PYTHONPATH` from `env.sh` is enough, and it avoids build metadata in the repo.
If you want the console-visible install anyway, use `uv pip install --python "$VENV/bin/python" --no-deps -e .`
and accept the ~200 KB `gister.egg-info/` in the checkout.

### If `uv` is not available and cannot be installed

Everything except `uv venv` has a plain drop-in:

```bash
source scripts/env.sh
python3.12 -m venv "$VENV"                                   # venv itself goes to scratch, nothing in home
"$VENV/bin/python" -m pip install --upgrade pip              # PIP_CACHE_DIR is already scratch
"$VENV/bin/python" -m pip install torch --index-url "$TORCH_INDEX_URL"
"$VENV/bin/python" -m pip install -r requirements.txt
```

## 4. Per-shell use

```bash
cd /home/bnp253/soft-spec-decoding
source scripts/env.sh && activate      # activates $VENV and sets every path above
```

`env.sh` also prepends `/scratch/bnp253/uv/bin` to `PATH`, so `uv` works in every shell without a `~/.bashrc`
line. `activate` is a function defined by `env.sh`; it is the same as `source /scratch/bnp253/venv/bin/activate`. If you
prefer not to activate, call `/scratch/bnp253/venv/bin/python` directly - the environment variables come from
`env.sh` either way.

## 5. Populate the scratch tree

```bash
python scripts/download_data.py                       # 11 MB: 2,000 train answers + 120 dev answers
python scripts/download_pretrained.py                 # 130 MB: the published autoencoder, into $GISTER_ROOT/ckpt
python scripts/cache_states.py --name cache
```

The last step is the expensive one: it runs Qwen3-8B (4-bit NF4, ~6 GB VRAM) once over the 2,000 training answers
(512,380 positions) and the 120 dev answers, and writes ~4.2 GB per cached layer, so ~155 GB for all 37 layers.
Caching everything once is deliberate: the layer-selection experiment must not have its answer chosen by the cache,
and every arm (the fixed 18/24/30/36 baseline included) then reads from this one directory. It also writes the
normalization statistics and the LM head, which the autoencoder reads from disk. `--smoke` first if you want a
two-minute sanity check of the whole chain.

The cache step is batched and threaded, so the GPU is not left idle behind one core:

  --batch 8      answers per forward pass
  --tokens 4096  padded tokens per forward pass; the LM-head logits (tokens x 151,936) are what cap VRAM, not the
                 37 hidden states, so at the default the logits cost about 1.2 GB and the states about 1.2 GB
  --threads      workers doing the fp16 cast, D2H copy, memmap write and float64 statistics reduction (default
                 min(8, cores)); writes of one forward pass overlap the next forward pass

If the GPU still looks idle, raise `--batch` and `--tokens`; if it OOMs, lower `--tokens` first. It prints rows per
minute per split, so you can tell whether the new limits are disk-bound or GPU-bound.

Each layer is written as `data/<name>/<split>_L<layer>_c0000.npy`, `_c0001.npy`, ... and `layout.json` records
`rows_per_chunk` so the reader chunks the same way. Nothing is pre-allocated: a chunk file is created when a write
first reaches it, so a killed run leaves only the chunks it actually filled. Choose the chunk size for your
filesystem's file-size limits, not for memory - rows are streamed either way, and neither the writer nor the reader
ever holds a whole split in RAM. Indices are zero-padded, so `ls` and glob order match.

Interrupting is safe. The train split is checkpointed every 25 batches to `data/<name>/train_progress.json` plus
`train_checkpoint.npz` (the row count, the partial statistics and the metadata written so far), and re-running the
same command continues from the last checkpoint instead of rewriting the whole cache. A checkpoint is only resumed
into the same settings and corpus - change `--layers`, `--batch`, `--tokens` or the token files and it starts over,
with a printed note. `--no-resume` forces a fresh start. The two files are deleted once the split completes.

Then reproduce the published gate:

```bash
python scripts/eval_stage1.py --name gist_hf_z2048     # 99.4 / 99.0 / 97.3% top-1 agreement on math/code/chat
```

## 6. Disk and time budget

| Item | Size | Notes |
|---|---|---|
| checkout | ~1 MB | code only, no data or results |
| venv (torch cu128 + nvidia wheels) | 6-8 GB | `uv cache prune` reclaims the wheel cache separately |
| uv wheel cache | 3-6 GB | safe to delete between setups |
| Qwen3-8B in the HF hub | ~16 GB | one download per machine |
| state cache, per layer | 4.2 GB | 512,380 rows x 4,096 dims x fp16 |
| state cache file | 512 MB | 65,536 rows per chunk file (`--rows-per-chunk`), never one huge file |
| state cache, all 37 layers | ~155 GB | 8 chunks x 37 layers, the only cache the experiment needs |
| state cache, `18,24,30,36` | ~17 GB | only if you deliberately cache a subset |
| autoencoder checkpoint | 130 MB | ~20M parameters |
| encoded chunk latents (`zcache`) | ~8 GB per 2M rows | written by `train_stage2.py` on first use |

Caching is I/O bound once you cache many layers (random reads during training, sequential writes during caching).
Measure the first split before committing to all 37 layers.

## 7. Long runs

Training does not need a terminal: the project's `tools/run_queue.sh` runs `queue.txt` line by line, and plain
`nohup`/`tmux` works too. Example for the selection experiment:

```bash
cat > queue.txt <<'EOF'
python scripts/train_stage1.py --layer-gate --gate-l1 1e-3 --batch 32 --name gate1e-3
python scripts/train_stage1.py --layer-gate --gate-l1 1e-4 --batch 32 --name gate1e-4
python scripts/train_stage1.py --use-layers 18,24,30,36 --name base4
EOF
nohup bash tools/run_queue.sh > $GISTER_ROOT/logs/queue.log 2>&1 &
```

Watch VRAM: the autoencoder's encoder sees `layers x 8` cells, so 37 layers is 296 cells, roughly ten times the
activation memory of the four-layer configuration. Start the all-layer arm at `--batch 32` and raise it while
watching VRAM; the loss is averaged per batch, so a smaller batch does not change the recipe. Step time is also
I/O bound (296 fp16 rows per chunk are read from the memmap), so do not expect the four-layer throughput.

## 8. Keeping home clean

```bash
bash scripts/verify_isolation.sh
```

It prints the environment, the largest entries in `$HOME`, the usual leak paths (`.cache`, `.local/share/uv`,
`.cache/huggingface`, `.cache/torch`, `.nv`), and fails if more than 500 MB sits outside the checkout
(`LIMIT_MB=...` to change the threshold). Run it after setup and after the first long job. Things that are fine:

- `~/.bashrc` (+1 line, if you chose to source `env.sh` there)
- `~/.gitconfig`, `~/.ssh`, `~/.huggingface/token` - credentials and git config, a few KB
- `~/.config/uv` is only read, never written

If something did leak, `du -sh ~/.cache/*` finds it; move it to scratch or delete it. The usual culprits are a
`pip install` run before `env.sh` was sourced, and running Python from a directory without `PYTHONPYCACHEPREFIX`
(which is why the variable exists).
