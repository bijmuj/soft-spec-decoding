# Gister: a latent drafter for lossless speculative decoding

A drafter for Qwen3-8B that never sees tokens. The target's hidden states over a chunk of 8 positions are
compressed by an autoencoder into a short latent; a small predictor regresses the *next* chunk's latent; the
autoencoder's decoder and the target's frozen LM head turn that latent into draft tokens, which the target verifies
as usual, so the output is exactly the target's.

This branch is the layer-selection experiment: the autoencoder's input is a grid of cached layers, and a small MLP
with an L1 penalty chooses which of those layers it actually reads (`gister/selection.py`). The idea is DFlare's
(arXiv 2606.02091), which gives a DFlash drafter a learned layer-wise mixture of target hidden states instead of
DFlash's fixed set.

## What is here

| Path | What it is |
|---|---|
| `gister/models/stage1.py` | `ChunkAutoencoder`: 8 positions x L layers -> a 2,048-number latent -> the same cells |
| `gister/selection.py` | `LayerSelector`: the small MLP that gates layers, plus its L1 penalty and reporting |
| `gister/models/stage2.py` | `NextChunkPredictor`: the current chunk (and its latent) -> the next chunk's latent |
| `gister/models/span.py` | the long-span variant: a gist over 32 chunks and a decoder that drafts a 256-token span |
| `gister/data/` | memory-mapped state caches, normalization statistics, chunk rounds, tokenized answers |
| `gister/target.py` | the target's constants: Qwen3-8B, cached layers, chunk length |
| `scripts/cache_states.py` | builds the state cache at every candidate layer (the expensive, one-time step) |
| `scripts/train_stage1.py` | trains the autoencoder, with `--layer-gate` for the selection experiment |
| `scripts/eval_stage1.py` | scores a trained (or the published) autoencoder on the dev splits |
| `scripts/download_pretrained.py` | fetches the published autoencoder from Hugging Face |
| `scripts/download_data.py` | fetches the tokenized answers |
| `scripts/train_stage2.py` | trains the chunk predictor against a frozen stage-1 autoencoder |
| `scripts/layer_sweep.py` | a cheap probe: how much of the next 8 tokens each target layer carries |
| `scripts/env.sh` | every cache redirected under `/scratch` (the server's home has a 4 GB quota) |

Set-up on a compute server, including the scratch-only `uv`/`pip`/venv layout and the exact commands:
[docs/server_setup.md](docs/server_setup.md). The experiment itself, its arms and its decision rule:
[docs/layer_selection.md](docs/layer_selection.md). Code rules: [docs/code_standards.md](docs/code_standards.md).

## Quick start (no GPU, code only)

```bash
python -m pytest
ruff check . && ruff format --check .
```

## On the server

```bash
git clone git@github.com:bijmuj/soft-spec-decoding.git ~/soft-spec-decoding && cd ~/soft-spec-decoding
git checkout layer-select
bash scripts/setup_server.sh          # venv + packages under /scratch/bnp253
source scripts/env.sh && activate

python scripts/download_data.py                                    # 11 MB of tokenized answers
python scripts/download_pretrained.py                              # the published 2,048-dim autoencoder (130 MB)
python scripts/cache_states.py --name cache --layers 18,24,30,36   # ~17 GB, needed to score the AE
python scripts/eval_stage1.py --name gist_hf_z2048                 # reproduces 99.4 / 99.0 / 97.3% agreement
```

Then the selection experiment:

```bash
python scripts/cache_states.py --name cache_all --layers 0:36:2     # ~80 GB, 19 candidate layers
python scripts/train_stage1.py --cache cache_all --layer-gate --gate-l1 1e-3 --name gate1e-3
```

Nothing but the checkout is allowed to touch `$HOME`; `bash scripts/verify_isolation.sh` proves it.

## Where the rest of the work is

Everything this branch drops (the legacy self-written Qwen2 forward pass, the earlier soft-token arms, the DFlash
comparisons, the research notes, the deck, every raw `results/*.json`) is on `main` and in the git history. Nothing
was rewritten. Large artifacts live outside git:

- states, latents and checkpoints under `$GISTER_ROOT` (`/scratch/bnp253/gister`) - never in the repo
- the published checkpoints: `ablastvacant/soft-spec-decoding-ae-gate` on Hugging Face
- the tokenized answers: `ablastvacant/soft-spec-decoding-qwen3-8b-answers`
