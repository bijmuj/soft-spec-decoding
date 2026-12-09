"""Train the stage-1 gist autoencoder, with or without a learned layer gate.

The encoder reads `k` consecutive positions of the target's hidden states at every layer in the cache, returns
`zdim` numbers (4 latent tokens), and the decoder rebuilds the cells. Training pushes the rebuilt final-layer row
through the frozen LM head, so the loss is on the quantity a lossless drafter is scored on:

    KL(target || decoded) on the final row
  + cos_w * (1 - cos) on the final row                       the state itself
  + ce * NLL of the target's top-1 token                      the quantity the gate scores
  + mid_w * MSE on the middle rows                            keep the other layers reconstructible
  + beta * KL to the prior (with a floor, CALM-style)         keep the latent usable by a predictor
  + gate_l1 * mean(gates)                                     layer selection pressure (only with --layer-gate)

`--layer-gate` adds the small MLP from `gister.selection`: it reads the states of *all* cached layers for the
chunk and multiplies each layer's cells by a sigmoid gate, so the L1 term turns most gates off and the run reports
which layers the autoencoder actually chose (the DFlare layer-wise selection idea, applied to this drafter).

Defaults reproduce the published best run, `gist_hf_z2048` (z2048, head feature on, a token loss of 1.0), which
reached 99.4 / 99.0 / 97.3% top-1 agreement on math / code / chat.

Without `--use-layers` the autoencoder reads every layer the cache holds, which is what the selection arm wants:
the gate, not the cache, decides what is read. `--use-layers` is for the fixed-subset arms on the same cache (the
published 18/24/30/36 recipe, or the set the gate ended up keeping). `--train-caches` mixes more caches into
training while dev stays on `--cache`.

A 37-layer cache means 37 x 8 = 296 input cells instead of 32, so the encoder and decoder activations grow by
roughly 10x. Start at `--batch 32` for the all-layer arm and raise it while watching VRAM.

Run:    python scripts/train_stage1.py --layer-gate --gate-l1 1e-3 --name gate1e-3   # selection, every layer
        python scripts/train_stage1.py --use-layers 18,24,30,36 --name base4         # the fixed baseline
        python scripts/train_stage1.py --name gist_hf_z2048 --use-layers 18,24,30,36 --steps 8000
Output: ckpt/ae_<name>.pt, results/ae_gate_<name>.json
"""

import dataclasses
import json
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from gister.checkpoints import save_checkpoint
from gister.config import changed_fields, git_state, option, parse_config, run_name
from gister.data import MultiStateCache, StateCache
from gister.data.cache import discover_layers
from gister.head import LMHead
from gister.models.stage1 import ChunkAutoencoder
from gister.paths import DATA, RESULTS, ensure_output_dirs
from gister.selection import selected_layers
from gister.stage1_eval import evaluate_stage1
from gister.target import FINAL_LAYER

LOG_EVERY = 250


@dataclass(frozen=True)
class Stage1Config:
    """Stage-1 gist autoencoder over k target positions, optionally selecting layers with an L1-gated MLP."""

    name: str = option("", "run name (default: the prefix plus the flags that differ from the defaults)")
    cache: str = option("cache", "cache under data/ holding the train split, the dev splits and the statistics")
    train_caches: str = option("", "comma list of extra caches to train on (dev and stats stay on --cache)")
    use_layers: str = option("", "cached layers to read, e.g. 18,24,30,36 (default: every layer in the cache)")
    k: int = option(8, "positions per chunk")
    zdim: int = option(2048, "latent size")
    d: int = option(512, "model width")
    depth: int = option(4, "transformer layers in the encoder and decoder")
    steps: int = option(8000, "optimizer steps")
    batch: int = option(96, "chunks per step")
    lr: float = option(3e-4, "peak learning rate")
    beta: float = option(1e-3, "weight of the VAE KL to the prior")
    floor: float = option(0.5, "per-dimension floor on the VAE KL (CALM)")
    zdrop: float = option(0.15, "latent dropout")
    cos_w: float = option(0.1, "weight of (1 - cosine) on the final row")
    mid_w: float = option(0.1, "weight of the MSE on the middle rows")
    ce: float = option(1.0, "weight of the cross-entropy on the target's top-1 token")
    headfeat: bool = option(True, "also feed the encoder the LM-head row of each final state's top-1")
    det: bool = option(False, "plain autoencoder: decode the mean, no sampling noise")
    layer_gate: bool = option(False, "select layers with the L1-gated MLP (gister.selection.LayerSelector)")
    gate_width: int = option(256, "width of the layer selector MLP")
    gate_l1: float = option(1e-3, "weight of the L1 penalty on the layer gates")
    seed: int = option(0, "seeds initialization and the batch order")
    smoke: bool = option(False, "20 steps, batch 8, then the gate on a few chunks")


def batch_source(config: Stage1Config, layers: tuple[int, ...]):
    """The train-side cache object (one cache or several read as one); dev always stays on `--cache`."""
    stats_dir = DATA / config.cache
    names = [config.cache, *[name for name in config.train_caches.split(",") if name]]
    caches = [StateCache(DATA / name, "train", layers, stats_dir=stats_dir) for name in names]
    return caches[0] if len(caches) == 1 else MultiStateCache(caches)


def middle_row_error(
    decoded: Tensor, cells: Tensor, final_rows: int, model: ChunkAutoencoder, gates: Tensor | None
) -> Tensor:
    """Mean squared error on the non-final rows, weighted by the layer gate when there is one.

    With a gate, a pruned layer's rows are not a reconstruction target: the decoder was never shown that layer, so
    scoring it would push the gate back open. Each layer's error is weighted by its own gate (detached, so the
    penalty cannot be dodged by differentiating the weight) and normalised by the kept weight.
    """
    error = (decoded[:, :final_rows] - cells[:, :final_rows]).pow(2)
    if gates is None:
        return error.mean()
    per_layer = error.view(len(cells), model.layers - 1, model.chunk_len, -1)
    weights = gates[:, : model.layers - 1].detach()[:, :, None, None]
    return (per_layer * weights).sum() / (weights.sum().clamp_min(1e-6) * per_layer.shape[2] * per_layer.shape[3])


def stage1_loss(model: ChunkAutoencoder, cells: Tensor, head: LMHead, config: Stage1Config) -> tuple[Tensor, dict]:
    """The stage-1 objective for one batch of normalized cells, plus the numbers worth logging."""
    final_rows = model.layers * model.chunk_len - model.chunk_len
    with torch.no_grad():
        final = rearrange(cells[:, final_rows:], "batch pos dim -> (batch pos) dim")
        target_input = head.to_input(final)
        target_log_probs = head.log_probs_of_input(target_input)
        top1 = target_log_probs.argmax(-1)
    head_rows = None
    if config.headfeat:
        head_rows = rearrange(head.token_rows(top1), "(batch pos) dim -> batch pos dim", batch=len(cells)).float()
    with torch.autocast("cuda", torch.bfloat16, enabled=cells.is_cuda):
        mean, log_var = model.encode(cells, head_rows)
        latent = mean if config.det else mean + torch.randn_like(mean) * (0.5 * log_var).exp()
        decoded = model.decode(F.dropout(latent, config.zdrop)).float()
    decoded_final = rearrange(decoded[:, final_rows:], "batch pos dim -> (batch pos) dim")
    target_log_probs = target_log_probs.float()
    decoded_log_probs = head.log_probs_of_input(head.to_input(decoded_final))
    kl = (target_log_probs.exp() * (target_log_probs - decoded_log_probs)).sum(-1).mean()
    loss = kl + config.cos_w * (1 - F.cosine_similarity(decoded_final, target_input, dim=-1)).mean()
    if config.ce:
        loss = loss + config.ce * F.nll_loss(decoded_log_probs, top1)
    gates = None if model.selector is None else model.gates(cells).float()
    if model.layers > 1 and config.mid_w:
        loss = loss + config.mid_w * middle_row_error(decoded, cells, final_rows, model, gates)
    mean32, var32 = mean.float(), log_var.float()
    prior_kl = (0.5 * (mean32**2 + var32.exp() - 1 - var32)).mean((0, 1)).clamp_min(config.floor).sum()
    loss = loss + config.beta * prior_kl
    stats = {
        "kl": kl.item(),
        "prior_kl": prior_kl.item(),
        "agree_train": (decoded_log_probs.argmax(-1) == top1).float().mean().item(),
    }
    if gates is not None:
        penalty = model.selector.l1(gates)
        loss = loss + config.gate_l1 * penalty
        stats["gate_l1"] = penalty.item()
        stats["gates"] = [round(float(gate), 3) for gate in gates.mean(0).detach()]
    return loss, stats


def train(config: Stage1Config, layers: tuple[int, ...], head: LMHead, cache) -> tuple[ChunkAutoencoder, list[dict]]:
    state_dim = head.dim
    model = ChunkAutoencoder(
        state_dim=state_dim,
        layers=len(layers),
        chunk_len=config.k,
        latent_size=config.zdim,
        width=config.d,
        depth=config.depth,
        head_feature=config.headfeat,
        layer_gate=config.layer_gate,
        gate_width=config.gate_width,
    ).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.01)

    def schedule_fn(step: int) -> float:
        warmup = min(1, (step + 1) / 500)
        cosine = 0.5 * (1 + np.cos(np.pi * min(1, step / config.steps)))
        return warmup * max(0.1, cosine)

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule_fn)
    starts = cache.chunk_starts(config.k)
    rng = np.random.default_rng(config.seed)
    print(
        f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M  layers {len(layers)}  "
        f"train chunks {len(starts)}  gate {config.layer_gate}",
        flush=True,
    )
    log, started = [], time.time()
    model.train()
    for step in range(config.steps):
        chunk = starts[rng.choice(len(starts), config.batch)]
        cells = cache.chunk(chunk, config.k).cuda(non_blocking=True)
        loss, stats = stage1_loss(model, cells, head, config)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % LOG_EVERY == 0 or step == config.steps - 1:
            log.append({"step": step, **stats, "minutes": (time.time() - started) / 60})
            print(json.dumps(log[-1]), flush=True)
            if not np.isfinite(loss.item()):
                raise SystemExit("non-finite loss")
    del cache
    return model, log


def main(config: Stage1Config) -> None:
    if config.smoke:
        config = dataclasses.replace(config, steps=20, batch=8, d=128, depth=1)
    ensure_output_dirs()
    name = run_name("stage1", config, skip=("k",))
    cache_dir = DATA / config.cache
    layers = tuple(int(layer) for layer in config.use_layers.split(",") if layer) or discover_layers(cache_dir)
    if FINAL_LAYER not in layers:
        raise SystemExit(f"{FINAL_LAYER} (the final normed state) must be in the layers read, got {layers}")
    head = LMHead.load(cache_dir, "cuda")
    cache = batch_source(config, layers)
    model, log = train(config, layers, head, cache)

    model.eval()
    results = {
        "name": name,
        "config": dataclasses.asdict(config),
        "changed": changed_fields(config),
        "git": git_state(),
        "layers": list(layers),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_log": log,
    }
    print("evaluating the gate", flush=True)
    results["sets"] = evaluate_stage1(model, cache_dir, config.cache, head, config.k)["sets"]
    results["pass"] = all(entry["gate"]["pass"] for entry in results["sets"].values())
    if model.selector is not None:
        mean_gate = torch.stack(
            [torch.tensor(list(entry["mean_gate"].values())) for entry in results["sets"].values()]
        ).mean(0)
        results["selection"] = selected_layers(mean_gate[None], layers)
    for split, entry in results["sets"].items():
        print(
            f"{split} agree {entry['agree']:.4f} tv {entry['tv']:.4f} "
            f"noise {entry['agree_noise']['0.1']:.4f} pass {entry['gate']['pass']}",
            flush=True,
        )
    if config.smoke:
        print("=== smoke run, nothing written", flush=True)
        return
    save_checkpoint(f"ae_{name}", config=dataclasses.asdict(config), git=git_state(), model=model)
    with open(RESULTS / f"ae_gate_{name}.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"=== ae {name} done, gate {'PASS' if results['pass'] else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main(parse_config(Stage1Config))
