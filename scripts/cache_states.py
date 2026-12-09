"""Cache Qwen3-8B (4-bit NF4) hidden states at every layer, so layer selection is a free choice later.

For each answer position p whose state predicts token p+1 (from the last prompt position to the second-last response
token) this stores the hidden state after each layer in `--layers` as an fp16 row:

    data/<name>/<split>_L<layer>.npy   (rows, 4096)
    data/<name>/<split>_meta.npz       seq, next, top1, margin per row
    data/<name>/stats_L<layer>.pt      mean, std, max |x| over the train split
    data/<name>/lm_head.pt             the target's LM-head weight, bf16

The default is every layer (0 .. 36). Caching a hand-picked subset would decide the layer-selection experiment
before it runs: the point is for the autoencoder's gate to choose, and `--use-layers` on the same cache is how a
fixed-subset arm (the 18/24/30/36 baseline, or whatever the gate keeps) is trained afterwards. One all-layer cache
therefore serves every arm, including the published autoencoder, which reads 18/24/30/36 from it.

Index 36 is the final norm output, the state the LM head reads. It is always cached: the autoencoder's decoder
target and everything scored against the target's own top-1 go through that row.

Cost: about 4.2 GB per layer for the 512k train positions, so all 37 layers is about 155 GB and a stride-2 subset
(19 layers) is about 80 GB. Keep caches on the scratch filesystem (GISTER_ROOT), never in the repo. `--smoke` runs
two answers per split into <name>_smoke.

Run:    python scripts/cache_states.py --name cache                 # every layer, ~155 GB
        python scripts/cache_states.py --name cache --layers 0:36:2 # half the layers, ~80 GB, for a quick pass
Output: data/<name>/..., results/<name>_cache.json
"""

import dataclasses
import json
import time
from dataclasses import dataclass

import numpy as np
import torch

from gister.config import git_state, option, parse_config
from gister.data.cache import parse_layer_spec
from gister.data.tokens import load_token_items
from gister.paths import DATA, RESULTS, ensure_output_dirs
from gister.target import FINAL_LAYER
from gister.target_model import load_target

DEV_SPLITS = ("dev_math", "dev_code", "dev_chat")
TRAIN_ITEMS = ("q3_train", "q3_train_more")
LOG_EVERY = 200


@dataclass(frozen=True)
class CacheConfig:
    """Cache the target's hidden states at every candidate layer."""

    name: str = option("cache", "cache directory under data/ (never in the repo)")
    layers: str = option(
        "all",
        "layers to cache: 'all' (default, 0..36), an 'a:b:s' range, or a comma list; 36 is always included",
    )
    long: bool = option(False, "use the answers continued to 1,024 tokens (*_long)")
    smoke: bool = option(False, "two answers per split, into <name>_smoke, for a first end-to-end check")


def parse_layers(spec: str) -> tuple[int, ...]:
    """'all', '0:36:2' or '18,24,30,36'; the final normed state is always included."""
    return parse_layer_spec(spec)


def splits(config: CacheConfig) -> dict[str, list[dict]]:
    suffix = "_long" if config.long else ""
    items: dict[str, list[dict]] = {}
    for split in DEV_SPLITS:
        loaded = load_token_items(f"q3_{split}_40{suffix}")
        if loaded:
            items[split] = loaded
    items["train"] = (load_token_items(f"q3_train{suffix}") or []) + (load_token_items(f"q3_train_more{suffix}") or [])
    missing = [name for name, value in items.items() if not value]
    if missing:
        raise SystemExit(f"no tokenized answers for {missing}; run scripts/download_data.py first")
    if config.smoke:
        items = {split: value[:2] for split, value in items.items()}
    return items


@torch.no_grad()
def cache_split(target, name: str, items: list[dict], layers: tuple[int, ...], out, state_dim: int) -> dict:
    """Write one split's rows and metadata; return per-dimension statistics when this is the train split."""
    total = sum(len(item["resp"]) for item in items)
    states = {
        layer: np.lib.format.open_memmap(out / f"{name}_L{layer}.npy", "w+", np.float16, (total, state_dim))
        for layer in layers
    }
    meta = {
        key: np.zeros(total, dtype)
        for key, dtype in (("seq", np.int32), ("next", np.int32), ("top1", np.int32), ("margin", np.float32))
    }
    weight = target.lm_head.weight.detach()
    total_sum = {layer: np.zeros(state_dim, np.float64) for layer in layers}
    total_sq = {layer: np.zeros(state_dim, np.float64) for layer in layers}
    max_abs = {layer: np.zeros(state_dim, np.float32) for layer in layers}
    checked, row, started = False, 0, time.time()
    for answer_id, item in enumerate(items):
        ids = torch.tensor([item["prompt"] + item["resp"]], device="cuda")
        prompt_len, length = len(item["prompt"]), len(item["prompt"]) + len(item["resp"])
        hidden = target(ids, output_hidden_states=True)
        positions = slice(prompt_len - 1, length - 1)
        final = hidden.hidden_states[FINAL_LAYER][0]
        if not checked:  # the final row must be exactly what the LM head reads
            error = ((final[positions] @ weight.T).float() - hidden.logits[0, positions].float()).abs().max()
            if error > 1e-2:
                raise SystemExit(f"hidden_states[{FINAL_LAYER}] is not the head input (max error {error:.3f})")
            checked = True
        count = length - prompt_len
        for layer in layers:
            values = (final if layer == FINAL_LAYER else hidden.hidden_states[layer][0])[positions]
            states[layer][row : row + count] = values.float().cpu().numpy().astype(np.float16)
            if name == "train":
                values = values.double()
                total_sum[layer] += values.sum(0).cpu().numpy()
                total_sq[layer] += (values * values).sum(0).cpu().numpy()
                max_abs[layer] = np.maximum(max_abs[layer], values.abs().amax(0).float().cpu().numpy())
        logits = hidden.logits[0, positions].float()
        top = logits.topk(2, -1)
        meta["seq"][row : row + count] = answer_id
        meta["next"][row : row + count] = ids[0, prompt_len:].cpu().numpy()
        meta["top1"][row : row + count] = top.indices[:, 0].cpu().numpy()
        meta["margin"][row : row + count] = (top.values[:, 0] - top.values[:, 1]).cpu().numpy()
        row += count
        del hidden
        if answer_id % LOG_EVERY == 0:
            print(f"  {name} {answer_id}/{len(items)} {row} rows {(time.time() - started) / 60:.1f} min", flush=True)
    for layer in layers:
        states[layer].flush()
    np.savez(out / f"{name}_meta.npz", **meta)
    if name != "train":
        return {}
    return {
        layer: {
            "mean": total_sum[layer] / total,
            "std": np.sqrt(np.maximum(total_sq[layer] / total - (total_sum[layer] / total) ** 2, 0.0)),
            "maxabs": max_abs[layer],
        }
        for layer in layers
    }


def main(config: CacheConfig) -> None:
    layers = parse_layers(config.layers)
    out = DATA / (config.name + ("_smoke" if config.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    target = load_target()
    state_dim = target.lm_head.weight.shape[1]
    torch.save(target.lm_head.weight.detach().to(torch.bfloat16).cpu(), out / "lm_head.pt")
    print(f"layers {layers}  state_dim {state_dim}  output {out}", flush=True)
    stats, size = {}, 0
    for name, items in splits(config).items():
        statistics = cache_split(target, name, items, layers, out, state_dim)
        if name == "train":
            stats = statistics
            size = sum(len(item["resp"]) for item in items)
    for layer, values in stats.items():
        torch.save({key: torch.from_numpy(value) for key, value in values.items()}, out / f"stats_L{layer}.pt")
    report = {
        "config": dataclasses.asdict(config),
        "git": git_state(),
        "layers": list(layers),
        "train_rows": size,
        "bytes": size * state_dim * 2 * len(layers),
        "output": str(out),
    }
    ensure_output_dirs()
    with open(RESULTS / f"{config.name}{'_smoke' if config.smoke else ''}_cache.json", "w") as f:
        json.dump(report, f, indent=1)
    print(f"=== cached {size} train rows x {len(layers)} layers ({report['bytes'] / 1e9:.0f} GB) in {out}", flush=True)


if __name__ == "__main__":
    main(parse_config(CacheConfig))
