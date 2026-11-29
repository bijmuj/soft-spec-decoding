"""Which target layers hold the next 8 tokens? A probe on every second layer of Qwen3-8B (0 .. 36).

For each layer, the target's state at one position p feeds a small nonlinear probe (MLP trunk, one output per
offset, frozen LM head on top) that predicts the target's own top-1 tokens at p+1 .. p+8, teacher forced. Probes
train on --train_answers training answers and are scored on the 120 dev answers (40 math, 40 code, 40 chat).

Reported per layer: top-1 accuracy per offset, and "run" = mean leading run of correct offsets + 1 (what a drafter
reading only that state would accept per round, at most 9). Also reported at boundary positions (the token at p
contains a newline), where the planning literature finds more future information. Baseline: the same probe on the
input token embedding at p ("emb"), which involves no target computation.

Run:    python scripts/layer_sweep.py [--smoke]
Output: results/<name>.json
"""

import dataclasses
import json
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum, rearrange
from torch import Tensor

from gister.config import git_state, option, parse_config, run_name
from gister.data.tokens import load_token_items
from gister.nn import warmup_cosine
from gister.paths import RESULTS, ensure_output_dirs
from gister.target import CHUNK_LEN
from gister.target_model import load_target, load_tokenizer

DEV_SETS = ("math", "code", "chat")
PROBE_BATCH_EVAL = 512


@dataclass(frozen=True)
class SweepConfig:
    """Nonlinear next-8 probes on every second target layer."""

    name: str = option("", "run name (default: the prefix plus the flags that differ from the defaults)")
    train_answers: int = option(400, "training answers sampled from q3_train")
    stride: int = option(4, "use every stride-th answer position")
    steps: int = option(1500, "probe training steps per layer")
    batch: int = option(256, "positions per probe step")
    hidden: int = option(1024, "probe trunk width")
    smoke: bool = option(False, "4 answers, 20 steps, layers 18 and 36 only")


class NextTokensProbe(nn.Module):
    """One state -> CHUNK_LEN head inputs, one per future offset."""

    def __init__(self, state_dim: int, hidden: int = 1024):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.LayerNorm(state_dim), nn.Linear(state_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU()
        )
        self.offsets = nn.Parameter(torch.randn(CHUNK_LEN, hidden, state_dim) * hidden**-0.5)
        self.norm = nn.LayerNorm(state_dim)

    def forward(self, state: Tensor) -> Tensor:
        return self.norm(einsum(self.trunk(state), self.offsets, "batch hidden, offset hidden dim -> batch offset dim"))


@torch.no_grad()
def extract(
    target, answers: list[dict], layers: list[int], stride: int, is_newline: Tensor
) -> tuple[dict, Tensor, Tensor]:
    """States at every stride-th answer position for each layer and the embedding, the target's next 8 top-1
    tokens, and whether the token at each position contains a newline."""
    features: dict = {layer: [] for layer in layers}
    features["emb"] = []
    labels, boundary = [], []
    embedding = target.get_input_embeddings().weight
    for answer in answers:
        ids = torch.tensor(answer["prompt"] + answer["resp"], device="cuda")
        prompt_len = len(answer["prompt"])
        if len(ids) < prompt_len + CHUNK_LEN + 2:
            continue
        out = target(ids[None], output_hidden_states=True)
        top1 = out.logits[0].argmax(-1)
        positions = torch.arange(prompt_len - 1, len(ids) - CHUNK_LEN, stride, device="cuda")
        for layer in layers:
            features[layer].append(out.hidden_states[layer][0, positions].half().cpu())
        features["emb"].append(embedding[ids[positions]].half().cpu())
        labels.append(top1[positions[:, None] + torch.arange(CHUNK_LEN, device="cuda")[None]].cpu())
        boundary.append(is_newline[ids[positions]].cpu())
        del out
    return {key: torch.cat(value) for key, value in features.items()}, torch.cat(labels), torch.cat(boundary)


def train_probe(config: SweepConfig, train_x: Tensor, train_y: Tensor, head_weight: Tensor) -> tuple[nn.Module, float]:
    torch.manual_seed(0)
    probe = NextTokensProbe(head_weight.shape[1], config.hidden).cuda()
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_cosine(step, config.steps, warmup_steps=100, floor=0.0)
    )
    generator = torch.Generator().manual_seed(0)
    loss = torch.zeros(())
    for _ in range(config.steps):
        rows = torch.randint(0, len(train_x), (config.batch,), generator=generator)
        with torch.autocast("cuda", torch.bfloat16):
            logits = probe(train_x[rows].cuda()) @ head_weight.T
        loss = F.cross_entropy(
            rearrange(logits.float(), "batch offset vocab -> (batch offset) vocab"),
            rearrange(train_y[rows].cuda(), "batch offset -> (batch offset)"),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    return probe, loss.item()


def summarize(correct: Tensor, run: Tensor, rows: Tensor) -> dict:
    """Accuracy per offset and mean accepted run over the selected dev rows."""
    return {
        "rows": int(rows.sum()),
        "acc_by_offset": correct[rows].float().mean(0).tolist(),
        "run": run[rows].mean().item(),
    }


def main(config: SweepConfig) -> None:
    layers = list(range(0, 37, 2))
    if config.smoke:
        config = dataclasses.replace(config, train_answers=4, steps=20)
        layers = [18, 36]
    ensure_output_dirs()
    name = run_name("layer-sweep", config)
    tokenizer = load_tokenizer()
    target = load_target()
    vocab = target.lm_head.weight.shape[0]
    is_newline = torch.zeros(vocab, dtype=torch.bool)
    for token in range(len(tokenizer)):
        is_newline[token] = "\n" in tokenizer.decode([token])
    is_newline = is_newline.cuda()

    train_items = load_token_items("q3_train")
    order = np.random.default_rng(0).permutation(len(train_items))[: config.train_answers]
    train_items = [train_items[i] for i in order]
    dev_items = {name_: load_token_items(f"q3_dev_{name_}_40") for name_ in DEV_SETS}
    if config.smoke:
        dev_items = {name_: items[:2] for name_, items in dev_items.items()}
    started = time.time()
    train_x, train_y, _ = extract(target, train_items, layers, config.stride, is_newline)
    dev_parts = [extract(target, items, layers, config.stride, is_newline) for items in dev_items.values()]
    dev_x = {key: torch.cat([part[0][key] for part in dev_parts]) for key in train_x}
    dev_y = torch.cat([part[1] for part in dev_parts])
    dev_boundary = torch.cat([part[2] for part in dev_parts])
    dev_set = torch.cat([torch.full((len(part[1]),), i) for i, part in enumerate(dev_parts)])
    print(
        f"train rows {len(train_y)}  dev rows {len(dev_y)}  boundary dev rows {int(dev_boundary.sum())}  "
        f"extract {(time.time() - started) / 60:.1f} min",
        flush=True,
    )
    head_weight = target.lm_head.weight.detach()
    del target
    torch.cuda.empty_cache()

    results = {"name": name, "config": dataclasses.asdict(config), "git": git_state(), "layers": {}}
    for key in ["emb", *layers]:
        features = train_x[key].float()
        mean, std = features.mean(0), features.std(0).clamp_min(1e-3)
        normalized_train = ((features - mean) / std).clamp(-20, 20)
        normalized_dev = ((dev_x[key].float() - mean) / std).clamp(-20, 20)
        probe, final_loss = train_probe(config, normalized_train, train_y, head_weight)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            batches = [
                normalized_dev[i : i + PROBE_BATCH_EVAL].cuda() for i in range(0, len(normalized_dev), PROBE_BATCH_EVAL)
            ]
            predicted = torch.cat([(probe(batch) @ head_weight.T).argmax(-1).cpu() for batch in batches])
        correct = predicted == dev_y
        run = correct.int().cumprod(1).sum(1).float() + 1

        everything = torch.ones(len(correct), dtype=torch.bool)
        entry = {
            "all": summarize(correct, run, everything),
            "boundary": summarize(correct, run, dev_boundary),
            "by_set": {set_name: summarize(correct, run, dev_set == i) for i, set_name in enumerate(DEV_SETS)},
            "train_loss": final_loss,
        }
        results["layers"][str(key)] = entry
        print(
            key,
            "run",
            round(entry["all"]["run"], 3),
            "acc",
            [round(accuracy, 3) for accuracy in entry["all"]["acc_by_offset"]],
            "| boundary run",
            round(entry["boundary"]["run"], 3),
            f"{(time.time() - started) / 60:.1f} min",
            flush=True,
        )
    with open(RESULTS / f"{name}.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"=== {name} done", flush=True)


if __name__ == "__main__":
    main(parse_config(SweepConfig))
