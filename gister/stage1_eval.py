"""Offline gate for a stage-1 autoencoder, shared by training and evaluation.

For every dev chunk the frozen autoencoder encodes the target's own states and the decoder rebuilds them; the
rebuilt final-layer rows go through the frozen LM head and are compared with what the original states give. Three
numbers decide whether a latent is usable by a lossless drafter:

    agree    top-1 agreement with the target, per position
    tv       mean total variation between the target's and the decoded distribution
    noise    the drop in agreement when the latent is perturbed by 0.1x its per-dimension spread

The published gate (fixed before the first run) is agreement >= 0.995 on math and code and >= 0.99 on chat, mean TV
<= 0.005 and 0.01, and at most a 1 point agreement drop under that noise.
"""

import torch
from einops import rearrange
from torch import Tensor

from gister.data import StateCache, nonoverlapping
from gister.data.cache import discover_layers
from gister.head import LMHead

GATE = {"dev_math": (0.995, 0.005), "dev_code": (0.995, 0.005), "dev_chat": (0.99, 0.01)}
NOISE = {"0.05": 0.05, "0.1": 0.1, "0.3": 0.3}
EVAL_BATCH = 64


@torch.no_grad()
def encode_chunks(model, cache: StateCache, head: LMHead, starts, chunk_len: int) -> tuple[Tensor, Tensor]:
    """(mean, log-variance) of the latents of the chunks starting at `starts`."""
    means, log_vars = [], []
    for i in range(0, len(starts), EVAL_BATCH):
        cells = cache.chunk(starts[i : i + EVAL_BATCH], chunk_len).cuda()
        head_rows = None
        if model.head_feature_in is not None:
            final = rearrange(cells[:, (len(cache.layers) - 1) * chunk_len :], "batch pos dim -> (batch pos) dim")
            tokens = head.log_probs_of_input(head.to_input(final)).argmax(-1)
            head_rows = head.token_rows(tokens).view(len(cells), chunk_len, -1).float()
        with torch.autocast("cuda", torch.bfloat16):
            mean, log_var = model.encode(cells, head_rows)
        means.append(mean.float().cpu())
        log_vars.append(log_var.float().cpu())
    return torch.cat(means), torch.cat(log_vars)


@torch.no_grad()
def evaluate_stage1(
    model,
    cache_dir,
    cache_name: str,
    head: LMHead,
    chunk_len: int,
    splits: tuple[str, ...] = ("dev_math", "dev_code", "dev_chat"),
    seed: int = 0,
) -> dict:
    """Gate numbers for every dev split. `model` must be in eval mode and on cuda."""
    cache = StateCache(cache_dir, "train", discover_layers(cache_dir))
    final_rows = (len(cache.layers) - 1) * chunk_len
    generator = torch.Generator(device="cuda").manual_seed(seed)
    results: dict = {"layers": list(cache.layers), "cache": cache_name, "sets": {}}
    for split in splits:
        dev = StateCache(cache_dir, split, discover_layers(cache_dir))
        starts = nonoverlapping(dev.chunk_starts(chunk_len), chunk_len)
        mean, log_var = encode_chunks(model, dev, head, starts, chunk_len)
        spread = mean.std(0, keepdim=True)

        agree, tv, kl = [], [], []
        under_noise = {key: [] for key in NOISE}
        gates = []
        for i in range(0, len(starts), EVAL_BATCH):
            chunk = starts[i : i + EVAL_BATCH]
            cells = dev.chunk(chunk, chunk_len).cuda()
            final = rearrange(cells[:, final_rows:], "batch pos dim -> (batch pos) dim")
            target_log_probs = head.log_probs_of_input(head.to_input(final))
            latent = mean[i : i + EVAL_BATCH].cuda()
            with torch.autocast("cuda", torch.bfloat16):
                if model.selector is not None:
                    gates.append(model.gates(cells).float().cpu())
                decoded = {"mean": model.decode(latent)}
                for name, sigma in NOISE.items():
                    noise = torch.randn(latent.shape, device="cuda", generator=generator)
                    decoded[name] = model.decode(latent + sigma * spread.cuda() * noise)
            for name, out in decoded.items():
                log_probs = head.log_probs_of_input(head.to_input(out.float()[:, final_rows:].flatten(0, 1)))
                matches = log_probs.argmax(-1) == target_log_probs.argmax(-1)
                if name == "mean":
                    p, q = target_log_probs.exp(), log_probs.exp()
                    agree.append(matches.float().cpu())
                    tv.append((0.5 * (p - q).abs().sum(-1)).cpu())
                    kl.append((p * (target_log_probs - log_probs)).sum(-1).cpu())
                else:
                    under_noise[name].append(matches.float().cpu())
        agreement = torch.cat(agree).mean().item()
        entry = {
            "positions": int(sum(len(a) for a in agree)),
            "agree": agreement,
            "tv": torch.cat(tv).mean().item(),
            "kl": torch.cat(kl).mean().item(),
            "agree_noise": {key: torch.cat(value).mean().item() for key, value in under_noise.items()},
        }
        min_agree, max_tv = GATE[split]
        entry["gate"] = {
            "agree_ok": agreement >= min_agree,
            "tv_ok": entry["tv"] <= max_tv,
            "noise_ok": agreement - entry["agree_noise"]["0.1"] <= 0.01,
        }
        entry["gate"]["pass"] = all(entry["gate"].values())
        if gates:
            entry["mean_gate"] = {
                str(layer): float(value) for layer, value in zip(cache.layers, torch.cat(gates).mean(0), strict=True)
            }
        results["sets"][split] = entry
    results["pass"] = all(entry["gate"]["pass"] for entry in results["sets"].values())
    return results
