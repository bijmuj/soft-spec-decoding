"""Per-dimension normalization of cached target states.

Each cached layer is z-scored with train-split statistics. Qwen3-8B has a few massive-activation dimensions
(dims 676 and 2276 at layers 18, 24 and 30, up to about 12,000 in magnitude; Sun et al. 2024, arXiv 2402.17762).
They behave like fixed biases, so they are set to zero after normalizing. A dimension counts as massive when its
max |x| exceeds MASSIVE_FACTOR times the median dimension's. The final layer (after the model's last norm) has
none, and its statistics are also what turns a drafter's normalized output back into an LM-head input.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from jaxtyping import Bool, Float
from torch import Tensor

from gister.target import FINAL_LAYER

MASSIVE_FACTOR = 20.0
STD_FLOOR = 1e-3  # std is clamped at this fraction of the median dimension's std


@dataclass(frozen=True)
class LayerStats:
    mean: Float[Tensor, " dim"]
    std: Float[Tensor, " dim"]
    massive: Bool[Tensor, " dim"]

    def normalize(self, states: Tensor) -> Float[Tensor, "... dim"]:
        normalized = (states.float() - self.mean) / self.std
        normalized[..., self.massive] = 0
        return normalized

    def denormalize(self, normalized: Tensor) -> Float[Tensor, "... dim"]:
        return normalized * self.std + self.mean

    def to(self, device: torch.device | str) -> "LayerStats":
        return LayerStats(self.mean.to(device), self.std.to(device), self.massive.to(device))


def load_layer_stats(cache_dir: Path, layer: int) -> LayerStats:
    raw = torch.load(Path(cache_dir) / f"stats_L{layer}.pt")
    max_abs = raw["maxabs"]
    if layer == FINAL_LAYER:
        massive = torch.zeros_like(max_abs, dtype=torch.bool)
    else:
        massive = max_abs > MASSIVE_FACTOR * max_abs.median()
    std = raw["std"].clamp_min(STD_FLOOR * raw["std"].median().item())
    return LayerStats(mean=raw["mean"], std=std, massive=massive)
