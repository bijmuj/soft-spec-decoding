"""The target's frozen LM head, applied to drafter outputs.

Drafters predict final-layer states in normalized units (z-scored with the final layer's statistics). The head
undoes that normalization and multiplies by the LM-head weight in bf16, as the target does. Vocabulary-sized
logits are built in row chunks, so (batch x span x 151,936) never sits in memory at once.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float, Int
from torch import Tensor

from gister.data.stats import LayerStats, load_layer_stats
from gister.target import FINAL_LAYER


class LMHead:
    def __init__(self, weight: Float[Tensor, "vocab dim"], final_stats: LayerStats):
        self.weight = weight
        self.final_stats = final_stats

    @classmethod
    def load(cls, cache_dir: Path, device: str) -> "LMHead":
        weight = torch.load(Path(cache_dir) / "lm_head.pt").to(device)
        return cls(weight, load_layer_stats(cache_dir, FINAL_LAYER).to(device))

    @property
    def dim(self) -> int:
        return self.weight.shape[1]

    def token_rows(self, tokens: Int[Tensor, "..."]) -> Float[Tensor, "... dim"]:
        """Each token's LM-head row, the drafters' token embedding."""
        return self.weight[tokens]

    def to_input(self, normalized: Tensor) -> Float[Tensor, "... dim"]:
        """Normalized final-layer state -> the state the LM head reads."""
        return self.final_stats.denormalize(normalized.float())

    def logits_of_input(self, head_input: Tensor) -> Float[Tensor, "rows vocab"]:
        return (head_input.to(torch.bfloat16) @ self.weight.T).float()

    def log_probs_of_input(self, head_input: Tensor) -> Float[Tensor, "rows vocab"]:
        return self.logits_of_input(head_input).log_softmax(-1)

    def nll_sum(self, normalized: Float[Tensor, "rows dim"], labels: Int[Tensor, " rows"]) -> Tensor:
        """Summed cross-entropy of `labels` under the head applied to normalized states."""
        return F.cross_entropy(self.logits_of_input(self.to_input(normalized)), labels, reduction="sum")

    @torch.no_grad()
    def argmax(
        self, normalized: Float[Tensor, "batch span dim"], rows_per_chunk: int = 4096
    ) -> Int[Tensor, "batch span"]:
        flat = rearrange(normalized, "batch span dim -> (batch span) dim")
        tokens = [
            self.logits_of_input(self.to_input(flat[i : i + rows_per_chunk])).argmax(-1)
            for i in range(0, len(flat), rows_per_chunk)
        ]
        return rearrange(torch.cat(tokens), "(batch span) -> batch span", batch=normalized.shape[0])

    @torch.no_grad()
    def argmax_with_log_prob(
        self, normalized: Float[Tensor, "batch span dim"], rows_per_chunk: int = 2048
    ) -> tuple[Int[Tensor, "batch span"], Float[Tensor, "batch span"]]:
        """Argmax token and its log-probability at every position (the confidence the masked decoder ranks by)."""
        flat = rearrange(normalized, "batch span dim -> (batch span) dim")
        tokens, log_probs = [], []
        for i in range(0, len(flat), rows_per_chunk):
            logits = self.logits_of_input(self.to_input(flat[i : i + rows_per_chunk]))
            best, token = logits.max(-1)
            tokens.append(token)
            log_probs.append(best - torch.logsumexp(logits, -1))
        batch = normalized.shape[0]
        return (
            rearrange(torch.cat(tokens), "(batch span) -> batch span", batch=batch),
            rearrange(torch.cat(log_probs), "(batch span) -> batch span", batch=batch),
        )
