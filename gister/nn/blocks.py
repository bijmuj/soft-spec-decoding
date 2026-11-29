"""Building blocks shared by the drafter models."""

import math

import torch
import torch.nn as nn
from jaxtyping import Bool, Float
from torch import Tensor
from torch.utils.checkpoint import checkpoint

POSITION_INIT_STD = 0.02


def transformer_stack(width: int, depth: int, heads: int = 8) -> nn.TransformerEncoder:
    """Pre-norm transformer encoder, GELU MLP of 4x width, no dropout."""
    layer = nn.TransformerEncoderLayer(
        width, heads, 4 * width, 0.0, batch_first=True, norm_first=True, activation="gelu"
    )
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


def run_layers(layers: nn.ModuleList, hidden: Tensor, *extra: Tensor, checkpointing: bool = False) -> Tensor:
    """Apply layers in order. With `checkpointing`, recompute each layer's activations in the backward pass."""
    for layer in layers:
        hidden = checkpoint(layer, hidden, *extra, use_reentrant=False) if checkpointing else layer(hidden, *extra)
    return hidden


class StateInput(nn.Module):
    """Projects target states (4096-dim) to the model width and adds a learned embedding per input row."""

    def __init__(self, state_dim: int, width: int, rows: int):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(state_dim), nn.Linear(state_dim, width))
        self.pos = nn.Parameter(torch.randn(rows, width) * POSITION_INIT_STD)

    def forward(self, states: Float[Tensor, "batch rows state_dim"]) -> Float[Tensor, "batch rows width"]:
        return self.proj(states) + self.pos


class ContextAttentionBlock(nn.Module):
    """Pre-norm transformer block whose attention also reads fixed context tokens as extra keys and values.
    This is how DFlash feeds target features to every drafter layer. Context tokens are not updated, so the
    cost grows linearly in their number."""

    def __init__(self, width: int, heads: int = 8):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.mlp_norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(
        self,
        hidden: Float[Tensor, "batch tokens width"],
        context: Float[Tensor, "batch ctx width"],
        context_padding: Bool[Tensor, "batch ctx"],
    ) -> Float[Tensor, "batch tokens width"]:
        normed = self.norm(hidden)
        keys = torch.cat([self.context_norm(context), normed], 1)
        own_padding = torch.zeros(normed.shape[:2], dtype=torch.bool, device=normed.device)
        padding = torch.cat([context_padding, own_padding], 1)
        hidden = hidden + self.attn(normed, keys, keys, key_padding_mask=padding, need_weights=False)[0]
        return hidden + self.mlp(self.mlp_norm(hidden))


def sinusoidal_embedding(t: Float[Tensor, " batch"], dim: int = 64) -> Float[Tensor, "batch dim"]:
    """Sine and cosine features of a flow time t in [0, 1], frequencies 1 .. 1000 on a log scale."""
    frequencies = torch.exp(torch.linspace(0, math.log(1000), dim // 2, device=t.device))
    angles = t[:, None] * frequencies
    return torch.cat([torch.sin(angles), torch.cos(angles)], -1)


def unit_power(x: Float[Tensor, "batch tokens channels"], eps: float = 1e-6) -> Float[Tensor, "batch tokens channels"]:
    """Scale each example so its mean square over all tokens and channels is 1 (a power constraint on a gist)."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean((1, 2), keepdim=True) + eps)
