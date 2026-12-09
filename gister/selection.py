"""Learned selection of which target layers feed the gist autoencoder (a DFlare-style layer gate).

DFlash (arXiv 2602.06036) fuses a *fixed* set of shallow-to-deep target layers through one projection and injects
the result into the drafter. DFlare (arXiv 2606.02091) replaces that with a layer-wise learned mixture: every
draft layer gets its own weighted combination of the target's hidden states, and the weights are learned rather
than chosen by hand.

This module is the minimal form of that idea for a drafter with one fused feature. A small MLP reads the cached
states of every candidate layer for one chunk, summarises each layer over the chunk's positions, and returns one
gate per layer. The gates multiply that layer's cell embeddings inside the autoencoder, so a layer whose gate is
driven to zero is not read at all. An L1 penalty on the gates is the sparsity pressure that makes the result a
*selection* rather than a soft reweighting (weights that sum to one cannot be made sparse by an L1 term, which is
why the gates are independent sigmoids and not a softmax).

The final layer is never gated: it is the drafter's target, not one of its inputs. Everything else is a candidate,
so the learned answer to "which layers should this drafter read" is the set of gates the run ends with.

Gates are per chunk and content dependent, so the same layer can be on for code and off for chat. They cost
nothing extra at drafting time: they are a function of the states the drafter already reads.
"""

import torch
import torch.nn as nn
from einops import einsum, rearrange
from jaxtyping import Float
from torch import Tensor

from gister.nn.blocks import POSITION_INIT_STD


class LayerSelector(nn.Module):
    """(batch, layers * chunk_len, state_dim) normalized states -> (batch, layers) gates in [0, 1]."""

    def __init__(self, state_dim: int, layers: int, chunk_len: int, hidden: int = 256, always_on: int = 1):
        super().__init__()
        assert 0 <= always_on < layers, "at least one layer must stay selectable"
        self.layers, self.chunk_len, self.always_on = layers, chunk_len, always_on
        self.norm = nn.LayerNorm(state_dim)
        self.trunk = nn.Sequential(nn.Linear(state_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        # One key per candidate layer: the same summary vector scores differently depending on which layer it
        # came from, which is what lets the gate learn a layer preference instead of only a content preference.
        self.keys = nn.Parameter(torch.randn(layers, hidden) * POSITION_INIT_STD)
        self.bias = nn.Parameter(torch.zeros(layers))
        self.key_scale = hidden**-0.5

    def forward(self, cells: Float[Tensor, "batch cells state_dim"]) -> Float[Tensor, "batch layers"]:
        per_layer = rearrange(cells, "batch (layer pos) dim -> batch layer pos dim", layer=self.layers)
        summary = self.trunk(self.norm(per_layer)).mean(2)
        logits = einsum(summary, self.keys, "batch layer hidden, layer hidden -> batch layer") * self.key_scale
        return logits + self.bias

    def gates(self, cells: Float[Tensor, "batch cells state_dim"]) -> Float[Tensor, "batch layers"]:
        """Sigmoid gates, with the `always_on` last layers (the final normed state) held at exactly 1."""
        gates = self.forward(cells).sigmoid()
        if self.always_on:
            gates = torch.cat([gates[:, : -self.always_on], gates.new_ones(len(gates), self.always_on)], 1)
        return gates

    def l1(self, gates: Float[Tensor, "batch layers"]) -> Tensor:
        """Mean gate over the layers that are actually selectable."""
        return gates[:, : self.layers - self.always_on].mean()


def gate_cells(gates: Float[Tensor, "batch layers"], chunk_len: int) -> Float[Tensor, "batch cells 1"]:
    """One gate per (layer, position) cell, shaped to broadcast over the state dimension."""
    return gates.repeat_interleave(chunk_len, dim=1).unsqueeze(-1)


def selected_layers(gates: Float[Tensor, "batch layers"], layers: tuple[int, ...], threshold: float = 0.5) -> dict:
    """Which cached layers the gate keeps, aggregated over a batch, for the results file."""
    mean_gate = gates.mean(0)
    keep = mean_gate >= threshold
    return {
        "mean_gate": {str(layer): float(value) for layer, value in zip(layers, mean_gate, strict=True)},
        "keep": [layer for layer, kept in zip(layers, keep.tolist(), strict=True) if kept],
        "active_fraction": float(keep.float().mean()),
    }
