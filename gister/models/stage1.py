"""Stage 1: an autoencoder that compresses one chunk of target states into a short latent.

Input grid: `layers` cached layers x `chunk_len` positions of z-scored states. The encoder reads the cells plus
`latent_tokens` query tokens and returns their mean and log-variance. The decoder reads the latent tokens plus one
cell query each and rebuilds the cells. With `head_feature`, the encoder also gets the LM-head row of each
final-layer state's own top-1 token (a deterministic function of the input). With `layer_gate`, a `LayerSelector`
MLP gates the cells of each layer (see gister.selection), so the model chooses which target layers to read.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from gister.checkpoints import load_checkpoint, load_weights
from gister.nn.blocks import POSITION_INIT_STD, transformer_stack
from gister.paths import DATA
from gister.selection import LayerSelector, gate_cells
from gister.target import CACHED_LAYERS, FINAL_LAYER


class ChunkAutoencoder(nn.Module):
    # Old attribute names (legacy ae_gate.AE) -> new names, used to load legacy checkpoints.
    LEGACY_RENAMES = (
        (r"^hf\.", "head_feature_in."),
        (r"^inp\.", "state_in."),
        (r"^cell_e$", "encoder_cell_pos"),
        (r"^q$", "latent_queries"),
        (r"^enc\.", "encoder."),
        (r"^mu\.", "to_mean."),
        (r"^lv\.", "to_log_var."),
        (r"^zin\.", "latent_in."),
        (r"^lat_e$", "latent_pos"),
        (r"^cell_d$", "decoder_cell_queries"),
        (r"^dec\.", "decoder."),
        (r"^nout\.", "out_norm."),
        (r"^out\.", "out."),
    )

    def __init__(
        self,
        state_dim: int,
        layers: int,
        chunk_len: int,
        latent_size: int,
        width: int = 512,
        latent_tokens: int = 4,
        depth: int = 4,
        head_feature: bool = False,
        layer_gate: bool = False,
        gate_width: int = 256,
    ):
        super().__init__()
        self.layers, self.chunk_len = layers, chunk_len
        self.latent_tokens, self.latent_dim = latent_tokens, latent_size // latent_tokens
        cells = layers * chunk_len
        # Construction order matches the legacy class so a seeded init draws the same values.
        self.head_feature_in = (
            nn.Sequential(nn.LayerNorm(state_dim), nn.Linear(state_dim, width)) if head_feature else None
        )
        self.state_in = nn.Linear(state_dim, width)
        self.encoder_cell_pos = nn.Parameter(torch.randn(cells, width) * POSITION_INIT_STD)
        self.latent_queries = nn.Parameter(torch.randn(latent_tokens, width) * POSITION_INIT_STD)
        self.encoder = transformer_stack(width, depth)
        self.to_mean = nn.Linear(width, self.latent_dim)
        self.to_log_var = nn.Linear(width, self.latent_dim)
        self.latent_in = nn.Linear(self.latent_dim, width)
        self.latent_pos = nn.Parameter(torch.randn(latent_tokens, width) * POSITION_INIT_STD)
        self.decoder_cell_queries = nn.Parameter(torch.randn(cells, width) * POSITION_INIT_STD)
        self.decoder = transformer_stack(width, depth)
        self.out_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, state_dim)
        # Appended last so checkpoints without a gate keep loading with strict=True.
        self.selector = LayerSelector(state_dim, layers, chunk_len, gate_width) if layer_gate else None

    def gates(self, cells: Float[Tensor, "batch cells state_dim"]) -> Float[Tensor, "batch layers"] | None:
        """Per-chunk layer gates, or None when every cached layer is read equally."""
        return None if self.selector is None else self.selector.gates(cells)

    def encode(
        self,
        cells: Float[Tensor, "batch cells state_dim"],
        head_rows: Float[Tensor, "batch chunk state_dim"] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Mean and log-variance of the latent, each (batch, latent_tokens, latent_dim)."""
        embedded = self.state_in(cells) + self.encoder_cell_pos
        if self.selector is not None:
            embedded = embedded * gate_cells(self.selector.gates(cells), self.chunk_len)
        if self.head_feature_in is not None:
            final_rows = embedded[:, -self.chunk_len :] + self.head_feature_in(head_rows)
            embedded = torch.cat([embedded[:, : -self.chunk_len], final_rows], 1)
        queries = self.latent_queries.expand(len(cells), -1, -1)
        hidden = self.encoder(torch.cat([queries, embedded], 1))[:, : self.latent_tokens]
        return self.to_mean(hidden), self.to_log_var(hidden).clamp(-10, 5)

    def decode(self, latent: Float[Tensor, "batch latent_tokens latent_dim"]) -> Float[Tensor, "batch cells state_dim"]:
        queries = self.decoder_cell_queries.expand(len(latent), -1, -1)
        hidden = self.decoder(torch.cat([self.latent_in(latent) + self.latent_pos, queries], 1))
        return self.out(self.out_norm(hidden[:, self.latent_tokens :]))


@dataclass
class FrozenStage1:
    """A trained stage-1 autoencoder with the facts needed to use it."""

    model: ChunkAutoencoder
    name: str
    train_args: dict[str, Any]  # the arguments it was trained with
    cache_dir: Path  # the cache it was trained on; its dev splits and statistics are the reference
    layers: tuple[int, ...]  # cached layers in its input grid, final layer last
    chunk_len: int

    @property
    def final_rows(self) -> slice:
        """Rows of the flattened (layer, position) grid that hold the final layer."""
        return slice((len(self.layers) - 1) * self.chunk_len, len(self.layers) * self.chunk_len)


def load_stage1(name: str, device: str) -> FrozenStage1:
    """Load ckpt/ae_<name>.pt, frozen and in eval mode.

    Written by either the legacy `ae_gate.py` or `scripts/train_stage1.py`; both save `{"model", "args"}`.
    """
    checkpoint = load_checkpoint(f"ae_{name}")
    args = checkpoint["args"]
    assert not args.get("ctx") or args.get("nocond"), "context-conditioned stage-1 models are not supported"
    cache_dir = DATA / args.get("cache", "cache")
    if args.get("use_layers"):
        layers = tuple(int(layer) for layer in args["use_layers"])
    else:
        layers = CACHED_LAYERS if args["rows"] == "full" else (FINAL_LAYER,)
    state_dim = torch.load(cache_dir / "lm_head.pt", map_location="cpu", mmap=True).shape[1]
    model = ChunkAutoencoder(
        state_dim=state_dim,
        layers=len(layers),
        chunk_len=args["k"],
        latent_size=args["zdim"],
        width=args.get("d", 512),
        depth=args.get("depth", 4),
        head_feature=args.get("headfeat", False),
        layer_gate=args.get("layer_gate", False),
        gate_width=args.get("gate_width", 256),
    )
    load_weights(model, checkpoint["model"], legacy=True)
    model.to(device).eval().requires_grad_(False)
    return FrozenStage1(
        model=model,
        name=name,
        train_args=args,
        cache_dir=cache_dir,
        layers=layers,
        chunk_len=args["k"],
    )
