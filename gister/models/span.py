"""Long-span gist drafter: a gist of the next G x 8 tokens and a decoder that drafts the whole span.

GistEncoder   the target's own top-1 tokens over the span (as LM-head rows) -> G x c numbers at unit power.
              Training adds Gaussian channel noise, so a gist carries at most G*c*0.5*log2(1 + 1/sigma^2) bits.
SpanDecoder   [context tokens | G gist tokens | 32 chunk states | span queries] -> normalized final-layer states
              for every span position. With `masked=True` it is a masked-diffusion decoder: span queries of
              known tokens carry those tokens' LM-head rows, the rest carry a learned mask token.
GistDenoiser  [context tokens | 32 chunk states | noisy gist] -> flow velocity (or, called at t = 0 on zeros,
              a deterministic prediction of the gist).
"""

import math

import numpy as np
import torch
import torch.nn as nn
from jaxtyping import Bool, Float
from torch import Tensor

from gister.nn.blocks import (
    POSITION_INIT_STD,
    StateInput,
    run_layers,
    sinusoidal_embedding,
    transformer_stack,
    unit_power,
)
from gister.nn.schedules import flow_time_shift
from gister.target import CACHED_LAYERS, CHUNK_LEN

CHUNK_ROWS = len(CACHED_LAYERS) * CHUNK_LEN
CONTEXT_LAYERS = (30, 36)  # layers read at the positions before the chunk


def gist_bits(blocks: int, channels: int, sigma: float) -> float:
    """Capacity of a unit-power Gaussian channel with noise std sigma, over all gist numbers."""
    return blocks * channels * 0.5 * math.log2(1 + 1 / sigma**2) if channels else 0.0


class GistEncoder(nn.Module):
    LEGACY_RENAMES = (
        (r"^inp\.", "token_in."),
        (r"^pos$", "token_pos"),
        (r"^pad$", "outside_answer"),
        (r"^q$", "gist_queries"),
        (r"^body\.", "body."),
        (r"^down\.", "down."),
    )

    def __init__(self, blocks: int, state_dim: int, channels: int, width: int = 512, depth: int = 4):
        super().__init__()
        self.blocks = blocks
        self.token_in = nn.Sequential(nn.LayerNorm(state_dim), nn.Linear(state_dim, width))
        self.token_pos = nn.Parameter(torch.randn(blocks * CHUNK_LEN, width) * POSITION_INIT_STD)
        self.outside_answer = nn.Parameter(torch.zeros(width))
        self.gist_queries = nn.Parameter(torch.randn(blocks, width) * POSITION_INIT_STD)
        self.body = transformer_stack(width, depth)
        self.down = nn.Linear(width, channels)

    def forward(
        self, token_rows: Float[Tensor, "batch span state_dim"], inside: Bool[Tensor, "batch span"]
    ) -> Float[Tensor, "batch blocks channels"]:
        tokens = torch.where(inside[:, :, None], self.token_in(token_rows), self.outside_answer) + self.token_pos
        queries = self.gist_queries.expand(len(token_rows), -1, -1)
        hidden = self.body(torch.cat([tokens, queries], 1))[:, -self.blocks :]
        return unit_power(self.down(hidden))


class SpanDecoder(nn.Module):
    LEGACY_RENAMES = (
        (r"^tin\.", "known_token_in."),
        (r"^mtok$", "mask_token"),
        (r"^cin\.", "context_in.proj."),
        (r"^cpos$", "context_in.pos"),
        (r"^up\.", "gist_in."),
        (r"^gpos$", "gist_pos"),
        (r"^raw\.rin\.", "chunk_in.proj."),
        (r"^raw\.rpos$", "chunk_in.pos"),
        (r"^q$", "span_queries"),
        (r"^body\.", "body."),
        (r"^out\.", "out."),
    )

    def __init__(
        self,
        blocks: int,
        channels: int,
        state_dim: int,
        width: int = 768,
        depth: int = 8,
        context_positions: int = 0,
        masked: bool = False,
    ):
        super().__init__()
        self.blocks, self.span = blocks, blocks * CHUNK_LEN
        self.masked = masked
        self.checkpointing = False
        if masked:
            self.known_token_in = nn.Sequential(nn.LayerNorm(state_dim), nn.Linear(state_dim, width))
            self.mask_token = nn.Parameter(torch.zeros(width))
        self.context_in = (
            StateInput(state_dim, width, len(CONTEXT_LAYERS) * context_positions) if context_positions else None
        )
        self.gist_in = nn.Linear(max(channels, 1), width)
        self.gist_pos = nn.Parameter(torch.randn(blocks, width) * POSITION_INIT_STD)
        self.chunk_in = StateInput(state_dim, width, CHUNK_ROWS)
        self.span_queries = nn.Parameter(torch.randn(self.span, width) * POSITION_INIT_STD)
        self.body = transformer_stack(width, depth)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, state_dim))

    def forward(
        self,
        gist: Float[Tensor, "batch blocks channels"],
        chunk_states: Float[Tensor, "batch 32 state_dim"],
        context: Float[Tensor, "batch ctx state_dim"] | None = None,
        known_rows: Float[Tensor, "batch span state_dim"] | None = None,
        known: Bool[Tensor, "batch span"] | None = None,
    ) -> Float[Tensor, "batch span state_dim"]:
        queries = self.span_queries.expand(len(chunk_states), -1, -1)
        if self.masked:
            if known is None:
                queries = queries + self.mask_token
            else:
                queries = queries + torch.where(known[:, :, None], self.known_token_in(known_rows), self.mask_token)
        parts = [self.gist_in(gist) + self.gist_pos, self.chunk_in(chunk_states), queries]
        if self.context_in is not None:
            parts.insert(0, self.context_in(context))
        hidden = torch.cat(parts, 1)
        if self.checkpointing and self.training:
            hidden = run_layers(self.body.layers, hidden, checkpointing=True)
        else:
            hidden = self.body(hidden)
        return self.out(hidden[:, -self.span :])


class GistDenoiser(nn.Module):
    LEGACY_RENAMES = (
        (r"^raw\.rin\.", "chunk_in.proj."),
        (r"^raw\.rpos$", "chunk_in.pos"),
        (r"^cin\.", "context_in.proj."),
        (r"^cpos$", "context_in.pos"),
        (r"^xin\.", "gist_in."),
        (r"^gpos$", "gist_pos"),
        (r"^te\.", "time_mlp."),
        (r"^body\.", "body."),
        (r"^out\.", "out."),
    )

    def __init__(
        self, blocks: int, channels: int, state_dim: int, context_positions: int, width: int = 1024, depth: int = 12
    ):
        super().__init__()
        self.blocks, self.channels = blocks, channels
        self.chunk_in = StateInput(state_dim, width, CHUNK_ROWS)
        self.context_in = (
            StateInput(state_dim, width, len(CONTEXT_LAYERS) * context_positions) if context_positions else None
        )
        self.gist_in = nn.Linear(channels, width)
        self.gist_pos = nn.Parameter(torch.randn(blocks, width) * POSITION_INIT_STD)
        self.time_mlp = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.body = transformer_stack(width, depth)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels))

    def forward(
        self,
        chunk_states: Tensor,
        context: Tensor | None,
        x_t: Float[Tensor, "batch blocks channels"],
        t: Float[Tensor, " batch"],
    ) -> Float[Tensor, "batch blocks channels"]:
        time = self.time_mlp(sinusoidal_embedding(t))[:, None]
        parts = [self.chunk_in(chunk_states), self.gist_in(x_t) + self.gist_pos + time]
        if self.context_in is not None:
            parts.insert(0, self.context_in(context))
        return self.out(self.body(torch.cat(parts, 1))[:, -self.blocks :])

    def predict(self, chunk_states: Tensor, context: Tensor | None) -> Float[Tensor, "batch blocks channels"]:
        """Deterministic mode: the network called once at t = 0 on a zero gist, scaled to unit power."""
        zeros = torch.zeros(len(chunk_states), self.blocks, self.channels, device=chunk_states.device)
        t = torch.zeros(len(chunk_states), device=chunk_states.device)
        return unit_power(self.forward(chunk_states, context, zeros, t))

    @torch.no_grad()
    def sample(
        self, chunk_states: Tensor, context: Tensor | None, steps: int, generator: torch.Generator, time_shift: float
    ) -> Float[Tensor, "batch blocks channels"]:
        """Euler integration of the flow from noise (t = 0) to a gist (t = 1)."""
        x = torch.randn(len(chunk_states), self.blocks, self.channels, device=chunk_states.device, generator=generator)
        times = [flow_time_shift(i / steps, time_shift) for i in range(steps + 1)]
        for i in range(steps):
            t = torch.full((len(chunk_states),), times[i], device=chunk_states.device)
            x = x + self.forward(chunk_states, context, x, t).float() * (times[i + 1] - times[i])
        return x


def masked_decode_schedule(span: int, steps: int) -> list[int]:
    """Number of span positions known after each denoising step (MaskGIT cosine schedule)."""
    return [span - int(np.floor(span * np.cos(np.pi / 2 * (step + 1) / steps))) for step in range(steps)]
