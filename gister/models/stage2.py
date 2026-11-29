"""Stage 2: predict the next chunk from the current one.

Inputs, as one token sequence for a transformer:
    chunk_states  the verified chunk's target states (4 layers x 8 positions), optional
    history       the stage-1 latents of the last `history` chunks
    x_t           the noisy next latent (flow mode) or zeros (det mode), plus a flow-time embedding
Outputs are read at the last `outputs` tokens: the next chunk's latent, or with `direct_dim` the next 8 normalized
final-layer states (no latent, decoded straight through the LM head).

Context positions before the chunk enter in one of two ways. As tokens, the caller appends them to
`chunk_states`. As keys and values (`context_rows` > 0), they pass through `ContextAttentionBlock`s that every
layer attends to, as in DFlash.
"""

import torch
import torch.nn as nn
from jaxtyping import Bool, Float
from torch import Tensor

from gister.nn.blocks import (
    POSITION_INIT_STD,
    ContextAttentionBlock,
    StateInput,
    run_layers,
    sinusoidal_embedding,
    transformer_stack,
)


class NextChunkPredictor(nn.Module):
    LEGACY_RENAMES = (
        (r"^kin\.", "context_in.proj."),
        (r"^kpos$", "context_in.pos"),
        (r"^kvl\.(\d+)\.n1\.", r"context_layers.\1.norm."),
        (r"^kvl\.(\d+)\.nc\.", r"context_layers.\1.context_norm."),
        (r"^kvl\.(\d+)\.n2\.", r"context_layers.\1.mlp_norm."),
        (r"^kvl\.", "context_layers."),
        (r"^cin\.", "history_in."),
        (r"^xin\.", "noisy_in."),
        (r"^pos$", "token_pos"),
        (r"^temb\.", "time_mlp."),
        (r"^rin\.", "chunk_in.proj."),
        (r"^rpos$", "chunk_in.pos"),
        (r"^body\.", "body."),
        (r"^out\.", "out."),
    )

    def __init__(
        self,
        latent_tokens: int,
        latent_dim: int,
        width: int = 512,
        depth: int = 6,
        history: int = 1,
        chunk_rows: int = 0,
        state_dim: int = 4096,
        direct_outputs: int = 0,
        context_rows: int = 0,
        checkpointing: bool = False,
    ):
        """direct_outputs > 0: predict that many normalized final-layer states instead of the next latent."""
        super().__init__()
        self.outputs = direct_outputs or latent_tokens
        self.checkpointing = checkpointing
        if context_rows:
            self.context_in = StateInput(state_dim, width, context_rows)
            self.context_layers = nn.ModuleList([ContextAttentionBlock(width) for _ in range(depth)])
        self.history_in = nn.Linear(latent_dim, width)
        self.noisy_in = nn.Linear(latent_dim, width)
        self.token_pos = nn.Parameter(torch.randn(history * latent_tokens + self.outputs, width) * POSITION_INIT_STD)
        self.time_mlp = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        if chunk_rows:
            self.chunk_in = StateInput(state_dim, width, chunk_rows)
        if not context_rows:
            self.body = transformer_stack(width, depth)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, state_dim if direct_outputs else latent_dim))

    def forward(
        self,
        history: Float[Tensor, "batch hist_tokens latent_dim"],
        x_t: Float[Tensor, "batch outputs latent_dim"],
        t: Float[Tensor, " batch"],
        chunk_states: Float[Tensor, "batch chunk_rows state_dim"] | None = None,
        context: Float[Tensor, "batch ctx state_dim"] | None = None,
        context_padding: Bool[Tensor, "batch ctx"] | None = None,
    ) -> Float[Tensor, "batch outputs out_dim"]:
        time = self.time_mlp(sinusoidal_embedding(t))[:, None]
        hidden = torch.cat([self.history_in(history), self.noisy_in(x_t) + time], 1) + self.token_pos
        if chunk_states is not None:
            hidden = torch.cat([self.chunk_in(chunk_states), hidden], 1)
        checkpointing = self.checkpointing and self.training
        if hasattr(self, "context_layers"):
            hidden = run_layers(
                self.context_layers, hidden, self.context_in(context), context_padding, checkpointing=checkpointing
            )
        elif checkpointing:
            hidden = run_layers(self.body.layers, hidden, checkpointing=True)
        else:
            hidden = self.body(hidden)
        return self.out(hidden[:, -self.outputs :])
