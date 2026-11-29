"""Saving and loading checkpoints, including those written by the legacy scripts.

New checkpoints are dicts {"format": FORMAT, "config": {...}, "git": {...}, <module name>: state_dict, ...}.
Legacy checkpoints use the old attribute names (rin, rpos, kvl, ...). Each model class lists the renames in
LEGACY_RENAMES, and `load_weights` applies them when it sees a legacy state dict.
"""

import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from gister.paths import CKPT

FORMAT = "gister-v1"


def checkpoint_path(name: str) -> Path:
    return CKPT / f"{name}.pt"


def load_checkpoint(name: str) -> dict[str, Any]:
    return torch.load(checkpoint_path(name), map_location="cpu", weights_only=False)


def is_legacy(checkpoint: dict[str, Any]) -> bool:
    return checkpoint.get("format") != FORMAT


def save_checkpoint(name: str, config: dict[str, Any], git: dict[str, Any], **modules: nn.Module | dict | None) -> Path:
    path = checkpoint_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"format": FORMAT, "config": config, "git": git}
    for key, value in modules.items():
        payload[key] = value.state_dict() if isinstance(value, nn.Module) else value
    torch.save(payload, path)
    return path


def rename_legacy_keys(
    state_dict: dict[str, torch.Tensor], renames: tuple[tuple[str, str], ...]
) -> dict[str, torch.Tensor]:
    """Apply the first matching (pattern, replacement) to each key. Every key must match one pattern."""
    out = {}
    for key, value in state_dict.items():
        for pattern, replacement in renames:
            if re.search(pattern, key):
                out[re.sub(pattern, replacement, key, count=1)] = value
                break
        else:
            raise KeyError(f"legacy key {key!r} has no rename rule")
    return out


def load_weights(
    model: nn.Module,
    state_dict: dict[str, torch.Tensor],
    legacy: bool,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load a state dict, renaming legacy keys first. With strict=False, tensors whose shape differs are skipped
    and returned together with the missing keys (used to start a bigger model from a smaller one)."""
    if legacy:
        state_dict = rename_legacy_keys(state_dict, type(model).LEGACY_RENAMES)
    if strict:
        model.load_state_dict(state_dict)
        return [], []
    own = model.state_dict()
    keep = {key: value for key, value in state_dict.items() if key in own and own[key].shape == value.shape}
    skipped = sorted(set(state_dict) - set(keep))
    missing = model.load_state_dict(keep, strict=False).missing_keys
    return missing, skipped
