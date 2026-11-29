"""Stage-1 latents of every chunk, encoded once and kept on disk.

A 2M-row cache encodes to about 8 GB of float16, so latents live in memory-mapped .npy files under data/zcache/
and are read per batch. File names match the legacy scripts, so latents they encoded are reused.
"""

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from gister.paths import LATENTS


class LatentStore:
    """Latents of one or more caches read as one array. Indexing with an int array of any shape returns a
    float16 tensor of shape index.shape + (latent_tokens, latent_dim)."""

    def __init__(self, arrays: list[np.ndarray]):
        self.arrays = arrays
        self.row_offset = np.cumsum([0] + [len(array) for array in arrays])
        self.item_shape = tuple(arrays[0].shape[1:])

    def __len__(self) -> int:
        return int(self.row_offset[-1])

    def __getitem__(self, index: np.ndarray) -> Tensor:
        index = np.asarray(index)
        flat = index.reshape(-1)
        out = np.empty((len(flat), *self.item_shape), np.float16)
        for part, array in enumerate(self.arrays):
            mine = (flat >= self.row_offset[part]) & (flat < self.row_offset[part + 1])
            if mine.any():
                out[mine] = array[flat[mine] - self.row_offset[part]]
        return torch.from_numpy(out.reshape(index.shape + self.item_shape))


def latent_path(stage1_name: str, split: str, cache_name: str | None) -> Path:
    suffix = f"_{cache_name}" if cache_name else ""
    return LATENTS / f"{stage1_name}_{split}{suffix}.npy"


def load_or_encode(path: Path, rows: int, item_shape: tuple[int, ...], starts: np.ndarray,
                   encode_batch: Callable[[np.ndarray], Tensor], batch_size: int = 512,
                   in_memory: bool = False) -> np.ndarray:
    """Memory-map the latents at `path`, encoding every chunk start first if the file does not exist.
    Rows that are not chunk starts stay zero. `in_memory` (smoke runs) encodes into RAM and writes nothing."""
    path = Path(path)
    if not in_memory and path.exists():
        return np.load(path, mmap_mode="r")
    legacy_pt = path.with_suffix(".pt")
    if not in_memory and legacy_pt.exists():
        np.save(path, torch.load(legacy_pt).numpy())
        return np.load(path, mmap_mode="r")
    shape = (rows, *item_shape)
    if in_memory:
        latents = np.zeros(shape, np.float16)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        latents = np.lib.format.open_memmap(str(path) + ".tmp", "w+", np.float16, shape)
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            batch = starts[i:i + batch_size]
            latents[batch] = encode_batch(batch).half().cpu().numpy()
    if in_memory:
        return latents
    latents.flush()
    del latents
    os.replace(str(path) + ".tmp", path)
    return np.load(path, mmap_mode="r")
