"""Shared fixtures. Tests run on CPU with small widths and a synthetic state cache in a temporary GISTER_ROOT.

GISTER_ROOT points at a temporary directory, so no test reads or writes the real data/ tree. The caches are
written the way scripts/cache_states.py writes them - chunk files plus layout.json - with a deliberately tiny
`rows_per_chunk`, so every reader test crosses a chunk boundary.
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from gister.data.cache import chunk_path

os.environ["GISTER_ROOT"] = tempfile.mkdtemp(prefix="gister-tests-")

LAYERS = (18, 24, 30, 36)
MANY_LAYERS = (0, 6, 12, 18, 24, 30, 36)
STATE_DIM = 64
VOCAB = 50


def write_cache(directory: Path, layers: tuple[int, ...], rows_per_chunk: int | None = 17) -> Path:
    """A state cache with the real file layout: 2 splits of short answers, one massive dimension.

    `rows_per_chunk=None` writes the pre-sharding layout (one file per layer) so the reader's fallback is tested.
    """
    rng = np.random.default_rng(0)
    for split in ("train", "dev_math"):
        lengths = rng.integers(10, 60, size=12)
        answer_id = np.repeat(np.arange(len(lengths)), lengths)
        top1 = rng.integers(0, VOCAB, size=len(answer_id)).astype(np.int32)
        np.savez(directory / f"{split}_meta.npz", seq=answer_id, top1=top1, margin=np.zeros(len(answer_id)))
        for layer in layers:
            states = rng.normal(size=(len(answer_id), STATE_DIM)).astype(np.float16)
            if layer != layers[-1]:
                states[:, 5] *= 200
            if rows_per_chunk:
                for index, start in enumerate(range(0, len(states), rows_per_chunk)):
                    np.save(chunk_path(directory, split, layer, index, True), states[start : start + rows_per_chunk])
            else:
                np.save(directory / f"{split}_L{layer}.npy", states)
    if rows_per_chunk:
        (directory / "layout.json").write_text(json.dumps({"format": 2, "rows_per_chunk": rows_per_chunk}))
    for layer in layers:
        states = read_train_rows(directory, "train", layer).astype(np.float32)
        torch.save(
            {
                "mean": torch.from_numpy(states.mean(0)),
                "std": torch.from_numpy(states.std(0)),
                "maxabs": torch.from_numpy(np.abs(states).max(0)),
            },
            directory / f"stats_L{layer}.pt",
        )
    torch.save(torch.randn(VOCAB, STATE_DIM).to(torch.bfloat16), directory / "lm_head.pt")
    return directory


def read_train_rows(directory: Path, split: str, layer: int) -> np.ndarray:
    files = sorted(Path(directory).glob(f"{split}_L{layer}_c*.npy")) or [Path(directory) / f"{split}_L{layer}.npy"]
    return np.concatenate([np.load(file) for file in files])


@pytest.fixture(scope="session")
def tiny_cache(tmp_path_factory) -> Path:
    """The four layers the published autoencoder reads, sharded into 17-row chunk files."""
    return write_cache(tmp_path_factory.mktemp("cache"), LAYERS)


@pytest.fixture(scope="session")
def single_file_cache(tmp_path_factory) -> Path:
    """The same cache in the pre-sharding layout, for the reader's fallback path."""
    return write_cache(tmp_path_factory.mktemp("cache_single"), LAYERS, rows_per_chunk=None)


@pytest.fixture(scope="session")
def many_layer_cache(tmp_path_factory) -> Path:
    """A cache with the candidate set the layer selector chooses from."""
    return write_cache(tmp_path_factory.mktemp("cache_many"), MANY_LAYERS)
