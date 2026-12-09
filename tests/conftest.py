"""Shared fixtures. Tests run on CPU with small widths and a synthetic state cache in a temporary GISTER_ROOT.

GISTER_ROOT points at a temporary directory, so no test reads or writes the real data/ tree.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ["GISTER_ROOT"] = tempfile.mkdtemp(prefix="gister-tests-")

LAYERS = (18, 24, 30, 36)
MANY_LAYERS = (0, 6, 12, 18, 24, 30, 36)
STATE_DIM = 64
VOCAB = 50


def write_cache(directory: Path, layers: tuple[int, ...]) -> Path:
    """A state cache with the real file layout: 2 splits of short answers, one massive dimension."""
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
            np.save(directory / f"{split}_L{layer}.npy", states)
    for layer in layers:
        states = np.load(directory / f"train_L{layer}.npy").astype(np.float32)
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


@pytest.fixture(scope="session")
def tiny_cache(tmp_path_factory) -> Path:
    """The four layers the published autoencoder reads."""
    return write_cache(tmp_path_factory.mktemp("cache"), LAYERS)


@pytest.fixture(scope="session")
def many_layer_cache(tmp_path_factory) -> Path:
    """A cache with the candidate set the layer selector chooses from."""
    return write_cache(tmp_path_factory.mktemp("cache_many"), MANY_LAYERS)
