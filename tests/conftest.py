"""Shared fixtures. Tests run on CPU with small widths and a tiny synthetic state cache.

The legacy scripts are importable (from legacy/) so tests can check that the package reproduces them exactly.
GISTER_ROOT points at a temporary directory so neither the package nor the legacy scripts touch real data.
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
os.environ["GISTER_ROOT"] = tempfile.mkdtemp(prefix="gister-tests-")
sys.path.insert(0, str(ROOT / "legacy"))

LAYERS = (18, 24, 30, 36)
STATE_DIM = 64
VOCAB = 50


@pytest.fixture(scope="session")
def tiny_cache(tmp_path_factory) -> Path:
    """A state cache with the real file layout: 3 splits of short answers, 4 layers, one massive dimension."""
    directory = tmp_path_factory.mktemp("cache")
    rng = np.random.default_rng(0)
    for split in ("train", "dev_math"):
        lengths = rng.integers(10, 60, size=12)
        answer_id = np.repeat(np.arange(len(lengths)), lengths)
        top1 = rng.integers(0, VOCAB, size=len(answer_id)).astype(np.int32)
        np.savez(directory / f"{split}_meta.npz", seq=answer_id, top1=top1, margin=np.zeros(len(answer_id)))
        for layer in LAYERS:
            states = rng.normal(size=(len(answer_id), STATE_DIM)).astype(np.float16)
            if layer != 36:
                states[:, 5] *= 200
            np.save(directory / f"{split}_L{layer}.npy", states)
    for layer in LAYERS:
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
