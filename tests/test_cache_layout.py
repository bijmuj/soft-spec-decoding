"""The sharded cache layout: chunk files, layout.json, and the reader's fallback to single files."""

import json

import numpy as np
import pytest
import torch
from conftest import LAYERS, STATE_DIM, read_train_rows

from gister.data.cache import LAYOUT_FILE, LayerShards, StateCache, chunk_path


def test_chunk_files_and_layout_match_the_reader(tiny_cache):
    layout = json.loads((tiny_cache / LAYOUT_FILE).read_text())
    assert layout["rows_per_chunk"] == 17
    assert len(list(tiny_cache.glob("train_L18_c*.npy"))) == 23  # ~390 rows in 17-row chunks
    rows = len(np.load(tiny_cache / "train_meta.npz")["seq"])
    shards = LayerShards(tiny_cache, "train", 18, rows, 17)
    assert shards.sharded
    assert shards.shape == (rows, STATE_DIM)
    assert shards.take(np.array([0])).tolist() == np.load(chunk_path(tiny_cache, "train", 18, 0, True))[:1].tolist()


def test_reader_crosses_chunk_boundaries_in_any_order(tiny_cache):
    cache = StateCache(tiny_cache, "train", LAYERS)
    rows = np.array([[16, 17, 33, 34], [1, 50, 16, 0]])  # 16 -> 17 and 33 -> 34 change chunk file
    got = cache.read(rows, 18)
    expected = cache.stats[18].normalize(torch.from_numpy(read_train_rows(tiny_cache, "train", 18)[rows]))
    assert torch.allclose(got, expected)
    assert got.shape == (2, 4, STATE_DIM)


def test_chunk_reads_are_layer_major_and_cover_every_position(tiny_cache):
    cache = StateCache(tiny_cache, "train", LAYERS)
    chunk = cache.chunk(np.array([5]), 8)
    assert chunk.shape == (1, len(LAYERS) * 8, STATE_DIM)
    for index, layer in enumerate(LAYERS):
        expected = cache.read(np.array([[5 + position for position in range(8)]]), layer)
        assert torch.allclose(chunk[0, index * 8 : (index + 1) * 8], expected[0])


def test_pre_sharding_single_file_cache_still_reads(single_file_cache, tiny_cache):
    single = StateCache(single_file_cache, "train", LAYERS)
    sharded = StateCache(tiny_cache, "train", LAYERS)
    rows = np.arange(0, 40)
    assert torch.equal(single.read(rows, 18), sharded.read(rows, 18))


def test_missing_layout_means_single_file(single_file_cache):
    assert not (single_file_cache / LAYOUT_FILE).exists()
    shards = LayerShards(single_file_cache, "train", 18, rows=400, rows_per_chunk=None)
    assert not shards.sharded
    assert shards.shards == 1


def test_an_invalid_chunk_size_is_rejected(tmp_path):
    np.savez(tmp_path / "train_meta.npz", seq=np.zeros(4, np.int32), top1=np.zeros(4, np.int32))
    (tmp_path / LAYOUT_FILE).write_text(json.dumps({"rows_per_chunk": 0}))
    with pytest.raises(ValueError, match="rows_per_chunk"):
        StateCache(tmp_path, "train", (18,))
