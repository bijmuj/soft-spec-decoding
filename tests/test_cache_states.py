"""The batching, padding and host-side write helpers of scripts/cache_states.py, on CPU."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gister.data.cache import LAYOUT_FILE, StateCache

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("cache_states", ROOT / "scripts" / "cache_states.py")
cache_states = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cache_states)


def test_batches_cover_every_answer_once():
    lengths = [100, 10, 50, 3, 80, 1, 60]
    batches = cache_states.make_batches(lengths, tokens=150, batch=3)
    seen = sorted(index for batch in batches for index in batch)
    assert seen == list(range(len(lengths)))
    for batch in batches:
        assert len(batch) <= 3
        assert len(batch) * max(lengths[index] for index in batch) <= 150


def test_batches_pack_long_first_and_respect_the_token_budget():
    batches = cache_states.make_batches([1000, 900, 5, 5], tokens=1024, batch=8)
    assert batches[0] == [0]  # 1000 + 900 would overflow the 1024-token budget
    assert batches[1] == [1]
    assert batches[2] == [2, 3]


def test_padded_ids_right_pads_and_keeps_the_mask():
    seqs = [{"prompt": [1, 2, 3], "resp": [4]}, {"prompt": [5], "resp": [6, 7, 8, 9]}]
    ids, mask = cache_states.padded_ids(seqs)
    assert ids.shape == (2, 5)
    assert mask.sum(1).tolist() == [4, 5]
    assert ids[0, :4].tolist() == [1, 2, 3, 4]
    assert ids[0, 4:].tolist() == [0]
    assert ids[1, :5].tolist() == [5, 6, 7, 8, 9]


def test_write_layer_writes_fp16_and_reduces_in_float64():
    values = torch.randn(5, 8)
    destination = np.zeros((9, 8), dtype=np.float16)
    layer, rows, total, total_sq, peak = cache_states.write_layer(1, destination, 3, values, reduce=True)
    reference = values.numpy().astype(np.float16).astype(np.float64)
    assert (layer, rows) == (1, 5)
    assert destination.dtype == np.float16
    assert (destination[3:8] == reference.astype(np.float16)).all()
    assert (destination[:3] == 0).all()
    assert np.allclose(total, reference.sum(0), rtol=0, atol=1e-6)
    assert np.allclose(total_sq, np.square(reference).sum(0), rtol=0, atol=1e-6)
    assert np.allclose(peak, np.abs(reference).max(0), rtol=0, atol=1e-6)


def test_write_layer_without_reduction_skips_the_statistics():
    destination = np.zeros((4, 8), dtype=np.float16)
    result = cache_states.write_layer(0, destination, 0, torch.randn(4, 8), reduce=False)
    assert result == (0, 4)


DIM, LAYERS, VOCAB = 8, (0, 1, 2), 11


def state(layer: int, position: int, token: int) -> torch.Tensor:
    """A deterministic stand-in for a hidden state, so a cached row can be checked exactly."""
    generator = torch.Generator().manual_seed(layer * 100003 + position * 17 + token + 1)
    return torch.randn(DIM, generator=generator) * (0.1 + 0.1 * layer) + layer


class Output:
    def __init__(self, hidden: list[torch.Tensor], logits: torch.Tensor):
        self.hidden_states = tuple(hidden)
        self.logits = logits.to(torch.bfloat16)


class FakeTarget:
    """A tiny deterministic target: 37 hidden states, the last one feeding a small LM head."""

    def __init__(self):
        self.lm_head = torch.nn.Module()
        self.lm_head.weight = torch.nn.Parameter(torch.randn(VOCAB, DIM) * 0.01, requires_grad=False)

    def __call__(self, ids, attention_mask=None, output_hidden_states=False):
        batch, length = ids.shape
        hidden = [torch.zeros(batch, length, DIM, dtype=torch.bfloat16) for _ in range(37)]
        for layer in (*LAYERS, 36):
            hidden[layer] = torch.stack(
                [
                    torch.stack([state(layer, position, int(ids[b, position])) for position in range(length)])
                    for b in range(batch)
                ]
            ).to(torch.bfloat16)
        return Output(hidden, hidden[36].float() @ self.lm_head.weight.T)


ITEMS = [
    {"prompt": [3, 4, 5], "resp": [6, 7, 8, 9]},
    {"prompt": [2], "resp": [1, 2, 3, 4, 5, 6]},
    {"prompt": [7, 8], "resp": [9, 10]},
]


@pytest.fixture
def cpu_device(monkeypatch):
    """Run the CUDA-shaped cache loop on CPU: the two device moves are the only thing stubbed."""
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    as_tensor = torch.as_tensor
    monkeypatch.setattr(
        torch,
        "as_tensor",
        lambda data, *args, **kwargs: as_tensor(
            data, *[a for a in args if a != "cuda"], **{k: v for k, v in kwargs.items() if k != "device"}
        ),
    )


def cached_rows(directory, split, layer):
    """Every chunk file of one (split, layer), concatenated in chunk order."""
    files = sorted(Path(directory).glob(f"{split}_L{layer}_c*.npy"))
    return np.concatenate([np.load(file) for file in files])


def test_cache_split_batches_threads_and_writes_what_the_target_produced(cpu_device, tmp_path):
    """End to end on CPU: batching, padded forward, sharded threaded write, statistics and metadata."""
    config = cache_states.CacheConfig(name="t", batch=2, tokens=64, threads=4, rows_per_chunk=5)
    (tmp_path / LAYOUT_FILE).write_text(json.dumps({"rows_per_chunk": 5}))
    statistics = cache_states.cache_split(FakeTarget(), "train", ITEMS, LAYERS, tmp_path, DIM, config)

    total = sum(len(item["resp"]) for item in ITEMS)
    meta = np.load(tmp_path / "train_meta.npz")
    assert meta["seq"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2]
    assert meta["next"].tolist()[:4] == [6, 7, 8, 9]

    assert len(list(tmp_path.glob("train_L0_c*.npy"))) == 3  # 12 rows in chunks of 5
    assert np.load(tmp_path / "train_L0_c0002.npy").shape == (2, DIM)
    for layer in LAYERS:
        cached = cached_rows(tmp_path, "train", layer)
        assert cached.shape == (total, DIM)
        assert cached.dtype == np.float16
        expected, seen = [], {}
        for answer in meta["seq"]:
            offset = seen.get(int(answer), 0)
            seen[int(answer)] = offset + 1
            item = ITEMS[int(answer)]
            position = len(item["prompt"]) - 1 + offset
            token = item["prompt"][position] if offset == 0 else item["resp"][offset - 1]
            expected.append(state(layer, position, token).to(torch.bfloat16).float().numpy())
        expected = np.stack(expected).astype(np.float16)
        assert np.array_equal(cached, expected)
        reference = expected.astype(np.float64)
        assert np.allclose(statistics[layer]["mean"], reference.mean(0), atol=1e-4)
        assert np.allclose(statistics[layer]["std"], reference.std(0), atol=1e-4)
        assert np.allclose(statistics[layer]["maxabs"], np.abs(reference).max(0), atol=1e-4)


class CountingTarget(FakeTarget):
    """Counts forward passes and can fail one of them, to stand in for a run that gets killed."""

    def __init__(self, fail_on: int | None = None):
        super().__init__()
        self.calls, self.fail_on = 0, fail_on

    def __call__(self, ids, **kwargs):
        self.calls += 1
        if self.calls == self.fail_on:
            raise RuntimeError("killed mid-run")
        return super().__call__(ids, **kwargs)


def expected_rows(items, meta, layer):
    rows, seen = [], {}
    for answer in meta["seq"]:
        offset = seen.get(int(answer), 0)
        seen[int(answer)] = offset + 1
        item = items[int(answer)]
        position = len(item["prompt"]) - 1 + offset
        token = item["prompt"][position] if offset == 0 else item["resp"][offset - 1]
        rows.append(state(layer, position, token).to(torch.bfloat16).float().numpy())
    return np.stack(rows).astype(np.float16)


def test_interrupted_run_resumes_instead_of_starting_over(cpu_device, tmp_path):
    config = cache_states.CacheConfig(name="t", batch=2, tokens=64, threads=2, rows_per_chunk=5)
    with pytest.raises(RuntimeError):
        cache_states.cache_split(CountingTarget(fail_on=2), "train", ITEMS, LAYERS, tmp_path, DIM, config, 1)
    assert (tmp_path / "train_progress.json").exists()

    resumed = CountingTarget()
    statistics = cache_states.cache_split(resumed, "train", ITEMS, LAYERS, tmp_path, DIM, config, 1)
    assert resumed.calls == 1  # the first batch was already on disk
    meta = np.load(tmp_path / "train_meta.npz")
    assert meta["seq"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2]
    for layer in LAYERS:
        assert np.array_equal(cached_rows(tmp_path, "train", layer), expected_rows(ITEMS, meta, layer))
    reference = expected_rows(ITEMS, meta, LAYERS[0]).astype(np.float64)
    assert np.allclose(statistics[LAYERS[0]]["mean"], reference.mean(0), atol=1e-4)


def test_a_different_batch_setting_does_not_resume(cpu_device, tmp_path):
    first = cache_states.CacheConfig(name="t", batch=2, tokens=64, threads=2, rows_per_chunk=5)
    with pytest.raises(RuntimeError):
        cache_states.cache_split(CountingTarget(fail_on=2), "train", ITEMS, LAYERS, tmp_path, DIM, first, 1)
    other = cache_states.CacheConfig(name="t", batch=3, tokens=64, threads=2, rows_per_chunk=5)
    fresh = CountingTarget()
    cache_states.cache_split(fresh, "train", ITEMS, LAYERS, tmp_path, DIM, other, 1)
    assert fresh.calls == 1  # 3 answers fit in one batch at --batch 3, so nothing was resumed
    meta = np.load(tmp_path / "train_meta.npz")
    assert sorted(meta["seq"].tolist()) == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2]


def test_no_resume_flag_starts_over(cpu_device, tmp_path):
    first = cache_states.CacheConfig(name="t", batch=2, tokens=64, threads=2, rows_per_chunk=5)
    with pytest.raises(RuntimeError):
        cache_states.cache_split(CountingTarget(fail_on=2), "train", ITEMS, LAYERS, tmp_path, DIM, first, 1)
    fresh = CountingTarget()
    config = cache_states.CacheConfig(name="t", batch=2, tokens=64, threads=2, resume=False, rows_per_chunk=5)
    cache_states.cache_split(fresh, "train", ITEMS, LAYERS, tmp_path, DIM, config, 1)
    assert fresh.calls == 2


def test_piece_ranges_split_writes_at_chunk_boundaries():
    assert cache_states.piece_ranges(0, 4, 10) == [(0, 0, 0, 4)]
    assert cache_states.piece_ranges(8, 4, 10) == [(0, 8, 0, 2), (1, 0, 2, 4)]
    assert cache_states.piece_ranges(9, 12, 10) == [(0, 9, 0, 1), (1, 0, 1, 11), (2, 0, 11, 12)]


def test_sharded_rows_read_back_through_the_library(cpu_device, tmp_path):
    config = cache_states.CacheConfig(name="t", batch=2, tokens=64, threads=2, rows_per_chunk=5)
    statistics = cache_states.cache_split(FakeTarget(), "train", ITEMS, LAYERS, tmp_path, DIM, config)
    for layer, values in statistics.items():
        torch.save({key: torch.from_numpy(value) for key, value in values.items()}, tmp_path / f"stats_L{layer}.pt")
    (tmp_path / LAYOUT_FILE).write_text(json.dumps({"rows_per_chunk": 5}))

    cache = StateCache(tmp_path, "train", LAYERS)
    rows = np.array([0, 4, 5, 11, 3])  # crosses chunk 0 -> 1 and is out of order
    got = cache.read(rows, LAYERS[0])
    expected = expected_rows(ITEMS, np.load(tmp_path / "train_meta.npz"), LAYERS[0])[rows]
    reference = cache.stats[LAYERS[0]].normalize(torch.from_numpy(expected.astype(np.float32)))
    assert torch.allclose(got, reference, atol=1e-5)
    assert cache.chunk(np.array([0]), 8).shape == (1, len(LAYERS) * 8, DIM)
