"""The batching, padding and host-side write helpers of scripts/cache_states.py, on CPU."""

import importlib.util
from pathlib import Path

import numpy as np
import torch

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


def test_cache_split_batches_threads_and_writes_what_the_target_produced(monkeypatch, tmp_path):
    """End to end on CPU, with the two device moves stubbed: batching, padded forward, threaded write, stats."""
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    as_tensor = torch.as_tensor
    monkeypatch.setattr(
        torch,
        "as_tensor",
        lambda data, *args, **kwargs: as_tensor(
            data, *[a for a in args if a != "cuda"], **{k: v for k, v in kwargs.items() if k != "device"}
        ),
    )
    items = [
        {"prompt": [3, 4, 5], "resp": [6, 7, 8, 9]},
        {"prompt": [2], "resp": [1, 2, 3, 4, 5, 6]},
        {"prompt": [7, 8], "resp": [9, 10]},
    ]
    config = cache_states.CacheConfig(name="t", batch=2, tokens=64, threads=4)
    statistics = cache_states.cache_split(FakeTarget(), "train", items, LAYERS, tmp_path, DIM, config)

    total = sum(len(item["resp"]) for item in items)
    meta = np.load(tmp_path / "train_meta.npz")
    assert meta["seq"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2]
    assert meta["next"].tolist()[:4] == [6, 7, 8, 9]

    for layer in LAYERS:
        cached = np.load(tmp_path / f"train_L{layer}.npy")
        assert cached.shape == (total, DIM)
        assert cached.dtype == np.float16
        expected, seen = [], {}
        for answer in meta["seq"]:
            offset = seen.get(int(answer), 0)
            seen[int(answer)] = offset + 1
            item = items[int(answer)]
            position = len(item["prompt"]) - 1 + offset
            token = item["prompt"][position] if offset == 0 else item["resp"][offset - 1]
            expected.append(state(layer, position, token).to(torch.bfloat16).float().numpy())
        expected = np.stack(expected).astype(np.float16)
        assert np.array_equal(cached, expected)
        reference = expected.astype(np.float64)
        assert np.allclose(statistics[layer]["mean"], reference.mean(0), atol=1e-4)
        assert np.allclose(statistics[layer]["std"], reference.std(0), atol=1e-4)
        assert np.allclose(statistics[layer]["maxabs"], np.abs(reference).max(0), atol=1e-4)
