"""The data layer must read exactly what the legacy scripts read: same rows, same normalization, same rounds."""

import numpy as np
import torch

from gister.data import (
    LatentStore,
    MultiStateCache,
    StateCache,
    chunk_pairs,
    load_layer_stats,
    nonoverlapping,
    span_in_one_answer,
    span_labels,
)
from gister.target import CHUNK_LEN


def legacy_stats(cache):
    import plan_gist

    return plan_gist.load_stats(str(cache))


def test_layer_stats_match(tiny_cache):
    for (mean, std, massive), layer in zip(legacy_stats(tiny_cache), (18, 24, 30, 36), strict=True):
        stats = load_layer_stats(tiny_cache, layer)
        assert torch.equal(stats.mean, mean)
        assert torch.equal(stats.std, std)
        assert torch.equal(stats.massive, massive)
    assert load_layer_stats(tiny_cache, 18).massive[5]
    assert not load_layer_stats(tiny_cache, 36).massive.any()


def test_chunk_states_match(tiny_cache):
    import ae_gate

    legacy = ae_gate.Data(str(tiny_cache), "train", [18, 24, 30, 36], CHUNK_LEN, legacy_stats(tiny_cache))
    cache = StateCache(tiny_cache, "train")
    assert np.array_equal(cache.chunk_starts(), legacy.starts)
    starts = np.random.default_rng(1).choice(legacy.starts, 40)
    assert torch.equal(cache.chunk(starts), legacy.get(starts)[0])


def test_context_states_match(tiny_cache):
    import ae_gate
    import plan_bigpred

    legacy = ae_gate.Data(str(tiny_cache), "train", [18, 24, 30, 36], CHUNK_LEN, legacy_stats(tiny_cache))
    cache = StateCache(tiny_cache, "train")
    starts = np.random.default_rng(2).choice(legacy.starts, 40)
    states, inside = cache.context(starts, 12, (30, 36))
    assert torch.equal(states, plan_bigpred.get_ctx(legacy, starts, 12))
    assert torch.equal(~inside, states.abs().sum(-1) == 0)


def test_multi_cache_matches_legacy(tiny_cache):
    import ae_gate
    import stage2

    stats = legacy_stats(tiny_cache)
    legacy = stage2.MultiData(
        [ae_gate.Data(str(tiny_cache), split, [18, 24, 30, 36], CHUNK_LEN, stats) for split in ("train", "dev_math")]
    )
    cache = MultiStateCache(
        [
            StateCache(tiny_cache, "train", stats_dir=tiny_cache),
            StateCache(tiny_cache, "dev_math", stats_dir=tiny_cache),
        ]
    )
    assert np.array_equal(cache.answer_id, legacy.seq)
    rows = cache.chunk_starts()[::7]
    assert torch.equal(cache.chunk(rows), legacy.get(rows)[0])


def test_rounds_match(tiny_cache):
    import ae_gate
    import plan_full
    import plan_gist

    cache = StateCache(tiny_cache, "dev_math")
    rows = np.arange(len(cache))
    assert np.array_equal(span_in_one_answer(cache.answer_id, rows, 16), plan_gist.round_ok(cache.answer_id, rows, 16))
    starts = rows[span_in_one_answer(cache.answer_id, rows, 16)]
    assert np.array_equal(nonoverlapping(starts, 16), ae_gate.nonoverlap(starts, 16))
    legacy_data = ae_gate.Data(str(tiny_cache), "dev_math", [18, 24, 30, 36], CHUNK_LEN, legacy_stats(tiny_cache))
    labels, inside = span_labels(cache.answer_id, cache.top1, starts, 32)
    legacy_labels, legacy_inside = plan_full.span(legacy_data, cache.top1, starts, 32)
    assert torch.equal(labels, legacy_labels)
    assert torch.equal(inside, legacy_inside)


def test_chunk_pairs_definition(tiny_cache):
    cache = StateCache(tiny_cache, "train")
    starts = cache.chunk_starts()
    pairs = chunk_pairs(cache.answer_id, starts)
    valid = set(starts.tolist())
    for row in pairs:
        assert row in valid
        assert row + CHUNK_LEN in valid
        assert cache.answer_id[row] == cache.answer_id[row + CHUNK_LEN]


def test_latent_store_matches_legacy():
    import stage2

    rng = np.random.default_rng(3)
    arrays = [rng.normal(size=(n, 2, 3)).astype(np.float16) for n in (5, 9)]
    index = rng.integers(0, 14, size=(4, 3))
    assert torch.equal(LatentStore(arrays)[index], stage2.ZStore(arrays)[index])
