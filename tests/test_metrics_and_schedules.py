import math

import numpy as np
import pytest
import torch

from gister.metrics import accepted_per_round, bag_rate, match_rate_by_position, paired_bootstrap, position_buckets
from gister.models.span import masked_decode_schedule
from gister.nn import flow_time_shift, warmup_cosine


def test_accepted_counts_leading_matches_plus_bonus():
    labels = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]])
    draft = torch.tensor([[1, 2, 9, 4], [9, 2, 3, 4], [1, 2, 3, 4]])
    assert accepted_per_round(draft, labels).tolist() == [3.0, 1.0, 5.0]
    assert accepted_per_round(draft, labels, cap=2).tolist() == [3.0, 1.0, 3.0]


def test_positions_outside_the_answer_stop_the_run():
    labels, draft = torch.tensor([[1, 2, 3]]), torch.tensor([[1, 2, 3]])
    valid = torch.tensor([[True, False, True]])
    assert accepted_per_round(draft, labels, valid).item() == 2.0


def test_bag_rate_ignores_order():
    labels = torch.tensor([[1, 2, 3, 4]])
    draft = torch.tensor([[4, 3, 9, 9]])
    assert bag_rate(draft, labels, torch.ones(1, 4, dtype=torch.bool)).item() == pytest.approx(0.5)


def test_position_buckets():
    assert position_buckets(256) == [(0, 8), (8, 32), (32, 64), (64, 128), (128, 256)]
    rates = match_rate_by_position(torch.ones(16), torch.full((16,), 2.0))
    assert rates == {"1-8": 0.5, "9-16": 0.5}


def test_paired_bootstrap_is_deterministic_and_brackets_the_mean():
    difference = np.random.default_rng(0).normal(0.3, 1.0, size=200)
    mean, low, high = paired_bootstrap(difference)
    assert (mean, low, high) == paired_bootstrap(difference)
    assert low < mean < high


@pytest.mark.parametrize("total", [1, 500, 10000])
def test_warmup_cosine_matches_legacy_lambda(total):
    def legacy(step):
        return min(1, (step + 1) / 500) * max(0.1, 0.5 * (1 + np.cos(np.pi * min(1, step / max(1, total)))))

    for step in [0, 1, 250, 499, 500, total // 2, total - 1, total + 10]:
        assert warmup_cosine(step, total) == pytest.approx(legacy(step), abs=1e-15)


def test_flow_time_shift():
    assert flow_time_shift(0.0, 3.0) == 0.0
    assert flow_time_shift(1.0, 3.0) == 1.0
    assert flow_time_shift(0.5, 1.0) == 0.5
    assert flow_time_shift(0.5, 3.0) < 0.5


def test_masked_schedule_reaches_the_full_span():
    for span, steps in [(256, 16), (64, 4), (8, 8)]:
        schedule = masked_decode_schedule(span, steps)
        assert schedule == sorted(schedule)
        assert schedule[-1] == span
        legacy = [span - int(np.floor(span * np.cos(np.pi / 2 * (k + 1) / steps))) for k in range(steps)]
        assert schedule == legacy
    assert math.isclose(masked_decode_schedule(256, 16)[0], 256 - math.floor(256 * math.cos(math.pi / 32)))
