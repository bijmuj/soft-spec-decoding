"""Offline drafting metrics, all scored against the target's own top-1 tokens (teacher forced)."""

import numpy as np
from jaxtyping import Bool, Float, Int
from torch import Tensor


def leading_matches(
    draft: Int[Tensor, "batch span"], labels: Int[Tensor, "batch span"], valid: Bool[Tensor, "batch span"] | None = None
) -> Int[Tensor, " batch"]:
    """Number of drafted tokens before the first mismatch (positions outside `valid` count as mismatches)."""
    match = draft == labels
    if valid is not None:
        match = match & valid
    return match.int().cumprod(1).sum(1)


def accepted_per_round(
    draft: Tensor, labels: Tensor, valid: Tensor | None = None, cap: int | None = None
) -> Float[Tensor, " batch"]:
    """Accepted tokens in a greedy verification round: leading matches plus the target's bonus token.
    `cap` limits the matches counted (cap 8 makes a long-span drafter comparable with the 8-token drafters)."""
    lead = leading_matches(draft, labels, valid)
    if cap is not None:
        lead = lead.clamp(max=cap)
    return (lead + 1).float()


def bag_rate(
    draft: Int[Tensor, "batch span"], labels: Int[Tensor, "batch span"], valid: Bool[Tensor, "batch span"]
) -> Float[Tensor, " batch"]:
    """Fraction of the target's tokens that appear anywhere in the draft, ignoring order."""
    found = (labels[:, :, None] == draft[:, None, :]).any(-1) & valid
    return found.sum(1).float() / valid.sum(1).clamp(min=1)


POSITION_BUCKET_EDGES = (0, 8, 32, 64, 128, 256, 512)


def position_buckets(span: int) -> list[tuple[int, int]]:
    edges = [edge for edge in POSITION_BUCKET_EDGES if edge < span] + [span]
    return list(zip(edges[:-1], edges[1:], strict=True))


def match_rate_by_position(hits: Float[Tensor, " span"], counts: Float[Tensor, " span"]) -> dict[str, float]:
    """Per-position match rate (not only the leading run), pooled into buckets 1-8, 9-32, 33-64, ..."""
    return {
        f"{lo + 1}-{hi}": float(hits[lo:hi].sum() / counts[lo:hi].sum().clamp(min=1))
        for lo, hi in position_buckets(len(hits))
    }


def paired_bootstrap(difference: np.ndarray, resamples: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of per-round differences between two arms on the same rounds, with a 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    means = difference[rng.integers(0, len(difference), (resamples, len(difference)))].mean(1)
    return float(difference.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
