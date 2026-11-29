"""Drafting rounds: which rows a round starts at, and what it is scored against.

A round starting at row s has the verified chunk at rows s .. s+7. The drafter predicts the target's own top-1
tokens at the rows after it. Dev rounds do not overlap, so each target token is scored at most once.
"""

import numpy as np
import torch
from jaxtyping import Bool, Int
from torch import Tensor

from gister.target import CHUNK_LEN


def span_in_one_answer(answer_id: np.ndarray, starts: np.ndarray, length: int) -> Bool[np.ndarray, " starts"]:
    """True where rows s .. s+length-1 exist and lie inside one answer."""
    total = len(answer_id)
    starts = np.asarray(starts)
    last = starts + length - 1
    return (last < total) & (answer_id[np.clip(starts, 0, total - 1)] == answer_id[np.clip(last, 0, total - 1)])


def nonoverlapping(starts: np.ndarray, spacing: int) -> Int[np.ndarray, " rounds"]:
    """Greedy pass in row order that keeps a start only if it is at least `spacing` rows after the last one kept."""
    kept, last = [], -(10**9)
    for start in starts:
        if start >= last + spacing:
            kept.append(start)
            last = start
    return np.array(kept, dtype=np.int64)


def chunk_pairs(answer_id: np.ndarray, chunk_starts: np.ndarray, length: int = CHUNK_LEN) -> Int[np.ndarray, " pairs"]:
    """Rows s where both chunk s and chunk s+length are valid and in the same answer (stage-2 training pairs)."""
    total = len(answer_id)
    valid = np.zeros(total, bool)
    valid[chunk_starts] = True
    pair = np.zeros(total, bool)
    pair[: total - length] = (
        valid[: total - length] & valid[length:] & (answer_id[: total - length] == answer_id[length:])
    )
    return np.nonzero(pair)[0]


def span_labels(
    answer_id: np.ndarray, top1: np.ndarray, starts: np.ndarray, length: int, offset: int = CHUNK_LEN
) -> tuple[Int[Tensor, "batch span"], Bool[Tensor, "batch span"]]:
    """The target's top-1 tokens at rows s+offset .. s+offset+length-1 and whether each row is inside s's answer.
    Labels outside the answer are clipped reads and must be masked by the caller."""
    total = len(answer_id)
    starts = np.asarray(starts)
    rows = (starts + offset)[:, None] + np.arange(length)[None]
    clipped = np.clip(rows, 0, total - 1)
    inside = (rows < total) & (answer_id[clipped] == answer_id[starts][:, None])
    return torch.from_numpy(top1[clipped]), torch.from_numpy(inside)
