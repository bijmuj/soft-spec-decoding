"""Cached target states and the drafting rounds built from them.

A state cache is a directory under data/ (cache, cache_pb, cache_pb2, ...). For each split (train, dev_math,
dev_code, dev_chat) it holds
    <split>_meta.npz      seq: answer id per row, top1: the target's top-1 next token per row
    <split>_L<layer>.npy  (rows, 4096) float16 hidden states, one file per cached layer
    stats_L<layer>.pt     per-dimension mean, std and max |x| over the train split
    lm_head.pt            the target's LM-head weight (vocab, 4096)
Row r is the target's state at one answer position. The state at row r predicts the token at row r + 1.
"""

from gister.data.cache import MultiStateCache, StateCache
from gister.data.latents import LatentStore
from gister.data.rounds import chunk_pairs, nonoverlapping, span_in_one_answer, span_labels
from gister.data.stats import LayerStats, load_layer_stats
from gister.data.tokens import load_token_items

__all__ = [
    "LatentStore",
    "LayerStats",
    "MultiStateCache",
    "StateCache",
    "chunk_pairs",
    "load_layer_stats",
    "load_token_items",
    "nonoverlapping",
    "span_in_one_answer",
    "span_labels",
]
