"""Reading normalized target states from the on-disk caches.

A cache stores one split's rows for every cached layer, sharded into fixed-size chunk files so no single file has
to be as large as the split (a 37-layer train split is ~155 GB, one chunk file is `rows_per_chunk x 4,096 x 2`
bytes). `layout.json` records the chunk size; a cache written before sharding has no layout file and is read from
its single `_L<layer>.npy` file.
"""

import json
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from jaxtyping import Bool, Float, Int
from torch import Tensor

from gister.data.stats import LayerStats, load_layer_stats
from gister.target import CACHED_LAYERS, CHUNK_LEN, FINAL_LAYER

LAYOUT_FILE = "layout.json"


def parse_layer_spec(spec: str) -> tuple[int, ...]:
    """'all' -> every layer; '0:36:2' -> (0, 2, ..., 36); '18,24,30,36' -> (18, 24, 30, 36).

    The final normed state is always included, because it is what the decoder reconstructs.
    """
    spec = spec.strip().lower()
    if spec in ("all", "*"):
        layers = list(range(FINAL_LAYER + 1))
    elif ":" in spec:
        start, stop, step = (int(part) for part in spec.split(":"))
        layers = list(range(start, stop + 1, step))
    else:
        layers = [int(part) for part in spec.split(",") if part.strip()]
    if FINAL_LAYER not in layers:
        layers.append(FINAL_LAYER)
    return tuple(sorted(set(layers)))


def discover_layers(cache_dir: Path) -> tuple[int, ...]:
    """The layers a cache directory holds, from its per-layer statistics files, in ascending order."""
    layers = []
    for path in Path(cache_dir).glob("stats_L*.pt"):
        layers.append(int(path.stem.removeprefix("stats_L")))
    if not layers:
        raise FileNotFoundError(f"no stats_L<layer>.pt files in {cache_dir}")
    return tuple(sorted(layers))


def load_layout(cache_dir: Path) -> dict:
    """The cache's layout.json, or {} for a single-file cache written before sharding."""
    path = Path(cache_dir) / LAYOUT_FILE
    return json.loads(path.read_text()) if path.exists() else {}


CHUNK_DIGITS = 4  # zero-padded, so `ls` and glob() order the chunks the same way the index does


def chunk_path(cache_dir: Path, split: str, layer: int, index: int, sharded: bool) -> Path:
    """Where the rows of one chunk of one (split, layer) live."""
    name = f"{split}_L{layer}_c{index:0{CHUNK_DIGITS}d}.npy" if sharded else f"{split}_L{layer}.npy"
    return Path(cache_dir) / name


class LayerShards:
    """The rows of one (split, layer), memory-mapped chunk file by chunk file, opened on first use."""

    def __init__(self, cache_dir: Path, split: str, layer: int, rows: int, rows_per_chunk: int | None):
        self.cache_dir, self.split, self.layer = Path(cache_dir), split, layer
        self.rows = rows
        self.sharded = rows_per_chunk is not None
        self.rows_per_chunk = int(rows_per_chunk) if rows_per_chunk else max(1, rows)
        self.shards = max(1, -(-rows // self.rows_per_chunk))
        self._open: dict[int, np.ndarray] = {}
        self._dim = int(np.load(self.path(0), mmap_mode="r").shape[1])

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self._dim

    def path(self, index: int) -> Path:
        return chunk_path(self.cache_dir, self.split, self.layer, index, self.sharded)

    def shard(self, index: int) -> np.ndarray:
        if index not in self._open:
            self._open[index] = np.load(self.path(index), mmap_mode="r")
        return self._open[index]

    def take(self, rows: np.ndarray) -> np.ndarray:
        """Rows at the given global indices, any shape, in the order asked for. Reads each chunk's rows in order."""
        rows = np.asarray(rows)
        flat = rows.reshape(-1).astype(np.int64)
        index = np.minimum(flat // self.rows_per_chunk, self.shards - 1)
        offset = flat - index * self.rows_per_chunk
        out = np.empty((len(flat), self._dim), np.float16)
        for shard in np.unique(index):
            mine = np.nonzero(index == shard)[0]
            offsets = offset[mine]
            order = np.argsort(offsets)  # sequential reads inside a chunk file
            block = np.empty((len(mine), self._dim), np.float16)
            block[order] = np.take(self.shard(int(shard)), offsets[order], axis=0)
            out[mine] = block
        return out.reshape(*rows.shape, self._dim)


class StateCache:
    """One split of one cache directory. States are memory-mapped and normalized on read.

    `layers` picks which cached layers this object reads; normalization statistics always come from
    `stats_dir` (the dev cache by default, so train and dev states share one normalization).
    """

    def __init__(
        self, cache_dir: Path, split: str, layers: tuple[int, ...] = CACHED_LAYERS, stats_dir: Path | None = None
    ):
        cache_dir = Path(cache_dir)
        meta = np.load(cache_dir / f"{split}_meta.npz")
        self.answer_id: Int[np.ndarray, " rows"] = meta["seq"]
        self.top1: Int[np.ndarray, " rows"] = meta["top1"].astype(np.int64)
        self.layers = tuple(layers)
        layout = load_layout(cache_dir)
        rows_per_chunk = layout.get("rows_per_chunk")
        if rows_per_chunk is not None and rows_per_chunk <= 0:
            raise ValueError(f"{cache_dir}: layout.json has an invalid rows_per_chunk ({rows_per_chunk})")
        self.shards: dict[int, LayerShards] = {
            layer: LayerShards(cache_dir, split, layer, len(self.answer_id), rows_per_chunk) for layer in layers
        }
        stats_dir = Path(stats_dir) if stats_dir is not None else cache_dir
        self.stats: dict[int, LayerStats] = {layer: load_layer_stats(stats_dir, layer) for layer in layers}

    def __len__(self) -> int:
        return len(self.answer_id)

    def read(self, rows: np.ndarray, layer: int) -> Float[Tensor, "*rows dim"]:
        """Normalized states of `layer` at the given rows (any shape)."""
        buffer = self.shards[layer].take(rows)
        return self.stats[layer].normalize(torch.from_numpy(buffer)).view(*np.shape(rows), -1)

    def chunk_starts(self, length: int = CHUNK_LEN) -> Int[np.ndarray, " starts"]:
        """Rows s such that rows s .. s+length-1 lie inside one answer."""
        total = len(self)
        inside = np.zeros(total, bool)
        inside[: total - length + 1] = self.answer_id[: total - length + 1] == self.answer_id[length - 1 :]
        return np.nonzero(inside)[0]

    def chunk(self, starts: np.ndarray, length: int = CHUNK_LEN) -> Float[Tensor, "batch layer_pos dim"]:
        """States at rows s .. s+length-1 for every cached layer, layer-major: [layer 0 pos 0..7, layer 1 ...]."""
        rows = np.asarray(starts)[:, None] + np.arange(length)[None]
        per_layer = torch.stack([self.read(rows, layer) for layer in self.layers])
        return rearrange(per_layer, "layer batch pos dim -> batch (layer pos) dim")

    def context(
        self, starts: np.ndarray, positions: int, layers: tuple[int, ...]
    ) -> tuple[Float[Tensor, "batch layer_pos dim"], Bool[Tensor, "batch layer_pos"]]:
        """States at rows s-positions .. s-1 for `layers`, layer-major, zeroed where the row is outside s's answer.
        Also returns the in-answer mask, repeated per layer."""
        starts = np.asarray(starts)
        total = len(self)
        rows = starts[:, None] + np.arange(-positions, 0)[None]
        clipped = np.clip(rows, 0, total - 1)
        inside = torch.from_numpy((rows >= 0) & (self.answer_id[clipped] == self.answer_id[starts][:, None]))
        per_layer = [self.read(clipped, layer) * inside[:, :, None] for layer in layers]
        return torch.cat(per_layer, 1), inside.repeat(1, len(layers))


class MultiStateCache:
    """Several caches of the same split read as one. Rows are concatenated and answer ids are offset so answers
    from different caches stay distinct."""

    def __init__(self, parts: list[StateCache]):
        self.parts = parts
        self.layers = parts[0].layers
        self.stats = parts[0].stats
        self.row_offset = np.cumsum([0] + [len(part) for part in parts])
        answer_offset = np.cumsum([0] + [int(part.answer_id.max()) + 1 for part in parts])
        self.answer_id = np.concatenate(
            [part.answer_id + off for part, off in zip(parts, answer_offset[:-1], strict=True)]
        )
        self.top1 = np.concatenate([part.top1 for part in parts])

    def __len__(self) -> int:
        return int(self.row_offset[-1])

    def chunk_starts(self, length: int = CHUNK_LEN) -> np.ndarray:
        return np.concatenate(
            [part.chunk_starts(length) + off for part, off in zip(self.parts, self.row_offset[:-1], strict=True)]
        )

    def _gather(self, starts: np.ndarray, read) -> tuple[Tensor, ...]:
        """Run `read(part, local_starts)` on each part that owns some of `starts` and scatter the results back."""
        starts = np.asarray(starts)
        outputs = None
        for index, part in enumerate(self.parts):
            mine = (starts >= self.row_offset[index]) & (starts < self.row_offset[index + 1])
            if not mine.any():
                continue
            values = read(part, starts[mine] - self.row_offset[index])
            if outputs is None:
                outputs = tuple(torch.zeros((len(starts), *value.shape[1:]), dtype=value.dtype) for value in values)
            for out, value in zip(outputs, values, strict=True):
                out[torch.from_numpy(mine)] = value
        return outputs

    def chunk(self, starts: np.ndarray, length: int = CHUNK_LEN) -> Tensor:
        return self._gather(starts, lambda part, local: (part.chunk(local, length),))[0]

    def context(self, starts: np.ndarray, positions: int, layers: tuple[int, ...]) -> tuple[Tensor, Tensor]:
        return self._gather(starts, lambda part, local: part.context(local, positions, layers))
