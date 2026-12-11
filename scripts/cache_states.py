"""Cache Qwen3-8B (4-bit NF4) hidden states at every layer, so layer selection is a free choice later.

For each answer position p whose state predicts token p+1 (from the last prompt position to the second-last response
token) this stores the hidden state after each layer in `--layers` as an fp16 row:

    data/<name>/<split>_L<layer>_c<chunk>.npy   (rows_per_chunk, 4096) fp16, one file per chunk
    data/<name>/layout.json            {"rows_per_chunk", "state_dim", "layers"}; the reader chunks the same way
    data/<name>/<split>_meta.npz       seq, next, top1, margin per row
    data/<name>/stats_L<layer>.pt      mean, std, max |x| over the train split
    data/<name>/lm_head.pt             the target's LM-head weight, bf16

The default is every layer (0 .. 36). Caching a hand-picked subset would decide the layer-selection experiment
before it runs: the point is for the autoencoder's gate to choose, and `--use-layers` on the same cache is how a
fixed-subset arm (the 18/24/30/36 baseline, or whatever the gate keeps) is trained afterwards. One all-layer cache
therefore serves every arm, including the published autoencoder, which reads 18/24/30/36 from it.

Index 36 is the final norm output, the state the LM head reads. It is always cached: the autoencoder's decoder
target and everything scored against the target's own top-1 go through that row.

Two things keep the GPU busy instead of one CPU core. Answers are grouped into padded batches (`--batch` sequences,
at most `--tokens` padded tokens - the LM-head logits, not the states, set the VRAM ceiling), and everything on the
host side runs on a pool of `--threads` workers: the fp16 cast, the D2H copy, the memmap write and the float64
statistics reduction. Two batches of layers deep, the writes of one forward pass overlap the next forward pass. The
cast happens on the GPU; converting to float32 on the host was what pegged a core.

Every layer is written as fixed-size chunk files (`--rows-per-chunk`, default 65,536 rows = 512 MB per file at
4,096 dims), so no single file has to be as large as a split: a 37-layer train split is ~155 GB across
8 chunks x 37 layers. Chunk files are created when a write first reaches them, never pre-allocated.

Cost: about 4.2 GB per layer for the 512k train positions, so all 37 layers is about 155 GB and a stride-2 subset
(19 layers) is about 80 GB. Keep caches on the scratch filesystem (GISTER_ROOT), never in the repo. `--smoke` runs
two answers per split into <name>_smoke.

An interrupted run resumes: the train split is checkpointed every 25 batches (row count, partial statistics and the
metadata written so far), and a re-run continues from the last checkpoint as long as the settings and corpus are
unchanged. `--no-resume` starts over.

Run:    python scripts/cache_states.py --name cache                 # every layer, ~155 GB
        python scripts/cache_states.py --name cache --layers 0:36:2 # half the layers, ~80 GB, for a quick pass
        python scripts/cache_states.py --smoke                      # 2 answers/split, ~2 min, into cache_smoke
Output: data/<name>/..., results/<name>_cache.json
"""

import dataclasses
import hashlib
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from gister.config import git_state, option, parse_config
from gister.data.cache import LAYOUT_FILE, chunk_path, parse_layer_spec
from gister.data.tokens import load_token_items
from gister.paths import DATA, RESULTS, ensure_output_dirs
from gister.target import FINAL_LAYER
from gister.target_model import load_target

DEV_SPLITS = ("dev_math", "dev_code", "dev_chat")
TRAIN_ITEMS = ("q3_train", "q3_train_more")
LOG_EVERY = 25
PROGRESS_EVERY = 25
LOGIT_CHUNK = 128
HEAD_CHECK = 4  # positions used for the one-time check that hidden_states[36] is what the LM head reads


@dataclass(frozen=True)
class CacheConfig:
    """Cache the target's hidden states at every candidate layer."""

    name: str = option("cache", "cache directory under data/ (never in the repo)")
    layers: str = option(
        "all",
        "layers to cache: 'all' (default, 0..36), an 'a:b:s' range, or a comma list; 36 is always included",
    )
    long: bool = option(False, "use the answers continued to 1,024 tokens (*_long)")
    smoke: bool = option(False, "two answers per split, into <name>_smoke, for a first end-to-end check")
    batch: int = option(8, "answers per forward pass")
    tokens: int = option(
        4096, "padded tokens per forward pass; the LM-head logits (tokens x 151,936) are what limits VRAM"
    )
    threads: int = option(
        min(8, os.cpu_count() or 4), "workers doing the fp16 cast, copy, memmap write and statistics reduction"
    )
    resume: bool = option(True, "resume the train split from its last checkpointed batch instead of starting over")
    rows_per_chunk: int = option(
        65536, "rows per chunk file; 65,536 rows is 512 MB per layer file at 4,096 dims"
    )


def parse_layers(spec: str) -> tuple[int, ...]:
    """'all', '0:36:2' or '18,24,30,36'; the final normed state is always included."""
    return parse_layer_spec(spec)


def splits(config: CacheConfig) -> dict[str, list[dict]]:
    suffix = "_long" if config.long else ""
    items: dict[str, list[dict]] = {}
    for split in DEV_SPLITS:
        loaded = load_token_items(f"q3_{split}_40{suffix}")
        if loaded:
            items[split] = loaded
    items["train"] = sum(((load_token_items(f"{name}{suffix}") or []) for name in TRAIN_ITEMS), start=[])
    missing = [name for name, value in items.items() if not value]
    if missing:
        raise SystemExit(f"no tokenized answers for {missing}; run scripts/download_data.py first")
    if config.smoke:
        items = {split: value[:2] for split, value in items.items()}
    return items


def make_batches(lengths: list[int], tokens: int, batch: int) -> list[list[int]]:
    """Group answer indices into batches of at most `batch` answers and `tokens` padded tokens.

    Longest first, so each batch holds similar lengths and wastes little on padding. Every index appears exactly
    once and the order is deterministic, which keeps the cached row order reproducible.
    """
    order = sorted(range(len(lengths)), key=lambda index: lengths[index], reverse=True)
    batches, current, longest = [], [], 0
    for index in order:
        if current and (len(current) + 1 > batch or (len(current) + 1) * max(longest, lengths[index]) > tokens):
            batches.append(current)
            current, longest = [], 0
        current.append(index)
        longest = max(longest, lengths[index])
    if current:
        batches.append(current)
    return batches


def padded_ids(seqs: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-padded token ids and attention mask for a batch, as CPU tensors.

    Right padding keeps every real token at its correct position, so the causal forward pass is unaffected and each
    answer's rows can be sliced out by index.
    """
    longest = max(len(item["prompt"]) + len(item["resp"]) for item in seqs)
    ids = torch.zeros(len(seqs), longest, dtype=torch.long)
    mask = torch.zeros(len(seqs), longest, dtype=torch.long)
    for row, item in enumerate(seqs):
        tokens = item["prompt"] + item["resp"]
        ids[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        mask[row, : len(tokens)] = 1
    return ids, mask


def piece_ranges(row: int, count: int, rows_per_chunk: int) -> list[tuple[int, int, int, int]]:
    """Split global rows [row, row+count) by chunk file: [(chunk, first row in the file, from, to)].

    `from` and `to` index the batch's own (count, dim) array, so a write that crosses a chunk boundary becomes two
    writes into two files without copying rows twice.
    """
    pieces, first = [], 0
    while first < count:
        absolute = row + first
        index = absolute // rows_per_chunk
        local = absolute - index * rows_per_chunk
        take = min(count - first, rows_per_chunk - local)
        pieces.append((index, local, first, first + take))
        first += take
    return pieces


class ShardWriter:
    """The chunk files of one (split, layer): opened on the first write that reaches them."""

    def __init__(self, out: Path, split: str, layer: int, total_rows: int, rows_per_chunk: int, state_dim: int):
        self.out, self.split, self.layer = Path(out), split, layer
        self.total_rows, self.rows_per_chunk, self.state_dim = total_rows, rows_per_chunk, state_dim
        self.shards = max(1, -(-total_rows // rows_per_chunk))
        self.open: dict[int, np.ndarray] = {}

    def file(self, index: int) -> Path:
        return chunk_path(self.out, self.split, self.layer, index, sharded=True)

    def shard(self, index: int) -> np.ndarray:
        """The memory map for chunk `index`, created now if this is the first write that needs it."""
        if index not in self.open:
            rows = min(self.rows_per_chunk, self.total_rows - index * self.rows_per_chunk)
            path = self.file(index)
            existing = path.exists() and np.load(path, mmap_mode="r").shape == (rows, self.state_dim)
            self.open[index] = np.lib.format.open_memmap(
                path, "r+" if existing else "w+", np.float16, (rows, self.state_dim)
            )
        return self.open[index]

    def delete(self) -> None:
        """Remove every chunk file this writer owns, so a fresh run cannot mix with an older one."""
        for path in self.out.glob(f"{self.split}_L{self.layer}_c*.npy"):
            path.unlink(missing_ok=True)
        (self.out / f"{self.split}_L{self.layer}.npy").unlink(missing_ok=True)  # pre-sharding layout

    def flush(self) -> None:
        for array in self.open.values():
            array.flush()


def write_layer(
    layer: int, destination, row: int, values: torch.Tensor, reduce: bool
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray] | tuple[int, int]:
    """Worker body for one (layer, batch): cast to fp16, write the rows, optionally reduce statistics.

    Runs in a pool thread. Each call writes a disjoint row range of one layer's file, so concurrent calls never
    touch the same bytes; the fp16 cast happens on the GPU and only fp16 crosses PCIe.
    """
    block = values.to("cpu", torch.float16).numpy()
    destination[row : row + len(block)] = block
    if not reduce:
        return layer, len(block)
    total = np.einsum("ij->j", block, dtype=np.float64)
    total_sq = np.einsum("ij,ij->j", block, block, dtype=np.float64)
    return layer, len(block), total, total_sq, np.abs(block).max(0).astype(np.float32)


def drain(pending: list[Future], stats: dict[int, list[np.ndarray]] | None) -> list[Future]:
    """Wait for one finished write, fold its statistics in, return the writes still running."""
    done, not_done = wait(pending, return_when=FIRST_COMPLETED)
    for future in done:
        result = future.result()
        if stats is None or len(result) == 2:
            continue
        layer, _, total, total_sq, peak = result
        stats[layer][0] += total
        stats[layer][1] += total_sq
        stats[layer][2] = np.maximum(stats[layer][2], peak)
    return list(not_done)


def forward_batch(
    target, layers, stores, rows_per_chunk, meta, row, stats, pending, pool, depth, seqs, answer_ids, checked
) -> int:
    """One forward pass over a batch, then the threaded write of every layer. Returns the rows written.

    `pending` is owned by the caller and carries unfinished writes across batches, so a forward pass overlaps the
    previous batch's host work while never holding more than `depth` batches of states in GPU memory.
    """
    counts = np.array([len(item["resp"]) for item in seqs])
    starts = np.array([len(item["prompt"]) - 1 for item in seqs])
    ids, mask = padded_ids(seqs)
    with torch.no_grad():
        output = target(ids.cuda(), attention_mask=mask.cuda(), output_hidden_states=True)
    hidden, logits = output.hidden_states, output.logits
    batch_index = torch.as_tensor(np.repeat(np.arange(len(seqs)), counts), device="cuda")
    position_index = torch.as_tensor(
        np.concatenate([start + np.arange(count) for start, count in zip(starts, counts, strict=True)]),
        device="cuda",
    )

    if not checked[0]:
        # Compare the way the model computes: bf16 matmul, relative tolerance. An fp32 matmul differs from the
        # model's bf16 accumulation by ~1% of the logit scale even when the row is the right one.
        probes = position_index[:HEAD_CHECK]
        rows = hidden[FINAL_LAYER][batch_index[:HEAD_CHECK], probes].to(torch.bfloat16)
        expected = (rows @ target.lm_head.weight.to(torch.bfloat16).T).float()
        found = logits[batch_index[:HEAD_CHECK], probes].float()
        relative = (expected - found).abs().max() / found.abs().max().clamp_min(1.0)
        agree = bool((expected.argmax(-1) == found.argmax(-1)).all())
        if relative > 0.02 or not agree:
            raise SystemExit(
                f"hidden_states[{FINAL_LAYER}] is not the head input "
                f"(relative error {relative:.4f}, top-1 agreement {agree})"
            )
        checked[0] = True

    offset = 0
    for index, (start, count) in enumerate(zip(starts, counts, strict=True)):
        meta["seq"][row + offset : row + offset + count] = answer_ids[index]
        meta["next"][row + offset : row + offset + count] = ids[index, start + 1 : start + 1 + count].numpy()
        for first in range(0, count, LOGIT_CHUNK):  # (positions x 151,936) never sits in memory in float32
            chunk = logits[index, start + first : start + min(first + LOGIT_CHUNK, count)].float()
            top = chunk.topk(2, -1)
            meta["top1"][row + offset + first : row + offset + first + len(chunk)] = top.indices[:, 0].cpu().numpy()
            meta["margin"][row + offset + first : row + offset + first + len(chunk)] = (
                (top.values[:, 0] - top.values[:, 1]).cpu().numpy()
            )
        offset += count

    written = int(counts.sum())
    for layer in layers:
        values = hidden[layer][batch_index, position_index]
        for shard, local, first, last in piece_ranges(row, written, rows_per_chunk):
            destination = stores[layer].shard(shard)
            pending.append(pool.submit(write_layer, layer, destination, local, values[first:last], stats is not None))
            while len(pending) >= depth:  # bounded: at most `depth` batches of states in flight on the GPU
                pending[:] = drain(pending, stats)
    return written


def fingerprint(name: str, layers, state_dim: int, total_rows: int, lengths: list[int], config) -> str:
    """Identifies a cache build, so a checkpoint from different settings is never resumed into."""
    payload = json.dumps(
        {
            "name": name,
            "layers": list(layers),
            "state_dim": state_dim,
            "rows": total_rows,
            "lengths": hashlib.sha1(repr(lengths).encode()).hexdigest(),
            "tokens": config.tokens,
            "batch": config.batch,
            "rows_per_chunk": config.rows_per_chunk,
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def save_checkpoint(out, name: str, layers, stamp, batches, row, stats, meta) -> None:
    """Record progress after a batch boundary: row count, partial statistics and the metadata written so far.

    The JSON is replaced atomically, so a kill during the write cannot leave a half-written checkpoint. The `.npz`
    is small (a few MB): per-layer float64 statistics plus the metadata slice for the rows already on disk.
    """
    payload = {
        "seq": meta["seq"][:row],
        "next": meta["next"][:row],
        "top1": meta["top1"][:row],
        "margin": meta["margin"][:row],
    }
    if stats is not None:
        for layer, (total, total_sq, peak) in stats.items():
            payload[f"sum_{layer}"] = total.copy()
            payload[f"sq_{layer}"] = total_sq.copy()
            payload[f"max_{layer}"] = peak.copy()
    np.savez(out / f"{name}_checkpoint.npz", **payload)
    path = out / f"{name}_progress.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"fingerprint": stamp, "batches": batches, "rows": row}))
    os.replace(temporary, path)


def load_checkpoint(out, name: str, stamp: str, layers, total_rows: int, state_dim: int, config, stats, meta):
    """(batches done, rows done) from a matching checkpoint, or (0, 0) to start over."""
    path, checkpoint = out / f"{name}_progress.json", out / f"{name}_checkpoint.npz"
    if not path.exists() or not checkpoint.exists():
        return 0, 0
    saved = json.loads(path.read_text())
    if saved.get("fingerprint") != stamp:
        print(f"  {name}: existing rows were cached with different settings, starting over", flush=True)
        return 0, 0
    rows_per_chunk = config.rows_per_chunk
    for layer in layers:
        file = chunk_path(out, name, layer, 0, sharded=True)
        expected = (min(rows_per_chunk, total_rows), state_dim)
        if not file.exists() or np.load(file, mmap_mode="r").shape != expected:
            print(f"  {name}: {file.name} is missing or the wrong shape, starting over", flush=True)
            return 0, 0
    arrays = np.load(checkpoint)
    for key in meta:
        meta[key][: int(saved["rows"])] = arrays[key]
    for layer, (total, total_sq, peak) in stats.items():
        total[:] = arrays[f"sum_{layer}"]
        total_sq[:] = arrays[f"sq_{layer}"]
        peak[:] = arrays[f"max_{layer}"]
    return int(saved["batches"]), int(saved["rows"])


def cache_split(target, name, items, layers, out, state_dim, config, progress_every: int = PROGRESS_EVERY) -> dict:
    """Cache one split. Returns per-dimension statistics when the split is train, else {}.

    The train split is checkpointed every `progress_every` batches, so an interrupted run continues where it
    stopped instead of rewriting 155 GB. A checkpoint only resumes into the same settings and corpus (see
    `fingerprint`); otherwise the split starts over. Dev splits are small and always start over.
    """
    total_rows = sum(len(item["resp"]) for item in items)
    meta = {
        key: np.zeros(total_rows, dtype)
        for key, dtype in (("seq", np.int32), ("next", np.int32), ("top1", np.int32), ("margin", np.float32))
    }
    reduce = name == "train"
    stats = (
        {
            layer: [np.zeros(state_dim, np.float64), np.zeros(state_dim, np.float64), np.zeros(state_dim, np.float32)]
            for layer in layers
        }
        if reduce
        else None
    )
    lengths = [len(item["prompt"]) + len(item["resp"]) for item in items]
    batches = make_batches(lengths, config.tokens, config.batch)
    print(
        f"  {name}: {len(items)} answers, {total_rows} rows, {len(batches)} forward passes of up to {config.batch} "
        f"answers / {config.tokens} tokens",
        flush=True,
    )
    stamp = fingerprint(name, layers, state_dim, total_rows, lengths, config)
    done, row = (0, 0)
    if reduce and config.resume:
        done, row = load_checkpoint(out, name, stamp, layers, total_rows, state_dim, config, stats, meta)
        if done:
            print(f"  {name}: resuming after batch {done}/{len(batches)} ({row}/{total_rows} rows)", flush=True)
    elif reduce:
        for sidecar in (out / f"{name}_progress.json", out / f"{name}_checkpoint.npz"):
            sidecar.unlink(missing_ok=True)
    rows_per_chunk = config.rows_per_chunk
    stores = {layer: ShardWriter(out, name, layer, total_rows, rows_per_chunk, state_dim) for layer in layers}
    if not done:
        for store in stores.values():
            store.delete()
    checked, started, start_row = [False], time.time(), row
    pending: list[Future] = []
    pool = ThreadPoolExecutor(max_workers=config.threads)
    try:
        for number in range(done, len(batches)):
            batch = batches[number]
            row += forward_batch(
                target,
                layers,
                stores,
                rows_per_chunk,
                meta,
                row,
                stats,
                pending,
                pool,
                2 * config.threads,
                [items[index] for index in batch],
                np.array(batch, dtype=np.int32),
                checked,
            )
            if reduce and (number + 1) % progress_every == 0:
                while pending:  # a checkpoint must describe finished rows only
                    pending[:] = drain(pending, stats)
                for store in stores.values():
                    store.flush()
                save_checkpoint(out, name, layers, stamp, number + 1, row, stats, meta)
            if number % LOG_EVERY == 0 or number == len(batches) - 1:
                minutes = (time.time() - started) / 60
                rate = (row - start_row) / max(minutes, 1e-9)
                print(
                    f"  {name} {number + 1}/{len(batches)} batches, {row}/{total_rows} rows, "
                    f"{minutes:.1f} min, {rate / 1e3:.0f}k rows/min",
                    flush=True,
                )
        while pending:  # let the last writes finish before the statistics are read
            pending[:] = drain(pending, stats)
    finally:
        pool.shutdown(wait=True)
    for store in stores.values():
        store.flush()
    np.savez(out / f"{name}_meta.npz", **meta)
    if not reduce:
        return {}
    return {
        layer: {
            "mean": stats[layer][0] / total_rows,
            "std": np.sqrt(np.maximum(stats[layer][1] / total_rows - (stats[layer][0] / total_rows) ** 2, 0.0)),
            "maxabs": stats[layer][2],
        }
        for layer in layers
    }


def main(config: CacheConfig) -> None:
    if config.rows_per_chunk <= 0:
        raise SystemExit(f"--rows-per-chunk must be positive, got {config.rows_per_chunk}")
    layers = parse_layers(config.layers)
    out = DATA / (config.name + ("_smoke" if config.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    target = load_target()
    state_dim = target.lm_head.weight.shape[1]
    torch.save(target.lm_head.weight.detach().to(torch.bfloat16).cpu(), out / "lm_head.pt")
    layout = {"format": 2, "rows_per_chunk": config.rows_per_chunk, "state_dim": state_dim, "layers": list(layers)}
    (out / LAYOUT_FILE).write_text(json.dumps(layout, indent=1))
    print(
        f"layers {len(layers)}  state_dim {state_dim}  threads {config.threads}  "
        f"rows/chunk {config.rows_per_chunk}  output {out}",
        flush=True,
    )
    stats, size = {}, 0
    for name, items in splits(config).items():
        statistics = cache_split(target, name, items, layers, out, state_dim, config)
        if name == "train":
            stats = statistics
            size = sum(len(item["resp"]) for item in items)
    for layer, values in stats.items():
        torch.save({key: torch.from_numpy(value) for key, value in values.items()}, out / f"stats_L{layer}.pt")
    for sidecar in (out / "train_progress.json", out / "train_checkpoint.npz"):
        sidecar.unlink(missing_ok=True)  # the split is complete; nothing left to resume
    report = {
        "config": dataclasses.asdict(config),
        "git": git_state(),
        "layers": list(layers),
        "train_rows": size,
        "bytes": size * state_dim * 2 * len(layers),
        "output": str(out),
    }
    ensure_output_dirs()
    with open(RESULTS / f"{config.name}{'_smoke' if config.smoke else ''}_cache.json", "w") as f:
        json.dump(report, f, indent=1)
    print(f"=== cached {size} train rows x {len(layers)} layers ({report['bytes'] / 1e9:.0f} GB) in {out}", flush=True)


if __name__ == "__main__":
    main(parse_config(CacheConfig))
