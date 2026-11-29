"""Stage 2 of the chunk drafter: predict the next chunk from the current one, then score drafts offline.

At drafting time the verified chunk (rows s .. s+7) is known. The predictor outputs the stage-1 latent of the next
chunk (rows s+8 .. s+15); the frozen stage-1 decoder and the LM head turn it into 8 draft tokens, scored against
the target's own top-1 tokens at those rows. With --direct there is no latent: the predictor outputs the 8
normalized final-layer states and the head reads them directly (token loss only).

Modes: det regresses the next latent. flow learns a rectified flow from noise to it, conditioned on the inputs,
sampled with --flow_steps Euler steps.

Dev scoring (non-overlapping rounds, spacing 16): accepted tokens per round, at most 9, for
    pred    the predictor's output
    oracle  the stage-1 latent of the true next chunk (the ceiling of this design)
    copy    the current chunk's latent reused (a trivial floor)

Run:    python scripts/train_stage2.py --stage1 gist_hf_z2048 --direct --chunk_states --steps 10000 \
            --train_caches cache_pb --seed 1
Output: results/<name>.json, ckpt/<name>.pt   (name = "stage2" + the flags that differ from the defaults)
"""

import dataclasses
import json
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from gister.checkpoints import is_legacy, load_checkpoint, load_weights, save_checkpoint
from gister.config import git_state, option, parse_config, run_name
from gister.data import LatentStore, MultiStateCache, StateCache, chunk_pairs, nonoverlapping
from gister.data.latents import latent_path, load_or_encode
from gister.head import LMHead
from gister.metrics import accepted_per_round
from gister.models import NextChunkPredictor
from gister.models.stage1 import FrozenStage1, load_stage1
from gister.nn import flow_time_shift, warmup_cosine
from gister.paths import DATA, RESULTS, ensure_output_dirs

DEV_SPLITS = ("dev_math", "dev_code", "dev_chat")
LATENT_STATS_SAMPLE = 50_000
LOG_EVERY = 500
EVAL_BATCH = 128
BEST_OF_BATCH = 32


@dataclass(frozen=True)
class Stage2Config:
    """Stage 2: predict the next chunk's stage-1 latent (or its head inputs) from the current chunk."""

    name: str = option("", "run name (default: the prefix plus the flags that differ from the defaults)")
    stage1: str = option("z2048_full", "stage-1 autoencoder, ckpt/ae_<name>.pt")
    mode: Literal["det", "flow"] = option("det", "det: regress the next latent; flow: rectified flow to it")
    direct: bool = option(False, "no latent: predict the next 8 normalized head inputs (token loss only)")
    chunk_states: bool = option(False, "also read the verified chunk's target states at every cached layer")
    context_positions: int = option(0, "also read the states of this many positions before the chunk")
    context_layers: str = option("30,36", "cached layers read at the context positions")
    context_mode: Literal["tokens", "kv"] = option(
        "tokens",
        "tokens: context rows join the input sequence; kv: every layer attends to them as keys and values (DFlash)",
    )
    history: int = option(1, "number of past chunk latents read")
    width: int = option(512, "model width")
    depth: int = option(6, "transformer layers")
    steps: int = option(20000, "optimizer steps")
    batch: int = option(128, "rounds per step")
    lr: float = option(3e-4, "peak learning rate")
    optimizer: Literal["adamw", "adam8", "adafactor"] = option("adamw", "adam8 = bitsandbytes 8-bit AdamW")
    latent_loss_weight: float = option(1.0, "weight of the latent MSE (0 = token loss only)")
    token_loss_weight: float = option(1.0, "weight of the NLL of the target's next 8 tokens")
    flow_steps: int = option(8, "flow: Euler steps when sampling")
    flow_time_shift: float = option(1.0, "flow: >1 spends more steps near noise (about 3 for 2,048 dims)")
    best_of: str = option("", "flow eval: comma list of K; also report the best of K sampled drafts")
    train_caches: str = option("", "comma list of caches under data/ for training (default: the stage-1 cache)")
    seed: int = option(0, "seeds initialization, batch order and noise")
    init: str = option("", "start from ckpt/<name>.pt; tensors whose shape changed start fresh")
    eval_only: bool = option(False, "no training; evaluate --init")
    bf16_weights: bool = option(False, "keep the predictor's weights in bf16")
    checkpointing: bool = option(False, "recompute activations in the backward pass to save memory")
    probe_steps: int = option(0, "memory probe: stop after this many steps and report peak memory")
    smoke: bool = option(False, "30 steps on 4,000 chunks per split, nothing written to data/")


@dataclass
class Split:
    cache: StateCache | MultiStateCache
    latents: LatentStore
    is_chunk_start: np.ndarray
    pairs: np.ndarray  # rows s with chunk s and chunk s+8 both valid, in one answer


class Stage1Codec:
    """Encoding chunks to latents and decoding latents to LM-head inputs with the frozen stage-1 model."""

    def __init__(self, stage1: FrozenStage1, head: LMHead):
        self.stage1, self.head = stage1, head

    def encode(self, cells: Tensor) -> Tensor:
        model, rows = self.stage1.model, self.stage1.final_rows
        head_rows = None
        if model.head_feature_in is not None:
            final = rearrange(cells[:, rows], "batch pos dim -> (batch pos) dim")
            tokens = self.head.log_probs_of_input(self.head.to_input(final)).argmax(-1)
            head_rows = rearrange(
                self.head.token_rows(tokens), "(batch pos) dim -> batch pos dim", batch=len(cells)
            ).float()
        with torch.autocast("cuda", torch.bfloat16):
            return model.encode(cells, head_rows)[0].float()

    def decode_to_head_input(self, latent: Tensor) -> Tensor:
        with torch.autocast("cuda", torch.bfloat16):
            return self.head.to_input(self.stage1.model.decode(latent).float()[:, self.stage1.final_rows])


def load_split(
    split: str, cache_names: list[str | None], stage1: FrozenStage1, codec: Stage1Codec, device: str, smoke: bool
) -> Split:
    parts = []
    for cache_name in cache_names:
        cache_dir = DATA / cache_name if cache_name else stage1.cache_dir
        cache = StateCache(cache_dir, split, stage1.layers, stats_dir=stage1.cache_dir)
        starts = cache.chunk_starts(stage1.chunk_len)
        if smoke:
            starts = starts[:4000]
        model = stage1.model

        def encode_batch(batch: np.ndarray, cache: StateCache = cache) -> Tensor:
            return codec.encode(cache.chunk(batch, stage1.chunk_len).to(device))

        latents = load_or_encode(
            latent_path(stage1.name, split, cache_name),
            len(cache),
            (model.latent_tokens, model.latent_dim),
            starts,
            encode_batch,
            in_memory=smoke,
        )
        parts.append((cache, latents, starts))
    if len(parts) == 1:
        cache, latents, starts = parts[0]
        store = LatentStore([latents])
    else:
        cache = MultiStateCache([part[0] for part in parts])
        store = LatentStore([part[1] for part in parts])
        offsets = cache.row_offset[:-1]
        starts = np.concatenate([part[2] + offset for part, offset in zip(parts, offsets, strict=True)])
    is_chunk_start = np.zeros(len(cache), bool)
    is_chunk_start[starts] = True
    return Split(cache, store, is_chunk_start, chunk_pairs(cache.answer_id, starts, stage1.chunk_len))


class Stage2Inputs:
    """Builds the predictor's inputs for a batch of round starts."""

    def __init__(self, config: Stage2Config, chunk_len: int, latent_mean: Tensor, latent_std: Tensor, device: str):
        self.config, self.chunk_len, self.device = config, chunk_len, device
        self.latent_mean, self.latent_std = latent_mean, latent_std
        self.context_layers = tuple(int(layer) for layer in config.context_layers.split(","))

    def history(self, split: Split, starts: np.ndarray) -> Tensor:
        """Normalized latents of the last `history` chunks, oldest first, zero where outside the answer."""
        rows = starts[:, None] - self.chunk_len * np.arange(self.config.history - 1, -1, -1)[None]
        clipped = np.clip(rows, 0, None)
        answer = split.cache.answer_id
        inside = (rows >= 0) & split.is_chunk_start[clipped] & (answer[clipped] == answer[starts][:, None])
        latents = (split.latents[clipped].float().to(self.device) - self.latent_mean) / self.latent_std
        latents = latents * torch.from_numpy(inside).to(self.device)[:, :, None, None]
        return rearrange(latents, "batch hist tokens dim -> batch (hist tokens) dim")

    def states(self, split: Split, starts: np.ndarray) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        """(chunk tokens, kv context, kv context padding). In tokens mode the context rows follow the chunk rows."""
        if not self.config.chunk_states:
            return None, None, None
        chunk = split.cache.chunk(starts, self.chunk_len)
        if not self.config.context_positions:
            return chunk.to(self.device), None, None
        context, inside = split.cache.context(starts, self.config.context_positions, self.context_layers)
        if self.config.context_mode == "tokens":
            return torch.cat([chunk, context], 1).to(self.device), None, None
        return chunk.to(self.device), context.to(self.device), (~inside).to(self.device)

    def next_latent(self, split: Split, starts: np.ndarray) -> Tensor:
        return (split.latents[starts + self.chunk_len].float().to(self.device) - self.latent_mean) / self.latent_std

    def labels(self, split: Split, starts: np.ndarray) -> Tensor:
        rows = (starts + self.chunk_len)[:, None] + np.arange(self.chunk_len)[None]
        return torch.from_numpy(split.cache.top1[rows])


def build_predictor(config: Stage2Config, stage1: FrozenStage1, state_dim: int) -> NextChunkPredictor:
    chunk_len, model = stage1.chunk_len, stage1.model
    context_rows = len(config.context_layers.split(",")) * config.context_positions if config.chunk_states else 0
    chunk_rows = len(stage1.layers) * chunk_len if config.chunk_states else 0
    if config.context_mode == "tokens":
        chunk_rows, context_rows = chunk_rows + context_rows, 0
    return NextChunkPredictor(
        latent_tokens=model.latent_tokens,
        latent_dim=model.latent_dim,
        width=config.width,
        depth=config.depth,
        history=config.history,
        chunk_rows=chunk_rows,
        state_dim=state_dim,
        direct_outputs=chunk_len if config.direct else 0,
        context_rows=context_rows,
        checkpointing=config.checkpointing,
    )


def make_optimizer(config: Stage2Config, params) -> torch.optim.Optimizer:
    if config.optimizer == "adam8":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(params, lr=config.lr, weight_decay=0.01)
    if config.optimizer == "adafactor":
        return torch.optim.Adafactor(params, lr=config.lr, weight_decay=0.01)
    return torch.optim.AdamW(params, lr=config.lr, weight_decay=0.01)


def main(config: Stage2Config) -> None:
    assert not (config.direct and config.mode != "det"), "--direct is a deterministic ablation"
    assert not (config.context_positions and not config.chunk_states), "--context_positions needs --chunk_states"
    if config.eval_only:
        assert config.init, "--eval_only evaluates --init"
        config = dataclasses.replace(config, steps=0)
    if config.smoke:
        config = dataclasses.replace(config, steps=30, batch=16)
    device = "cuda"
    ensure_output_dirs()
    name = run_name("stage2-eval" if config.eval_only else "stage2", config)
    started = time.time()

    stage1 = load_stage1(config.stage1, device)
    head = LMHead.load(stage1.cache_dir, device)
    codec = Stage1Codec(stage1, head)
    chunk_len = stage1.chunk_len
    train_caches = config.train_caches.split(",") if config.train_caches else [None]
    splits = {}
    for split in ("train", *DEV_SPLITS):
        splits[split] = load_split(
            split, train_caches if split == "train" else [None], stage1, codec, device, config.smoke
        )
        print(
            split,
            "chunks",
            int(splits[split].is_chunk_start.sum()),
            "pairs",
            len(splits[split].pairs),
            f"{(time.time() - started) / 60:.1f} min",
            flush=True,
        )
    train = splits["train"]
    sample = np.random.default_rng(1).choice(train.pairs, min(LATENT_STATS_SAMPLE, len(train.pairs)), replace=False)
    sampled = train.latents[sample].float()
    latent_mean, latent_std = sampled.mean(0).to(device), sampled.std(0).clamp_min(1e-4).to(device)
    inputs = Stage2Inputs(config, chunk_len, latent_mean, latent_std, device)

    torch.manual_seed(config.seed)  # right before the init, as in the legacy script
    predictor = build_predictor(config, stage1, head.dim).to(device)
    if config.init:
        checkpoint = load_checkpoint(config.init)
        missing, skipped = load_weights(predictor, checkpoint["model"], legacy=is_legacy(checkpoint), strict=False)
        print(f"init from {config.init}: fresh {missing}, shape changed {skipped}", flush=True)
    if config.bf16_weights:
        predictor = predictor.to(torch.bfloat16)
    optimizer = make_optimizer(config, predictor.parameters())
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: warmup_cosine(step, config.steps))
    print(f"{name}: predictor {sum(parameter.numel() for parameter in predictor.parameters()) / 1e6:.1f}M", flush=True)

    def to_head_input(output: Tensor) -> Tensor:
        if config.direct:
            return head.to_input(output)
        return codec.decode_to_head_input(output * latent_std + latent_mean)

    def predict(history: Tensor, states, generator: torch.Generator | None = None) -> Tensor:
        """Normalized next latent (a sample in flow mode), or the normalized head inputs with --direct."""
        chunk, context, padding = states
        shape = (len(history), predictor.outputs, stage1.model.latent_dim)
        chunk = chunk.float() if chunk is not None else None
        if config.mode == "det":
            zeros = torch.zeros(shape, device=device)
            return predictor(history, zeros, torch.zeros(len(history), device=device), chunk, context, padding)
        x = torch.randn(shape, device=device, generator=generator)
        times = flow_time_shift(torch.linspace(0, 1, config.flow_steps + 1, device=device), config.flow_time_shift)
        for i in range(config.flow_steps):
            velocity = predictor(history, x, times[i].expand(len(history)), chunk, context, padding)
            x = x + velocity * (times[i + 1] - times[i])
        return x

    train_log = []
    rng = np.random.default_rng(config.seed)
    predictor.train()
    for step in range(config.steps):
        starts = rng.choice(train.pairs, config.batch)
        history = inputs.history(train, starts)
        chunk, context, padding = inputs.states(train, starts)
        target = inputs.next_latent(train, starts)
        labels = inputs.labels(train, starts).to(device)
        with torch.autocast("cuda", torch.bfloat16):
            if config.mode == "det":
                zeros = torch.zeros(config.batch, predictor.outputs, stage1.model.latent_dim, device=device)
                prediction = predictor(
                    history, zeros, torch.zeros(config.batch, device=device), chunk, context, padding
                ).float()
                latent_loss = torch.zeros((), device=device) if config.direct else F.mse_loss(prediction, target)
            else:
                noise = torch.randn_like(target)
                t = flow_time_shift(torch.rand(config.batch, device=device), config.flow_time_shift)
                x_t = (1 - t)[:, None, None] * noise + t[:, None, None] * target
                velocity = predictor(history, x_t, t, chunk, context, padding).float()
                latent_loss = F.mse_loss(velocity, target - noise)
                prediction = x_t + (1 - t)[:, None, None] * velocity
        loss = config.latent_loss_weight * latent_loss
        token_loss = torch.zeros((), device=device)
        if config.token_loss_weight:
            log_probs = head.log_probs_of_input(
                rearrange(to_head_input(prediction), "batch pos dim -> (batch pos) dim")
            )
            token_loss = F.nll_loss(log_probs, rearrange(labels, "batch pos -> (batch pos)"))
            loss = loss + config.token_loss_weight * token_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % LOG_EVERY == 0 or step == config.steps - 1:
            record = {
                "step": step,
                "latent_loss": latent_loss.item(),
                "token_loss": token_loss.item(),
                "minutes": (time.time() - started) / 60,
            }
            train_log.append(record)
            print(json.dumps(record), flush=True)
            if not np.isfinite(loss.item()):
                raise SystemExit("non-finite loss")
        if config.probe_steps and step + 1 >= config.probe_steps:
            print(
                f"probe: {step + 1} steps, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, "
                f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved, "
                f"{(time.time() - started) / (step + 1):.2f} s/step",
                flush=True,
            )
            return
    git = git_state()
    if not config.smoke and not config.eval_only:
        save_checkpoint(
            name,
            dataclasses.asdict(config),
            git,
            model=predictor,
            latent_mean=latent_mean.cpu(),
            latent_std=latent_std.cpu(),
        )

    predictor.eval()
    results = {
        "name": name,
        "config": dataclasses.asdict(config),
        "git": git,
        "stage1": stage1.train_args,
        "train_log": train_log,
        "sets": {},
    }
    generator = torch.Generator(device=device).manual_seed(0)
    for split_name in DEV_SPLITS:
        split = splits[split_name]
        rounds = nonoverlapping(split.pairs, 2 * chunk_len)
        accepted: dict[str, list[Tensor]] = {"pred": [], "oracle": [], "copy": []}
        slot_match = []
        with torch.no_grad():
            for i in range(0, len(rounds), EVAL_BATCH):
                starts = rounds[i : i + EVAL_BATCH]
                labels = inputs.labels(split, starts)
                prediction = predict(inputs.history(split, starts), inputs.states(split, starts), generator)
                head_inputs = {
                    "pred": to_head_input(prediction),
                    "oracle": codec.decode_to_head_input(split.latents[starts + chunk_len].float().to(device)),
                    "copy": codec.decode_to_head_input(split.latents[starts].float().to(device)),
                }
                for arm, head_input in head_inputs.items():
                    flat = rearrange(head_input, "batch pos dim -> (batch pos) dim")
                    draft = rearrange(
                        head.log_probs_of_input(flat).argmax(-1), "(batch pos) -> batch pos", batch=len(starts)
                    ).cpu()
                    accepted[arm].append(accepted_per_round(draft, labels))
                    if arm == "pred":
                        slot_match.append((draft == labels).float().mean(0))
        summary = {
            "rounds": len(rounds),
            **{f"accepted_{arm}": torch.cat(values).mean().item() for arm, values in accepted.items()},
            "slot_top1_pred": torch.stack(slot_match).mean(0).tolist(),
            "max_per_round": chunk_len + 1,
        }
        if config.best_of and config.mode == "flow":
            summary.update(
                best_of_k(
                    config, rounds, split, inputs, predict, codec, head, generator, chunk_len, latent_mean, latent_std
                )
            )
        results["sets"][split_name] = summary
        print(
            split_name,
            json.dumps({key: value for key, value in summary.items() if key != "slot_top1_pred"}),
            flush=True,
        )
    with open(RESULTS / f"{name}.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"=== {name} done", flush=True)


def best_of_k(config, rounds, split, inputs, predict, codec, head, generator, chunk_len, latent_mean, latent_std):
    """K sampled futures per round: the best one is the ceiling of a K-branch draft tree."""
    out = {}
    for samples in (int(count) for count in config.best_of.split(",")):
        best, single, distinct = [], [], []
        with torch.no_grad():
            for i in range(0, len(rounds), BEST_OF_BATCH):
                starts = rounds[i : i + BEST_OF_BATCH]
                chunk, context, padding = inputs.states(split, starts)

                def repeat(x: Tensor | None, samples: int = samples) -> Tensor | None:
                    return x.repeat_interleave(samples, 0) if x is not None else None

                latent = (
                    predict(
                        repeat(inputs.history(split, starts)),
                        (repeat(chunk), repeat(context), repeat(padding)),
                        generator,
                    )
                    * latent_std
                    + latent_mean
                )
                flat = rearrange(codec.decode_to_head_input(latent), "batch pos dim -> (batch pos) dim")
                drafts = rearrange(
                    head.log_probs_of_input(flat).argmax(-1),
                    "(batch samples pos) -> batch samples pos",
                    batch=len(starts),
                    samples=samples,
                ).cpu()
                labels = inputs.labels(split, starts)
                per_draft = (drafts == labels[:, None]).int().cumprod(2).sum(2) + 1
                best.append(per_draft.max(1).values)
                single.append(per_draft.float().mean(1))
                distinct.append(torch.tensor([len({tuple(draft) for draft in row.tolist()}) for row in drafts]))
        out[f"accepted_best{samples}"] = torch.cat(best).float().mean().item()
        out[f"accepted_single_k{samples}"] = torch.cat(single).mean().item()
        out[f"distinct_drafts_k{samples}"] = torch.cat(distinct).float().mean().item()
    return out


if __name__ == "__main__":
    main(parse_config(Stage2Config))
