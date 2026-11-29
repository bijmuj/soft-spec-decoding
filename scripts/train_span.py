"""Long-span gist drafter: a gist of the next G x 8 tokens and a decoder that drafts all of them in one round.

Stages (--stage):
    ae    Gist encoder and span decoder trained together. The encoder reads the target's own top-1 tokens over
          the span and returns a G x c gist at unit power; training adds Gaussian noise (sigma warmed up over
          --sigma_warmup steps). The decoder reads [gist | 32 chunk states | span queries] and is trained on the
          NLL of the target's top-1 at --loss_positions positions per round (the first 8 always included).
          --channels 0 is the control: the same decoder and span with no gist.
          --decoder masked: the decoder denoises the span (masked diffusion, as in MaskGIT and MDLM). Training
          masks each position with probability t ~ U(0, 1) and shows the target's tokens at the unmasked ones;
          drafting starts fully masked and fixes the most confident positions over --denoise_steps steps.
    flow  Gist predictor. Encoder and decoder frozen from --autoencoder. A denoiser reading the chunk states and
          the --context_positions positions before the chunk (layers 30, 36) predicts the gist by rectified flow,
          or by regression with --predictor_mode det.
    ft    The decoder is fine-tuned on the gist the predictor produces. --decoder_context also feeds it the
          context positions. --end_to_end also trains a det predictor through the token loss (plus
          --gist_loss_weight x MSE to the true gist). --oracle_mix: fraction of rounds that keep the noisy true
          gist. With a c = 0 autoencoder and no --predictor this is the matched control.
    eval  Score --model (any stage, legacy or new) on dev without training.
    tta   Online adaptation on dev, in the spirit of Test-Time Speculation (arXiv 2605.09329). Answers are taken
          in order, the model is reset at each answer, and before round s it takes one Adam step on the previous
          round's span, with labels only at rows the target has already produced. Scored per --tta_lrs (0 first).

Dev: non-overlapping rounds (spacing 16), the same rounds for every span length, so runs pair round by round.
Accepted per round = leading matches of the argmax draft against the target's top-1 inside the answer, + 1, also
reported capped at 9 (the 8-token drafters' maximum). Per-round arrays go to results/<name>_rounds.npz.

Run:    python scripts/train_span.py --stage ae --blocks 32 --channels 16 --sigma 0.25 [--smoke]
        python scripts/train_span.py --stage flow --autoencoder <ae run name> [--predictor_mode det]
        python scripts/train_span.py --stage ft --predictor <flow run name> --decoder_context [--end_to_end]
        python scripts/train_span.py --stage tta --model <run name>
Output: results/<name>.json, results/<name>_rounds.npz, ckpt/<name>.pt
"""

import dataclasses
import json
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from gister.checkpoints import is_legacy, load_checkpoint, load_weights, save_checkpoint
from gister.config import git_state, option, parse_config, run_name
from gister.data import StateCache, nonoverlapping, span_in_one_answer, span_labels
from gister.head import LMHead
from gister.metrics import accepted_per_round, bag_rate, match_rate_by_position, paired_bootstrap
from gister.models import GistDenoiser, GistEncoder, SpanDecoder
from gister.models.span import CONTEXT_LAYERS, gist_bits, masked_decode_schedule
from gister.nn import flow_time_shift, warmup_cosine
from gister.paths import DATA, RESULTS, ensure_output_dirs
from gister.target import CHUNK_LEN

DEV_SPLITS = ("dev_math", "dev_code", "dev_chat")
DEV_PROBE_ROUNDS = 64
EVAL_BATCH = 16
NLL_ROWS_PER_CHUNK = 2048


@dataclass(frozen=True)
class SpanConfig:
    """Long-span gist drafter (stages ae, flow, ft, tta)."""

    name: str = option("", "run name (default: the prefix plus the flags that differ from the defaults)")
    stage: Literal["ae", "flow", "ft", "tta", "eval"] = option("ae", "which stage to run (eval: score --model only)")
    blocks: int = option(32, "gist blocks of 8 tokens (32 = a 256-token span)")
    channels: int = option(16, "numbers per gist block; 0 = control with no gist")
    sigma: float = option(0.25, "gist channel noise std during training")
    sigma_warmup: int = option(3000, "steps over which the noise rises from 10% to 100% of sigma")
    width: int = option(768, "decoder width")
    depth: int = option(8, "decoder layers")
    decoder: Literal["parallel", "masked"] = option("parallel", "parallel: one pass; masked: masked denoising")
    denoise_steps: str = option("16", "masked decoder: steps at eval (comma list; later values add _T<n> arms)")
    loss_positions: int = option(64, "span positions in the loss per round (the first 8 always)")
    autoencoder: str = option("", "flow and ft: the ae-stage run to start from")
    predictor: str = option("", "ft: the flow-stage run whose predictor supplies the gist")
    model: str = option("", "tta: the run to adapt")
    predictor_mode: Literal["flow", "det"] = option("flow", "flow: rectified flow; det: regression")
    context_positions: int = option(56, "positions before the chunk read by the predictor (layers 30, 36)")
    predictor_width: int = option(1024, "predictor width")
    predictor_depth: int = option(12, "predictor layers")
    flow_time_shift: float = option(3.0, ">1 spends more flow steps near noise")
    flow_steps: int = option(4, "Euler steps when sampling the gist")
    best_of: str = option("4,8", "flow eval: comma list of K for best-of-K sampled gists")
    decoder_context: bool = option(False, "ft: the decoder also reads the context positions")
    end_to_end: bool = option(False, "ft: also train the det predictor through the token loss")
    gist_loss_weight: float = option(1.0, "ft --end_to_end: weight of the MSE to the true gist")
    oracle_mix: float = option(0.0, "ft: fraction of rounds that use the noisy true gist")
    tta_lrs: str = option("0,1e-5,3e-5,1e-4", "tta: learning rates to score, 0 first")
    train_caches: str = option("cache_pb", "comma list of train caches under data/")
    dev_cache: str = option("cache", "cache holding the dev splits and the normalization statistics")
    steps: int = option(10000, "optimizer steps")
    batch: int = option(128, "rounds per step")
    micro_batch: int = option(32, "rounds per forward pass; gradients accumulate to --batch")
    lr: float = option(3e-4, "peak learning rate")
    dev_every: int = option(1000, "steps between dev-loss checks")
    seed: int = option(0, "seeds initialization and training noise; the batch order uses seed + 1")
    smoke: bool = option(False, "20 steps, small batches, 64 dev rounds")

    @property
    def span(self) -> int:
        return self.blocks * CHUNK_LEN


# Fields inherited from an earlier stage's checkpoint, with their names in the legacy plan_full.py args.
LEGACY_ARG_NAMES = {
    "blocks": "G",
    "channels": "c",
    "sigma": "sigma",
    "width": "d",
    "depth": "depth",
    "context_positions": "C",
    "predictor_width": "pd",
    "predictor_depth": "pdepth",
    "predictor_mode": "pmode",
    "flow_time_shift": "t_shift",
    "flow_steps": "nfe",
    "autoencoder": "ae",
    "decoder_context": "dec_ctx",
}
LEGACY_MODULE_NAMES = {"encoder": "E", "decoder": "dec", "predictor": "net"}


def saved_config(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """A checkpoint's config with new field names, whichever script wrote it."""
    if not is_legacy(checkpoint):
        return checkpoint["config"]
    legacy = checkpoint["args"]
    config = {new: legacy[old] for new, old in LEGACY_ARG_NAMES.items() if old in legacy}
    config["decoder"] = {"par": "parallel", "mdm": "masked"}[legacy.get("dec", "par")]
    return config


def saved_module(checkpoint: dict[str, Any], name: str) -> dict[str, Tensor] | None:
    return checkpoint[LEGACY_MODULE_NAMES[name] if is_legacy(checkpoint) else name]


def inherit(config: SpanConfig, checkpoint: dict[str, Any], fields: tuple[str, ...]) -> SpanConfig:
    saved = saved_config(checkpoint)
    return dataclasses.replace(config, **{field: saved[field] for field in fields if field in saved})


@dataclass
class Batch:
    chunk: Tensor  # (batch, 32, dim) normalized states of the verified chunk
    labels: Tensor  # (batch, span) the target's top-1 tokens over the span
    inside: Tensor  # (batch, span) True inside the answer
    positions: Tensor  # (batch, loss_positions) span positions in the loss
    context: Tensor  # (batch, 2 x context_positions, dim), or (batch, 0, dim) when unused

    def to(self, device: str) -> "Batch":
        return Batch(*(getattr(self, f.name).to(device, non_blocking=True) for f in dataclasses.fields(self)))


class SpanData:
    def __init__(self, config: SpanConfig, needs_context: bool, state_dim: int):
        self.config, self.needs_context, self.state_dim = config, needs_context, state_dim
        dev_dir = DATA / config.dev_cache
        self.train = []
        for cache_name in config.train_caches.split(","):
            cache = StateCache(DATA / cache_name, "train", stats_dir=dev_dir)
            rows = np.arange(len(cache))
            self.train.append((cache, rows[span_in_one_answer(cache.answer_id, rows, 2 * CHUNK_LEN)]))
        self.dev = {}
        for split in DEV_SPLITS:
            cache = StateCache(dev_dir, split)
            rows = np.arange(len(cache))
            rounds = nonoverlapping(rows[span_in_one_answer(cache.answer_id, rows, 2 * CHUNK_LEN)], 2 * CHUNK_LEN)
            self.dev[split] = (cache, rounds[:64] if config.smoke else rounds)
        probe_rng = np.random.default_rng(5)
        self.dev_probe = [
            (split, np.sort(probe_rng.choice(rounds, DEV_PROBE_ROUNDS, replace=False)))
            for split, (_, rounds) in self.dev.items()
        ]

    def batch(self, cache: StateCache, starts: np.ndarray, rng: np.random.Generator) -> Batch:
        span, kept = self.config.span, self.config.loss_positions
        labels, inside = span_labels(cache.answer_id, cache.top1, starts, span)
        if kept < span:
            rest = np.stack([rng.choice(np.arange(CHUNK_LEN, span), kept - CHUNK_LEN, replace=False) for _ in starts])
        else:
            rest = np.broadcast_to(np.arange(CHUNK_LEN, span), (len(starts), span - CHUNK_LEN))
        first = np.broadcast_to(np.arange(CHUNK_LEN), (len(starts), CHUNK_LEN))
        positions = torch.from_numpy(np.concatenate([first, rest], 1).astype(np.int64))
        if self.needs_context:
            context = cache.context(starts, self.config.context_positions, CONTEXT_LAYERS)[0]
        else:
            context = torch.zeros(len(starts), 0, self.state_dim)
        return Batch(cache.chunk(starts), labels, inside, positions, context)

    def stream(self, total: int, micro_batch: int, seed: int) -> "queue.Queue[Batch | None]":
        """Training micro-batches from a background thread: a cache is picked in proportion to its rounds."""
        batches: queue.Queue = queue.Queue(maxsize=8)
        weights = np.array([len(rounds) for _, rounds in self.train], float)

        def work():
            rng = np.random.default_rng(seed + 1)
            for _ in range(total):
                cache, rounds = self.train[rng.choice(len(self.train), p=weights / weights.sum())]
                batches.put(self.batch(cache, rng.choice(rounds, micro_batch), rng))
            batches.put(None)

        threading.Thread(target=work, daemon=True).start()
        return batches


class SpanDrafter:
    """The encoder, decoder and predictor of one run, and the operations every stage uses."""

    def __init__(
        self,
        config: SpanConfig,
        head: LMHead,
        encoder: GistEncoder | None,
        decoder: SpanDecoder,
        predictor: GistDenoiser | None,
        device: str,
    ):
        self.config, self.head, self.device = config, head, device
        self.encoder, self.decoder, self.predictor = encoder, decoder, predictor

    def modules(self) -> list[nn.Module]:
        return [module for module in (self.encoder, self.decoder, self.predictor) if module is not None]

    def no_gist(self, batch_size: int) -> Tensor:
        return torch.zeros(batch_size, self.config.blocks, 1, device=self.device)

    def oracle_gist(self, batch: Batch) -> Tensor:
        return self.encoder(self.head.token_rows(batch.labels), batch.inside).float()

    def predicted_gist(self, batch: Batch, generator: torch.Generator | None = None, grad: bool = False) -> Tensor:
        if self.config.predictor_mode == "det":
            with torch.set_grad_enabled(grad):
                return self.predictor.predict(batch.chunk, batch.context)
        return self.predictor.sample(
            batch.chunk, batch.context, self.config.flow_steps, generator, self.config.flow_time_shift
        )

    def deployed_gist(
        self, batch: Batch, generator: torch.Generator | None = None, grad: bool = False
    ) -> tuple[Tensor, Tensor | None]:
        """The gist the drafter would use at decoding time (predicted, or none for a c = 0 model), and the
        oracle gist when there is one."""
        if not self.config.channels:
            return self.no_gist(len(batch.chunk)), None
        with torch.no_grad():
            oracle = self.oracle_gist(batch)
        if self.predictor is None:
            return oracle, oracle
        return self.predicted_gist(batch, generator, grad), oracle

    def decode(self, gist: Tensor, batch: Batch, known: Tensor | None = None) -> Tensor:
        known_rows = self.head.token_rows(batch.labels) if known is not None else None
        return self.decoder(
            gist, batch.chunk, batch.context if self.decoder.context_in is not None else None, known_rows, known
        )

    def nll_at(self, hidden: Tensor, batch: Batch, valid: Tensor, positions: Tensor) -> Tensor:
        """Mean NLL of the target's tokens at `positions` (restricted to `valid`), with the head applied in row
        chunks and recomputed in the backward pass so vocabulary-sized logits never stay in memory."""
        gathered = hidden.gather(1, positions[:, :, None].expand(-1, -1, hidden.shape[2]))
        labels, keep = batch.labels.gather(1, positions), valid.gather(1, positions)
        gathered, labels = gathered[keep], labels[keep]
        total = torch.zeros((), device=self.device)
        for i in range(0, len(labels), NLL_ROWS_PER_CHUNK):
            total = total + checkpoint(
                self.head.nll_sum,
                gathered[i : i + NLL_ROWS_PER_CHUNK],
                labels[i : i + NLL_ROWS_PER_CHUNK],
                use_reentrant=False,
            )
        return total / max(1, len(labels))

    @torch.no_grad()
    def masked_decode(self, gist: Tensor, batch: Batch, steps: int) -> Tensor:
        """Start fully masked; each step fixes the most confident masked positions (cosine schedule)."""
        span = self.config.span
        tokens = torch.zeros(len(batch.chunk), span, dtype=torch.long, device=self.device)
        known = torch.zeros(len(batch.chunk), span, dtype=torch.bool, device=self.device)
        for known_after in masked_decode_schedule(span, steps):
            hidden = self.decoder(
                gist,
                batch.chunk,
                batch.context if self.decoder.context_in is not None else None,
                self.head.token_rows(tokens),
                known,
            )
            best, log_prob = self.head.argmax_with_log_prob(hidden)
            add = known_after - int(known[0].sum())
            if add <= 0:
                continue
            chosen = log_prob.masked_fill(known, -float("inf")).topk(add, 1).indices
            tokens.scatter_(1, chosen, best.gather(1, chosen))
            known.scatter_(1, chosen, True)
        return tokens

    def loss(self, batch: Batch, step: int) -> Tensor:
        config = self.config
        if config.stage == "ft":
            gist, oracle = self.deployed_gist(batch, grad=config.end_to_end)
            extra = torch.zeros((), device=self.device)
            if config.channels and config.end_to_end:
                extra = config.gist_loss_weight * F.mse_loss(gist, oracle)
            if config.channels and config.oracle_mix:
                use_oracle = (torch.rand(len(gist), 1, 1, device=self.device) < config.oracle_mix).float()
                noisy = oracle + config.sigma * torch.randn_like(oracle)
                gist = use_oracle * noisy + (1 - use_oracle) * gist
            return self.nll_at(self.decode(gist, batch), batch, batch.inside, batch.positions) + extra
        if config.stage == "ae":
            if config.channels:
                oracle = self.oracle_gist(batch)
                sigma = config.sigma * min(1.0, 0.1 + 0.9 * step / max(1, config.sigma_warmup))
                gist = oracle + sigma * torch.randn_like(oracle)
            else:
                gist = self.no_gist(len(batch.chunk))
            if config.decoder == "masked":
                return self.masked_loss(gist, batch)
            return self.nll_at(self.decode(gist, batch), batch, batch.inside, batch.positions)
        with torch.no_grad():
            oracle = self.oracle_gist(batch)
        if config.predictor_mode == "det":
            zeros = torch.zeros(len(oracle), device=self.device)
            return F.mse_loss(
                self.predictor(batch.chunk, batch.context, torch.zeros_like(oracle), zeros).float(), oracle
            )
        noise = torch.randn_like(oracle)
        t = flow_time_shift(torch.rand(len(oracle), device=self.device), config.flow_time_shift)
        x_t = (1 - t)[:, None, None] * noise + t[:, None, None] * oracle
        return F.mse_loss(self.predictor(batch.chunk, batch.context, x_t, t).float(), oracle - noise)

    def masked_loss(self, gist: Tensor, batch: Batch) -> Tensor:
        """Mask each position with probability t ~ U(1/span, 1); the loss covers masked positions inside the answer."""
        span, device = self.config.span, self.device
        t = torch.rand(len(gist), 1, device=device).clamp(min=1.0 / span)
        masked = torch.rand(len(gist), span, device=device) < t
        known = ~masked & batch.inside
        scored = masked & batch.inside
        never = torch.full_like(t.expand(-1, span), -1.0)
        priority = torch.where(scored, torch.rand(len(gist), span, device=device), never)
        positions = priority.topk(min(self.config.loss_positions, span), 1).indices
        return self.nll_at(self.decode(gist, batch, known), batch, scored, positions)


def build(config: SpanConfig, head: LMHead, device: str) -> tuple[SpanConfig, SpanDrafter, list[nn.Module]]:
    """Resolve the config against earlier-stage checkpoints and build the modules. Returns the trainable ones."""
    stage_checkpoint = predictor_checkpoint = None
    if config.stage == "ft" and config.predictor:
        predictor_checkpoint = load_checkpoint(config.predictor)
        config = inherit(
            config,
            predictor_checkpoint,
            (
                "context_positions",
                "predictor_width",
                "predictor_depth",
                "predictor_mode",
                "flow_time_shift",
                "flow_steps",
                "autoencoder",
            ),
        )
    if config.stage in ("tta", "eval"):
        stage_checkpoint = load_checkpoint(config.model)
        config = inherit(
            config,
            stage_checkpoint,
            (
                "blocks",
                "channels",
                "sigma",
                "width",
                "depth",
                "context_positions",
                "predictor_width",
                "predictor_depth",
                "predictor_mode",
                "flow_time_shift",
                "flow_steps",
                "decoder_context",
            )
            + (("decoder",) if config.stage == "eval" else ()),
        )
    if config.stage in ("flow", "ft"):
        stage_checkpoint = load_checkpoint(config.autoencoder)
        config = inherit(config, stage_checkpoint, ("blocks", "channels", "sigma", "width", "depth"))
        assert config.channels or config.stage == "ft", "the flow stage needs an autoencoder with a gist"
        assert not (config.end_to_end and config.predictor_mode != "det"), "--end_to_end trains a det predictor"

    def new_predictor() -> GistDenoiser:
        return GistDenoiser(
            config.blocks,
            config.channels,
            head.dim,
            config.context_positions,
            config.predictor_width,
            config.predictor_depth,
        ).to(device)

    encoder = GistEncoder(config.blocks, head.dim, config.channels).to(device) if config.channels else None
    decoder = SpanDecoder(
        config.blocks,
        config.channels,
        head.dim,
        config.width,
        config.depth,
        config.context_positions if config.decoder_context else 0,
        masked=config.decoder == "masked",
    ).to(device)
    decoder.checkpointing = config.span >= 256 and config.stage != "tta"
    predictor = None
    if config.stage == "ae":
        trainable = [module for module in (encoder, decoder) if module is not None]
        return config, SpanDrafter(config, head, encoder, decoder, None, device), trainable

    legacy = is_legacy(stage_checkpoint)
    if encoder is not None:
        load_weights(encoder, saved_module(stage_checkpoint, "encoder"), legacy)
        encoder.eval().requires_grad_(False)
    missing, skipped = load_weights(decoder, saved_module(stage_checkpoint, "decoder"), legacy, strict=False)
    assert not skipped, skipped
    assert all(key.startswith("context_in") for key in missing), missing
    trainable: list[nn.Module] = []
    if config.stage == "flow":
        decoder.eval().requires_grad_(False)
        predictor = new_predictor()
        trainable = [predictor]
    elif config.stage == "ft":
        if predictor_checkpoint is not None:
            predictor = new_predictor()
            load_weights(predictor, saved_module(predictor_checkpoint, "predictor"), is_legacy(predictor_checkpoint))
            if not config.end_to_end:
                predictor.eval().requires_grad_(False)
        trainable = [decoder] + ([predictor] if config.end_to_end and predictor is not None else [])
    elif saved_module(stage_checkpoint, "predictor") is not None:  # tta and eval
        predictor = new_predictor()
        load_weights(predictor, saved_module(stage_checkpoint, "predictor"), legacy)
    return config, SpanDrafter(config, head, encoder, decoder, predictor, device), trainable


def parameter_millions(module: nn.Module | None) -> float:
    return sum(parameter.numel() for parameter in module.parameters()) / 1e6 if module is not None else 0.0


@torch.no_grad()
def dev_loss(drafter: SpanDrafter, data: SpanData) -> float:
    """Loss on fixed dev rounds. Its random draws come from a forked RNG seeded at 0, so the value is comparable
    across checks and the training RNG is left untouched."""
    modules = drafter.modules()
    was_training = [module.training for module in modules]
    for module in modules:
        module.eval()
    rng, total = np.random.default_rng(0), 0.0
    step_for_noise = drafter.config.sigma_warmup if drafter.config.stage in ("ae", "ft") else 0
    with torch.random.fork_rng(devices=[torch.device(drafter.device)]):
        torch.manual_seed(0)
        for split, starts in data.dev_probe:
            batch = data.batch(data.dev[split][0], starts, rng).to(drafter.device)
            with torch.autocast("cuda", torch.bfloat16):
                total += drafter.loss(batch, step_for_noise).item()
    for module, mode in zip(modules, was_training, strict=True):
        module.train(mode)
    return total / len(data.dev_probe)


def train(config: SpanConfig, drafter: SpanDrafter, data: SpanData, trainable: list[nn.Module]) -> list[dict]:
    params = [parameter for module in trainable for parameter in module.parameters()]
    optimizer = torch.optim.AdamW(params, lr=config.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: warmup_cosine(step, config.steps))
    micro_per_step = config.batch // config.micro_batch
    batches = data.stream(config.steps * micro_per_step, config.micro_batch, config.seed)
    started, log = time.time(), []
    for module in trainable:
        module.train()
    running, counted = 0.0, 0
    for step in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(micro_per_step):
            batch = batches.get().to(drafter.device)
            with torch.autocast("cuda", torch.bfloat16):
                loss = drafter.loss(batch, step)
            (loss / micro_per_step).backward()
            running += loss.item() / micro_per_step
        counted += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        if step % config.dev_every == 0 or step == config.steps - 1:
            record = {
                "step": step,
                "train": running / max(1, counted),
                "dev": dev_loss(drafter, data),
                "minutes": (time.time() - started) / 60,
            }
            log.append(record)
            print(json.dumps(record), flush=True)
            if not np.isfinite(record["train"]):
                raise SystemExit("non-finite loss")
            running, counted = 0.0, 0
    return log


def evaluate(config: SpanConfig, drafter: SpanDrafter, data: SpanData) -> tuple[dict, dict]:
    """Score every arm on the dev rounds. Returns the summary and the per-round arrays."""
    for module in drafter.modules():
        module.eval()
    best_of = (
        [int(count) for count in config.best_of.split(",") if count]
        if drafter.predictor is not None and config.predictor_mode == "flow"
        else []
    )
    denoise_steps = [int(t) for t in config.denoise_steps.split(",")] if config.decoder == "masked" else [0]
    generator = torch.Generator(device=drafter.device).manual_seed(0)
    summary, arrays = {}, {}
    for split, (cache, rounds) in data.dev.items():
        per_round: dict[str, list[Tensor]] = {}
        position_hits: dict[str, list[Tensor]] = {}
        with torch.no_grad():
            for i in range(0, len(rounds), EVAL_BATCH):
                batch = data.batch(cache, rounds[i : i + EVAL_BATCH], np.random.default_rng(0)).to(drafter.device)
                with torch.autocast("cuda", torch.bfloat16):
                    gists = gist_arms(config, drafter, batch, generator, best_of, per_round)
                    for steps in denoise_steps:
                        for arm, gist in gists.items():
                            label = arm if steps == denoise_steps[0] else f"{arm}_T{steps}"
                            draft = (
                                drafter.masked_decode(gist, batch, steps)
                                if steps
                                else drafter.head.argmax(drafter.decode(gist, batch))
                            )
                            record_arm(label, draft, batch, per_round, position_hits)
        arrays_split = {arm: torch.cat(values).numpy() for arm, values in per_round.items()}
        result: dict[str, Any] = {"rounds": int(len(rounds))}
        result.update({arm: float(values.mean()) for arm, values in arrays_split.items()})
        for arm, (hits, counts) in position_hits.items():
            result[f"{arm}_posacc"] = match_rate_by_position(hits, counts)
        summary[split] = result
        arrays.update({f"{split}/{arm}": values for arm, values in arrays_split.items()})
        arrays[f"{split}/s"] = rounds
        print(
            split,
            json.dumps(
                {
                    key: round(value, 3) if isinstance(value, float) else value
                    for key, value in result.items()
                    if not isinstance(value, dict)
                }
            ),
            flush=True,
        )
    return summary, arrays


def gist_arms(
    config: SpanConfig,
    drafter: SpanDrafter,
    batch: Batch,
    generator: torch.Generator,
    best_of: list[int],
    per_round: dict[str, list[Tensor]],
) -> dict[str, Tensor]:
    """The gists scored for each round. Draws from `generator` in a fixed order: noisy oracle, prediction,
    best-of-K samples."""
    arms = {}
    if config.channels:
        oracle = drafter.oracle_gist(batch)
        arms["oracle_clean"] = oracle
        arms["oracle_noisy"] = oracle + config.sigma * torch.randn(
            oracle.shape, device=drafter.device, generator=generator
        )
        arms["zero"] = torch.zeros_like(oracle)
    else:
        arms["ctrl"] = drafter.no_gist(len(batch.chunk))
    if drafter.predictor is not None and config.channels:
        arms["pred"] = drafter.predicted_gist(batch, generator)
        for samples in best_of:
            best = None
            for _ in range(samples):
                sample = drafter.predictor.sample(
                    batch.chunk, batch.context, config.flow_steps, generator, config.flow_time_shift
                )
                accepted = accepted_per_round(
                    drafter.head.argmax(drafter.decode(sample, batch)), batch.labels, batch.inside
                )
                best = accepted if best is None else torch.maximum(best, accepted)
            per_round.setdefault(f"best{samples}", []).append(best.cpu())
        flat_pred = rearrange(arms["pred"].float(), "batch blocks channels -> batch (blocks channels)")
        flat_oracle = rearrange(oracle, "batch blocks channels -> batch (blocks channels)")
        cosine = F.cosine_similarity(flat_pred, flat_oracle, dim=1)
        per_round.setdefault("pred_gist_cos", []).append(cosine.cpu())
    return arms


def record_arm(
    arm: str, draft: Tensor, batch: Batch, per_round: dict[str, list[Tensor]], position_hits: dict[str, list[Tensor]]
) -> None:
    per_round.setdefault(arm, []).append(accepted_per_round(draft, batch.labels, batch.inside).cpu())
    per_round.setdefault(f"{arm}_cap9", []).append(
        accepted_per_round(draft, batch.labels, batch.inside, cap=CHUNK_LEN).cpu()
    )
    hits = position_hits.setdefault(arm, [torch.zeros(draft.shape[1]), torch.zeros(draft.shape[1])])
    hits[0] += ((draft == batch.labels) & batch.inside).float().sum(0).cpu()
    hits[1] += batch.inside.float().sum(0).cpu()
    per_round.setdefault(f"{arm}_bag", []).append(bag_rate(draft, batch.labels, batch.inside).cpu())


def adapt_online(config: SpanConfig, drafter: SpanDrafter, data: SpanData) -> tuple[dict, dict]:
    """Test-time adaptation: reset per answer, one Adam step per round on the previous round's known labels."""
    learning_rates = [float(x) for x in config.tta_lrs.split(",")]
    assert learning_rates[0] == 0, "the first --tta_lrs value must be 0 (the unadapted baseline)"
    adapted = [drafter.decoder] + (
        [drafter.predictor] if drafter.predictor is not None and config.predictor_mode == "det" else []
    )
    initial = [{key: value.clone() for key, value in module.state_dict().items()} for module in adapted]
    params = [parameter for module in adapted for parameter in module.parameters()]
    for parameter in params:
        parameter.requires_grad_(True)
    span, device = config.span, drafter.device
    summary: dict[str, dict] = {}
    arrays: dict[str, np.ndarray] = {}
    started = time.time()
    for lr in learning_rates:
        summary[f"lr{lr:g}"] = {}
        for split, (cache, rounds) in data.dev.items():
            rounds = rounds[:48] if config.smoke else rounds
            answers = cache.answer_id[rounds]
            accepted, capped, bags = [], [], []
            rng = np.random.default_rng(0)
            generator = torch.Generator(device=device).manual_seed(0)
            for answer in np.unique(answers):
                for module, state in zip(adapted, initial, strict=True):
                    module.load_state_dict(state)
                optimizer = torch.optim.Adam(params, lr=lr) if lr > 0 else None
                previous = None
                for start in rounds[answers == answer]:
                    if optimizer is not None and previous is not None:
                        for module in adapted:
                            module.train()
                        batch = data.batch(cache, np.array([previous]), rng).to(device)
                        produced = torch.arange(span, device=device)[None] + previous + CHUNK_LEN < start + CHUNK_LEN
                        with torch.autocast("cuda", torch.bfloat16):
                            gist, _ = drafter.deployed_gist(batch, grad=len(adapted) > 1)
                            loss = drafter.nll_at(
                                drafter.decode(gist, batch),
                                batch,
                                batch.inside & produced,
                                torch.arange(span, device=device)[None],
                            )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        optimizer.step()
                    for module in adapted:
                        module.eval()
                    batch = data.batch(cache, np.array([start]), rng).to(device)
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        gist, _ = drafter.deployed_gist(batch, generator)
                        draft = drafter.head.argmax(drafter.decode(gist, batch))
                    accepted.append(accepted_per_round(draft, batch.labels, batch.inside).item())
                    capped.append(accepted_per_round(draft, batch.labels, batch.inside, cap=CHUNK_LEN).item())
                    bags.append(bag_rate(draft, batch.labels, batch.inside).item())
                    previous = start
            key = f"lr{lr:g}/{split}"
            arrays[f"{key}/acc"], arrays[f"{key}/cap9"] = np.array(accepted), np.array(capped)
            result = {
                "rounds": len(accepted),
                "answers": int(len(np.unique(answers))),
                "accepted": float(np.mean(accepted)),
                "cap9": float(np.mean(capped)),
                "bag": float(np.mean(bags)),
            }
            if lr > 0:
                for metric in ("acc", "cap9"):
                    result[f"{metric}_minus_lr0"] = list(
                        paired_bootstrap(arrays[f"{key}/{metric}"] - arrays[f"lr0/{split}/{metric}"])
                    )
            summary[f"lr{lr:g}"][split] = result
            print(f"lr {lr:g}", split, json.dumps(result), f"{(time.time() - started) / 60:.1f} min", flush=True)
    return summary, arrays


def main(config: SpanConfig) -> None:
    if config.smoke:
        config = dataclasses.replace(config, steps=20, batch=16, micro_batch=8, dev_every=10)
    assert config.batch % config.micro_batch == 0, "--batch must be a multiple of --micro_batch"
    assert config.decoder == "parallel" or config.stage in ("ae", "eval"), "the masked decoder needs --stage ae"
    device = "cuda"
    ensure_output_dirs()
    torch.manual_seed(config.seed)
    head = LMHead.load(DATA / config.dev_cache, device)
    config, drafter, trainable = build(config, head, device)
    name = run_name(f"span-{config.stage}", config, skip=("stage",))
    bits = gist_bits(config.blocks, config.channels, config.sigma)
    print(
        f"=== {name}: span {config.span} tokens, gist {config.blocks} x {config.channels} ({bits:.0f} bits), "
        f"encoder {parameter_millions(drafter.encoder):.1f}M, decoder {parameter_millions(drafter.decoder):.1f}M, "
        f"predictor {parameter_millions(drafter.predictor):.1f}M",
        flush=True,
    )
    needs_context = config.context_positions > 0 and (
        config.stage == "flow" or config.decoder_context or drafter.predictor is not None
    )
    data = SpanData(config, needs_context, head.dim)
    git = git_state()
    results: dict[str, Any] = {"name": name, "config": dataclasses.asdict(config), "git": git}
    if config.stage == "tta":
        results["dev"], arrays = adapt_online(config, drafter, data)
    elif config.stage == "eval":
        results["dev"], arrays = evaluate(config, drafter, data)
    else:
        results["train_log"] = train(config, drafter, data, trainable)
        save_checkpoint(
            name,
            dataclasses.asdict(config),
            git,
            encoder=drafter.encoder,
            decoder=drafter.decoder,
            predictor=drafter.predictor,
        )
        results["bits"] = bits
        results["params_M"] = {
            "encoder": parameter_millions(drafter.encoder),
            "decoder": parameter_millions(drafter.decoder),
            "predictor": parameter_millions(drafter.predictor),
        }
        results["dev"], arrays = evaluate(config, drafter, data)
    with open(RESULTS / f"{name}.json", "w") as f:
        json.dump(results, f, indent=1)
    np.savez(RESULTS / f"{name}_rounds.npz", **arrays)
    print(f"=== {name} done", flush=True)


if __name__ == "__main__":
    main(parse_config(SpanConfig))
