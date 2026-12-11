# Layer selection for the gist autoencoder (DFlare-style)

## Question

The gist autoencoder reads a fixed grid of target layers: 18, 24, 30 and the final normed state 36. That set was
chosen by hand, and it is the one thing in the pipeline that has never been learned - the cache stores every layer,
so the only thing standing between the drafter and a learned choice is the gate below. DFlare (arXiv 2606.02091)
makes the same observation about DFlash and replaces the fixed fused feature with a layer-wise learned mixture of
target hidden states, reporting gains over DFlash. This experiment asks whether the gist drafter benefits the same
way:

> Can a small MLP with an L1 penalty choose which target layers a gist autoencoder reads, and does the choice it
> learns beat the fixed set of four?

Two things make this cheap to test here. The states are already cached per layer, so "which layers" is a subset
selection over rows of an array. And the drafter's quality has an offline proxy that needs no decoding loop: the
top-1 agreement and total variation of the autoencoder's reconstruction against the target (the gate in
`gister/stage1_eval.py`).

## Design

The state cache holds **every** layer (0..36, ~155 GB). Caching a subset would answer the question before the
experiment runs; the whole point is that nothing is fixed in advance, so `cache_states.py` defaults to `all` and
`train_stage1.py` reads every layer the cache holds unless `--use-layers` says otherwise.

The selector is `gister.selection.LayerSelector`: a two-layer MLP over each layer's normalized state, averaged
over the chunk's 8 positions, scored against a learned key vector per layer, then squashed to one gate per layer.
The gates multiply that layer's cells inside the encoder, so a closed gate means the layer is not read. The
final layer is never gated - it is the reconstruction target, not an input - and it is excluded from the penalty.

Sparsity comes from `gate_l1 * mean(gate)` over the selectable layers. The gates are independent sigmoids rather
than a softmax precisely because an L1 penalty on a weight vector that sums to one is constant and would select
nothing.

Two consequences of running the gate over all 37 layers, both handled in `stage1_loss`:

- The middle-row reconstruction term is weighted by each layer's own gate (detached), and normalised by the kept
  weight. Without that, the decoder is scored on rows of layers it was never shown, which pushes every gate back
  open and cancels the L1 term. A pruned layer simply stops being a reconstruction target.
- The final row is scored by the KL, cosine and token losses regardless of any gate, so the encoder always has to
  read layer 36. That is the anchor that keeps a heavily regularised run from collapsing to "read nothing".

Arms, all trained with `scripts/train_stage1.py` on the same data and steps:

| Arm | Command flags | What it tests |
|---|---|---|
| A. baseline | `--use-layers 18,24,30,36` | the fixed hand-picked set (and the published recipe) |
| B. gate | `--layer-gate --gate-l1 L` | whether learning the mix helps at all |
| C. selected subset | `--use-layers <layers B kept>` | whether the gate's choice, frozen, is what pays |
| D. matched control | `--use-layers <same count, shallow layers>` | whether B/C win by count rather than by which layers |

All four read the same all-layer cache; only `--use-layers` and `--layer-gate` differ.

C and D matter: B has more input rows than A, so any gain could be capacity rather than selection. C removes the
extra rows; D asks whether "the right layers" beats "any layers".

Three values of `--gate-l1` (1e-2, 1e-3, 1e-4) give the sparsity range. Report the mean gate per layer, the layer
set above 0.5, and the fraction of layers kept.

## Metrics and the decision rule

Per dev split (math, code, chat), from `scripts/eval_stage1.py`: top-1 agreement, mean total variation, and
agreement under latent noise at 0.1x the per-dimension spread. The published gate is agreement >= 0.995 on math and
code, >= 0.99 on chat, mean TV <= 0.005 / 0.01, and at most a 1 point drop under that noise.

Because the point of the drafter is acceptance, a stage-1 win is only a lead: the run that changes the plan is the
stage-2 number. `scripts/train_stage2.py --stage1 <arm name>` scores accepted tokens per round for the new
autoencoder with the same rounds as the baseline.

Decide as follows, after the stage-2 number exists for the best arm:

| Outcome | Reading |
|---|---|
| B or C beats A on agreement and on stage-2 acceptance, and its gates survive (`l1` not swallowing the set) | layer selection pays; adopt the learned set as the default and report which layers |
| C beats A, B does not | the selection is the win, the extra input rows were noise; ship the frozen subset |
| C ties D | the gate found capacity, not layers; report the negative result |
| Nothing beats A | the hand-picked set was already at the optimum for this target; report that, with the gate's chosen set |

## Cost

- Pre-step, no cache needed: `python scripts/layer_sweep.py` trains a next-8-token probe on every second target
  layer and reports per-layer accuracy and mean accepted run. A cheap prior for which layers should matter.
- Cache: `python scripts/cache_states.py --name cache` (all 37 layers, ~155 GB, one pass over the training
  answers). Answers are batched (8 per forward pass, 4,096 padded tokens, tunable with `--batch`/`--tokens`) and the
  host side of each write runs on `--threads` workers, so the GPU overlaps the previous batch's memmap writes.
  `--layers 0:36:2` halves the output to ~80 GB if you want a quick pass first, at the cost of not being able to
  select odd layers.
- Training: the published recipe is 8,000 steps at batch 96 with a 512-wide, 4-layer autoencoder, 20M parameters,
  about 13-30 minutes on a single modern GPU at four input layers. All 37 layers is 296 input cells: roughly 10x
  the activation memory and 10x the memmap traffic per step. Start with `--smoke`, then `--batch 32` and raise it
  while watching VRAM. Step time, not step count, is what changes.

## Known caveats

- The published autoencoder fails the distribution half of the gate (TV 0.06 / 0.06 / 0.20 against 0.005 / 0.01),
  so everything measured here is a greedy-decoding result. Layer selection does not change that, and if a run
  reports TV near the published numbers it is still not usable for sampling.
- The final-layer row dominates the loss (it is the only row the LM head reads, and the middle rows carry
  `mid_w = 0.1`). A layer can therefore be useful to the stage-2 predictor and invisible to this gate. The gate is
  a statement about what the *encoder* uses, not about what the predictor needs; stage-2 acceptance is the check.
- Gate values are trained jointly with the autoencoder, so a "closed" gate is only evidence given the rest of the
  run. Comparing B against C is what separates the gate's choice from the gate's extra capacity.
- The gate is per chunk and content dependent, so a layer can be on for code and off for chat. Report the mean gate
  per split, not only the average over all dev data; a bimodal gate on a layer is a real result, not noise.
- With 37 candidates the L1 weight has a much wider range than with four. Sweep 1e-2 / 1e-3 / 1e-4 and pick by the
  number of layers kept, not by the loss: at 1e-2 expect a handful of layers, at 1e-4 most of them.
- 2,000 training answers is small (512k positions). The published runs overfit at 154M predictor parameters, so a
  bigger selector is not the way to spend the budget; `--gate-width 256` is deliberate.
