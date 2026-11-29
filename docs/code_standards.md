# Code standards

These rules apply to everything under `gister/`, `scripts/` and `tests/`. `ruff check`, `ruff format --check` and
`pytest` enforce the mechanical ones. The rest are checked in review. Code under `legacy/` is frozen and exempt.

The goal is research code that someone else can read, rerun and trust. A result is only as good as the code
that produced it, so the code is held to the same standard as the write-up.

## Layout

```
gister/            the library: everything reusable, no command-line parsing, no file writes outside paths.py
  paths.py         the one place that knows where data, checkpoints, results and logs live
  target.py        facts about the target model (id, cached layers, chunk length), constants only
  target_model.py  loading the target and its tokenizer
  prompts.py       train, dev and eval prompt sets
  config.py        dataclass configs, command-line parsing, run names, git state
  data/            cached states, normalization, drafting rounds, encoded latents
  head.py          the frozen LM head
  metrics.py       accepted tokens per round and related measures
  nn/              building blocks and schedules shared by models
  models/          one module per model family
  checkpoints.py   saving, loading, legacy weight names
scripts/           entry points: a config dataclass, a main(config), and orchestration only
tests/             pytest, CPU only, seconds to run
legacy/            frozen scripts behind past results
docs/              this file and other notes about the code
```

A script may only parse a config, wire library pieces together, run the loop and write outputs. A function
that a second script could use belongs in `gister/`. If the same five lines appear in two places, they become
one function.

## Names

- Names say what a value is, in full words: `hidden_states`, `answer_start`, `layer_mean`, `massive_dims`,
  `chunk_states`, `history_latents`. Not `hs`, `n0`, `m`, `mk`, `zc`, `fin`.
- One-letter names are allowed only for loop indices (`i`, `j`), a flow time `t` next to the formula that uses
  it, `x` for the single input of a short pure function, and `f` for a file handle in a `with open(...)` block.
- Shape letters (`B`, `L`, `D`) appear only in docstrings and shape annotations, never as variables.
- Functions are verbs (`load_layer_stats`, `nonoverlapping`), classes are nouns (`StateCache`,
  `SpanDecoder`), booleans read as questions (`is_chunk_start`, `inside`).
- Module attributes that end up in checkpoints get descriptive names too (`chunk_in`, `context_layers`). Old
  checkpoints load through each class's `LEGACY_RENAMES` table, so names never have to stay bad for
  compatibility.

## Tensors

- Every public function and `forward` annotates shapes with jaxtyping: `Float[Tensor, "batch span dim"]`.
- Reshapes, transposes and contractions use einops (`rearrange`, `repeat`, `einsum`) with named axes:
  `rearrange(x, "batch (layer pos) dim -> batch layer pos dim", layer=4)`. A bare `.view(B, -1, D)` or
  `.permute(0, 2, 1)` hides which axis is which.
- `gather` and `scatter` stay plain torch (einops has no equivalent). Give the index tensor a descriptive name.
- Flattening an index array of arbitrary rank (`rows.reshape(-1)`) stays plain numpy, since its axes have no
  fixed names. Axis names inside einops patterns are words too (`batch`, `pos`, `dim`), not `b`, `n`, `d`.
- Numerical precision is explicit: where a computation runs in bf16 (`torch.autocast`, the head matmul), the
  code says so.

## Configs and run names

- Each entry point has one frozen dataclass config. Every field has a default and a help string written with
  `option(default, "help")`.
- No hidden settings: a value that changes results is a config field or a named module constant, never a
  literal inside a loop.
- The run name is the prefix plus the fields that differ from the defaults (`gister.config.run_name`). The full
  config, the git commit and whether the tree had uncommitted changes go into every checkpoint and results file.
- Results files are JSON with fixed top-level keys (`name`, `config`, `git`, `train_log`, and the metrics).
  Per-round arrays go in a matching `_rounds.npz`, so any two runs on the same rounds can be compared pair by pair.

## Reproducibility

- Every run is seeded (`--seed`, default 0). Model init, batch order and noise all derive from it.
- Evaluation randomness uses its own `torch.Generator`, seeded at 0, so the dev score of a checkpoint does not
  depend on how training went. A monitoring step inside training (a dev loss) runs under `torch.random.fork_rng`
  so it does not disturb the training RNG.
- Dev rounds are deterministic and identical across runs that share a cache. Changing how rounds are chosen is
  a breaking change and needs a test update with a written reason.
- Large outputs (caches, latents, checkpoints, logs) never enter git. Results JSON, configs and code do.

## Tests

- Anything that turns data or a checkpoint into a reported number has a test: data reading, normalization,
  round selection, metrics, schedules.
- A refactor that is meant to change nothing proves it with an exact test against the old code (the
  `*_matches_legacy` tests compare with tolerance 0).
- Tests run on CPU in seconds with a synthetic cache (`tests/conftest.py`). A test that needs the GPU or real
  data is a script in `scripts/`, not a unit test.

## Imports

- Imports go at the top of the module, as PEP 8 asks. No imports inside functions.
- A module that most of the code needs (constants, the data layer, the models) imports only torch, numpy,
  einops and other light libraries. Heavy libraries that only some scripts need (`transformers`, `datasets`)
  live in their own modules (`target_model.py`, `prompts.py`), and only the scripts that use them import those.
  `tests/test_imports.py` checks that the core modules load without `transformers` or `datasets`.
- Import names from the module that defines them, not through a re-export in another module.

## Style

- `ruff format` decides layout. Line length is 120.
- `ruff check` must pass with the rule sets in `pyproject.toml` (pycodestyle, pyflakes, import order, bugbear,
  pyupgrade, naming, simplify, numpy, pytest style).
- Every module starts with a docstring that says what it is for and, for scripts, how to run it and what it writes.
- Comments explain why, not what. A comment that restates the code is deleted. A comment that records a
  decision ("seeded right before the init, as in the legacy script") stays.
- Errors are loud. `assert` for violated assumptions with a message, `raise` for bad input. No silent fallbacks.

## Workflow

- Work happens on a branch with a readable name (`restructure-into-package`, `layer-sweep-early-layers`), never
  on `main` directly and never on an auto-generated name.
- Commits are small and say what changed and why. Experiment launches reference the commit they ran from (the
  results file records it).
- Before a long run: `ruff check`, `ruff format --check`, `pytest`, and a `--smoke` run of the entry point.

## Where these rules come from

They follow common practice for research code rather than anything specific to this project:
PEP 8 and the ruff defaults for style, the einops and jaxtyping conventions for tensor code, and the advice in
Patrick Mineault's *Good Research Code Handbook* (goodresearch.dev) on separating a library from scripts,
testing what produces numbers, and recording the commit with every result.
