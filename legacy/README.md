# Legacy scripts

These are the scripts behind every result in `results/` up to 28 Nov 2026. They are kept unchanged apart from
one edit: they now find `data/`, `ckpt/` and `results/` at the repository root (or at `GISTER_ROOT`). New work
uses the `gister` package and the entry points in `scripts/`. The tests in `tests/` import some of these files
to check that the package reproduces them exactly.

Run one from the repository root, for example `python legacy/stage2.py --help`. The shell scripts in
`run_scripts/` record the exact commands used for past runs. They were run from the old flat layout, so their
paths need a `legacy/` prefix to run again.

Backup copies (`*_pre_*.py`, `e2e_chain_backup.py`) were removed after the restructure. They are in git history
at commit 15c7b29.

## What is where

| Line of work | Files | Replaced by |
|---|---|---|
| Shared helpers | `common.py` (paths, prompt sets, token data), `ae_gate.py` (stage-1 autoencoder, state-cache reader) | `gister.paths`, `gister.prompts`, `gister.data`, `gister.models.stage1` |
| Chunk drafter, stage 2 | `stage2.py`, `tok_vae.py` (token-only control), `dflash_s2.py`, `gister_train.py` | `scripts/train_stage2.py` |
| Long-span gist drafter | `plan_full.py`, `plan_gist.py`, `plan_bigpred.py`, `cvae_plan.py`, `ft_pred.py`, `ft_pred_diag.py`, `plan_reeval.py`, `diag_blockpower.py`, `plan_gist_g8.py`, `plan_gist_tanh.py` | `scripts/train_span.py` (the `plan_full.py` stages) |
| Target layer probes | `layer_sweep.py`, `probes*.py`, `cache_probe.py` | `scripts/layer_sweep.py` |
| End-to-end decoding | `e2e.py`, `dflash_eval.py`, `dflash_model.py` (vendored DFlash drafter), `examples.py`, `profile_tree.py`, `time_forward.py` | not ported yet |
| State caching and data generation | `cache_states.py`, `gen_q3.py`, `gen_q3_more.py`, `gen_q35.py`, `extend_long.py`, `export_tokens.py`, `data_stats.py` | not ported yet |
| DFlash and KV-oracle studies | `dflash_feats.py`, `dflash_plan.py`, `dflash_tree_gap.py`, `kv_lora.py`, `kv_oracle.py`, `kv_oracle_train.py`, `mix_drafters.py`, `sketches.py`, `selection_gap.py`, `prune_oracle.py` | final, not ported |
| First phase (Qwen2.5 soft tokens) | `model.py`, `decode.py`, `train.py`, `arm0.py`, `eval.py`, `failures.py`, `gen_data.py`, `planner.py`, `planner_v3.py`, `consistency_check.py`, `test_exactness.py` | final, not ported |
| Gist autoencoder studies | `gist_dec.py`, `gist_prep.py`, `gist_vae.py`, `jepa_gist.py` | final, not ported |
| Tools | `hf_upload.py`, `hf_upload_ckpt.py`, `wandb_follow.py`, `wandb_sync.py`, `make_tables.py` | kept as is |
