"""Download the published gist autoencoder (and optionally its stage-2 predictor) to the scratch checkpoint dir.

The friends' repo published the stage-1 checkpoints on Hugging Face:
`ablastvacant/soft-spec-decoding-ae-gate`. The one worth using is `gister/ae_gist_hf_z2048.pt`, the "gist" VAE
over Qwen3-8B states at layers 18/24/30/36: 99.4 / 99.0 / 97.3% top-1 agreement on math / code / chat. It is a
plain `{"model": state_dict, "args": training args}` file, so `gister.models.stage1.load_stage1` reads it directly.

What it does NOT include is the state cache: normalization statistics and the LM head are inputs the drafter reads
from disk, so make the cache yourself (`scripts/cache_states.py --layers 18,24,30,36`), which is also what you need
for the layer-selection experiment. Without it, `stats_L*.pt` and `lm_head.pt` are missing and nothing can run.

Files land as ckpt/ae_<name>.pt (the layout `load_stage1` and `train_stage2.py --stage1 <name>` expect), not in
ckpt/gister/ as the Hub repo names them.

Run:    python scripts/download_pretrained.py                          # the stage-1 autoencoder
        python scripts/download_pretrained.py --stage2                  # plus the det/raw stage-2 predictor
        python scripts/download_pretrained.py --list                    # what the repo holds
Then:   python scripts/eval_stage1.py --name gist_hf_z2048
"""

import os
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from gister.config import option, parse_config
from gister.paths import CKPT, ensure_output_dirs


@dataclass(frozen=True)
class DownloadConfig:
    """Fetch the published stage-1 autoencoder from the Hub."""

    repo: str = option("ablastvacant/soft-spec-decoding-ae-gate", "model repo holding the checkpoints")
    stage1: str = option("gister/ae_gist_hf_z2048.pt", "autoencoder file in the repo")
    stage2: bool = option(False, "also fetch the stage-2 predictor trained on this autoencoder")
    stage2_file: str = option(
        "gister/stage2_gist_hf_z2048_det_raw.pt", "stage-2 file in the repo (det predictor, raw chunk states)"
    )
    list_files: bool = option(False, "print the repo's files and exit")


def fetch(repo: str, filename: str) -> Path:
    """Download one file and flatten it into CKPT, so ckpt/ae_<name>.pt is what the loaders expect."""
    staged = hf_hub_download(repo_id=repo, filename=filename, repo_type="model", local_dir=CKPT / "_hub")
    target = CKPT / Path(filename).name
    os.replace(staged, target)
    return target


def main(config: DownloadConfig) -> None:
    if config.list_files:
        for name in HfApi().list_repo_files(config.repo, repo_type="model"):
            print(name)
        return
    ensure_output_dirs()
    wanted = [config.stage1] + ([config.stage2_file] if config.stage2 else [])
    for remote in wanted:
        target = fetch(config.repo, remote)
        print(f"downloaded {remote} -> {target} ({target.stat().st_size / 1e6:.0f} MB)", flush=True)
    print(
        "\nnext:\n"
        "  python scripts/download_data.py\n"
        "  python scripts/cache_states.py --name cache --layers 18,24,30,36\n"
        "  python scripts/eval_stage1.py --name gist_hf_z2048\n",
        flush=True,
    )


if __name__ == "__main__":
    main(parse_config(DownloadConfig))
