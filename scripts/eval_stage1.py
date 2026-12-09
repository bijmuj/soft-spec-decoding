"""Score a trained stage-1 autoencoder on the dev splits, without training.

Works on the published checkpoint (`python scripts/download_pretrained.py` puts it in ckpt/ae_gist_hf_z2048.pt)
and on any run of `scripts/train_stage1.py`. Prints the gate numbers and writes results/eval_stage1_<name>.json.

The autoencoder needs the same normalization statistics and LM head it was trained with. Those live in the cache
directory named in its checkpoint (`--cache` in train_stage1.py). `--cache` here overrides it, which is useful when
the same states were cached on another machine; the statistics must come from an equivalent cache.

Run:    python scripts/eval_stage1.py --name gist_hf_z2048
        python scripts/eval_stage1.py --name gist_hf_z2048 --cache cache4
Output: results/eval_stage1_<name>.json
"""

import dataclasses
import json
from dataclasses import dataclass

from gister.config import git_state, option, parse_config
from gister.head import LMHead
from gister.models.stage1 import load_stage1
from gister.paths import DATA, RESULTS, ensure_output_dirs
from gister.stage1_eval import evaluate_stage1


@dataclass(frozen=True)
class EvalConfig:
    """Score a stage-1 autoencoder on the dev splits against the published gate."""

    name: str = option("gist_hf_z2048", "checkpoint name, ckpt/ae_<name>.pt")
    cache: str = option("", "cache under data/ holding the dev splits and stats (default: the one in the checkpoint)")
    seed: int = option(0, "seeds the latent noise (agreement under noise is a mean over many draws)")


def main(config: EvalConfig) -> None:
    ensure_output_dirs()
    stage1 = load_stage1(config.name, "cuda")
    cache_dir = DATA / (config.cache or stage1.cache_dir.name)
    head = LMHead.load(cache_dir, "cuda")
    results = evaluate_stage1(stage1.model, cache_dir, cache_dir.name, head, stage1.chunk_len, seed=config.seed)
    results.update({"name": config.name, "config": dataclasses.asdict(config), "git": git_state()})
    for split, entry in results["sets"].items():
        print(
            f"{split:9s} agree {entry['agree']:.4f} tv {entry['tv']:.4f} kl {entry['kl']:.4f} "
            f"agree@noise0.1 {entry['agree_noise']['0.1']:.4f} pass {entry['gate']['pass']}",
            flush=True,
        )
    if "mean_gate" in next(iter(results["sets"].values())):
        for layer, gate in results["sets"]["dev_math"]["mean_gate"].items():
            print(f"  layer {layer:>2s} gate {gate:.3f}", flush=True)
    with open(RESULTS / f"eval_stage1_{config.name}.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"=== {config.name} gate {'PASS' if results['pass'] else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main(parse_config(EvalConfig))
