"""Download the tokenized Qwen3-8B answers the experiments train and score on.

The answers were published as a dataset: `ablastvacant/soft-spec-decoding-qwen3-8b-answers`. Each line is
`{"prompt": [ids], "resp": [ids]}` from the Qwen3-8B tokenizer (chat, math and code prompts; prompts are
UltraChat / GSM8K / MBPP). They land in $GISTER_ROOT/tokens/, which is where `gister.data.tokens` reads them, and
they are git-ignored so nothing lands in the repository.

Run:    python scripts/download_data.py                 # the files the chunk experiments use
        python scripts/download_data.py --long          # also the 1,024-token continuations
        python scripts/download_data.py --all           # everything in the dataset
Output: $GISTER_ROOT/tokens/*.jsonl (about 11 MB)
"""

from dataclasses import dataclass

from huggingface_hub import HfApi, hf_hub_download

from gister.config import option, parse_config
from gister.data.tokens import TOKENS

DEFAULT_FILES = (
    "q3_train.jsonl",
    "q3_train_more.jsonl",
    "q3_dev_math_40.jsonl",
    "q3_dev_code_40.jsonl",
    "q3_dev_chat_40.jsonl",
)


@dataclass(frozen=True)
class DataConfig:
    """Fetch the tokenized answers from the Hub."""

    repo: str = option("ablastvacant/soft-spec-decoding-qwen3-8b-answers", "dataset repo")
    long: bool = option(False, "also fetch the *_long answers (1,024-token continuations)")
    all_files: bool = option(False, "fetch every .jsonl in the dataset")


def main(config: DataConfig) -> None:
    available = [name for name in HfApi().list_repo_files(config.repo, repo_type="dataset") if name.endswith(".jsonl")]
    if config.all_files:
        wanted = available
    else:
        wanted = [name for name in available if name in DEFAULT_FILES or (config.long and "_long" in name)]
    missing = [name for name in wanted if name not in available]
    if missing:
        raise SystemExit(f"not in the dataset: {missing}")
    TOKENS.mkdir(parents=True, exist_ok=True)
    for name in wanted:
        path = hf_hub_download(repo_id=config.repo, filename=name, repo_type="dataset", local_dir=TOKENS)
        print(f"{path}", flush=True)
    print(f"=== {len(wanted)} files in {TOKENS}", flush=True)


if __name__ == "__main__":
    main(parse_config(DataConfig))
