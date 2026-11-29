"""Prompt sets. Train, dev and eval prompts come from disjoint sources or splits.

train  UltraChat train_sft, GSM8K train minus the last 500 questions, MBPP train and test
dev    UltraChat test_sft (chat), the last 500 GSM8K train questions (math), MBPP validation (code)
eval   MT-Bench first turns, GSM8K test, HumanEval
"""

import json
from pathlib import Path

import torch

from gister.paths import DATA, ROOT

GSM_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
HUMANEVAL_TEMPLATE = (
    "Complete the following Python function. Reply with the full function in a Python code block.\n\n```python\n{}```"
)
MBPP_TEMPLATE = "{}\nWrite a Python function for this. Reply with the code in a Python code block."
GSM_DEV_HOLDOUT = 500
MAX_CHAT_PROMPT_CHARS = 600
TOKENS = ROOT / "tokens"


def _evenly_spaced(total: int, n: int | None) -> list[int]:
    if n is None or n >= total:
        return list(range(total))
    return [round(i * total / n) for i in range(n)]


def eval_prompts(name: str, n: int | None = None) -> list[str]:
    from datasets import load_dataset

    if name == "mtbench":
        rows = sorted(load_dataset("HuggingFaceH4/mt_bench_prompts", split="train"), key=lambda row: row["prompt_id"])
        return [rows[i]["prompt"][0] for i in _evenly_spaced(len(rows), n)]
    if name == "gsm8k":
        rows = load_dataset("openai/gsm8k", "main", split="test")
        return [rows[i]["question"] + GSM_SUFFIX for i in range(n or len(rows))]
    if name == "humaneval":
        rows = load_dataset("openai/openai_humaneval", split="test")
        return [HUMANEVAL_TEMPLATE.format(rows[i]["prompt"]) for i in range(n or len(rows))]
    raise ValueError(f"unknown eval set {name!r}")


def dev_prompts(name: str, n: int = 40) -> list[str]:
    from datasets import load_dataset

    if name == "chat":
        out = []
        for row in load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft", streaming=True):
            if len(row["prompt"]) < MAX_CHAT_PROMPT_CHARS:
                out.append(row["prompt"])
            if len(out) >= n:
                break
        return out
    if name == "math":
        rows = load_dataset("openai/gsm8k", "main", split="train")
        first = len(rows) - GSM_DEV_HOLDOUT
        return [rows[i]["question"] + GSM_SUFFIX for i in range(first, first + n)]
    if name == "code":
        rows = load_dataset("google-research-datasets/mbpp", "full", split="validation")
        return [MBPP_TEMPLATE.format(rows[i]["text"]) for i in range(min(n, len(rows)))]
    raise ValueError(f"unknown dev set {name!r}")


def load_token_items(name: str) -> list[dict] | None:
    """Tokenized answers {"prompt": ids, "resp": ids} from data/<name>.pt, else from tokens/<name>.jsonl."""
    pt = DATA / f"{name}.pt"
    if pt.exists():
        return torch.load(pt)
    jsonl = Path(TOKENS) / f"{name}.jsonl"
    if jsonl.exists():
        with open(jsonl, encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    return None
