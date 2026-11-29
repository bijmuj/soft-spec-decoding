"""Tokenized prompt and answer pairs written by the harvest step."""

import json

import torch

from gister.paths import DATA, ROOT

TOKENS = ROOT / "tokens"


def load_token_items(name: str) -> list[dict] | None:
    """Tokenized answers {"prompt": ids, "resp": ids} from data/<name>.pt, else from tokens/<name>.jsonl."""
    saved = DATA / f"{name}.pt"
    if saved.exists():
        return torch.load(saved)
    lines = TOKENS / f"{name}.jsonl"
    if lines.exists():
        with open(lines, encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    return None
