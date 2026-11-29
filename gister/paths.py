"""Where data, checkpoints, results and logs live.

Large files (state caches, encoded latents, checkpoints, logs) are never committed. They sit under one root,
which defaults to the repository checkout. Set GISTER_ROOT to read them from elsewhere, for example when the
code runs from a git worktree and the data stays in the main checkout.
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("GISTER_ROOT", Path(__file__).resolve().parent.parent))
DATA = ROOT / "data"
CKPT = ROOT / "ckpt"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
LATENTS = DATA / "zcache"


def ensure_output_dirs() -> None:
    for directory in (CKPT, RESULTS, LOGS):
        directory.mkdir(parents=True, exist_ok=True)
