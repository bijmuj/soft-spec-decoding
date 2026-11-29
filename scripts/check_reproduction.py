"""Compare the metrics of two results files, number by number.

Used to confirm that the package reproduces a legacy result: evaluate a legacy checkpoint with the new code, then
compare its results file with the legacy one. Every numeric leaf under --section that both files share is
compared. Exit status 1 if any differs by more than --tolerance or if a reference metric is missing.

Run:    python scripts/check_reproduction.py results/<legacy>.json results/<new>.json --section sets
"""

import argparse
import json
import sys
from pathlib import Path


def numeric_leaves(tree, prefix: str = "") -> dict[str, float]:
    if isinstance(tree, bool):
        return {}
    if isinstance(tree, int | float):
        return {prefix: float(tree)}
    if isinstance(tree, dict):
        return {k: v for key, value in tree.items() for k, v in numeric_leaves(value, f"{prefix}/{key}").items()}
    if isinstance(tree, list):
        return {k: v for i, value in enumerate(tree) for k, v in numeric_leaves(value, f"{prefix}[{i}]").items()}
    return {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--section", required=True, help="top-level key holding the metrics (sets, dev, layers)")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    reference = numeric_leaves(json.loads(args.reference.read_text())[args.section])
    candidate = numeric_leaves(json.loads(args.candidate.read_text())[args.section])
    missing = sorted(set(reference) - set(candidate))
    shared = sorted(set(reference) & set(candidate))
    differences = {key: abs(reference[key] - candidate[key]) for key in shared}
    worst = max(differences, key=differences.get) if differences else None
    over = [key for key, difference in differences.items() if difference > args.tolerance]
    print(f"compared {len(shared)} metrics, missing {len(missing)}, over tolerance {len(over)}")
    if worst is not None:
        print(f"largest difference {differences[worst]:.3g} at {worst}: {reference[worst]} vs {candidate[worst]}")
    for key in over[:20]:
        print(f"  differs {key}: {reference[key]} vs {candidate[key]}")
    for key in missing[:20]:
        print(f"  missing {key}")
    return 1 if over or missing else 0


if __name__ == "__main__":
    sys.exit(main())
