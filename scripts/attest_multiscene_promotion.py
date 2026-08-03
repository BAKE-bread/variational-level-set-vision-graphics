"""Write one immutable multiscene candidate-promotion report."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.multiscene_promotion import (
    validate_multiscene_promotion,
    write_multiscene_promotion,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = write_multiscene_promotion(
        args.output,
        baseline_report=args.baseline,
        candidate_report=args.candidate,
    )
    print(json.dumps(validate_multiscene_promotion(path), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
