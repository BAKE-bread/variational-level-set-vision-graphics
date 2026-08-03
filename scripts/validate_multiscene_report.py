"""Revalidate a frozen seven-scene geometry report without GPU rendering."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.multiscene_report import validate_multiscene_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(validate_multiscene_report(args.report), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
