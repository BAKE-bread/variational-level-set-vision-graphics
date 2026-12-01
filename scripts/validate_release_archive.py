"""Perform the read-only verification of an immutable release archive."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.release_archive import validate_release_archive  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(validate_release_archive(args.archive), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
