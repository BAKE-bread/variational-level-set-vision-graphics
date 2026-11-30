"""Write and immediately audit the four-scene retention decision."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.scene_disposition import (
    validate_remaining_scene_disposition,
    write_remaining_scene_disposition,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--spec",
        type=Path,
        default=PROJECT_ROOT / "configs" / "remaining_scene_disposition_v1.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = write_remaining_scene_disposition(
        args.output,
        spec=args.spec,
        workspace_root=PROJECT_ROOT,
    )
    print(json.dumps(validate_remaining_scene_disposition(path), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
