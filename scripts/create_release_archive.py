"""Create the release archive exactly once after the release gate passes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.atomic import sha256_file  # noqa: E402
from gvls.io.release_archive import create_release_archive  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--spec",
        type=Path,
        default=PROJECT_ROOT / "configs" / "release_archive_v1.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = create_release_archive(
        args.output,
        project_root=PROJECT_ROOT,
        spec=args.spec,
    )
    print(
        json.dumps(
            {
                "archive_path": str(output),
                "archive_sha256": sha256_file(output),
                "archive_size_bytes": output.stat().st_size,
                "schema_version": 1,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
