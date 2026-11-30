"""Recompute and validate an immutable release-lineage report without writes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.release_lineage import validate_release_lineage_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lineage", type=Path, required=True)
    args = parser.parse_args()
    report = validate_release_lineage_report(args.lineage)
    print(
        json.dumps(
            {
                "failed_checks": report["failed_checks"],
                "release_ready": report["release_ready"],
                "report_path": report["report_path"],
                "report_sha256": report["report_sha256"],
                "schema_version": report["schema_version"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
