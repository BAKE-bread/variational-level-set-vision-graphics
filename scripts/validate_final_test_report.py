"""Validate a stored final-test report without rerunning the renderer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.final_test_report import validate_final_test_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    args = parser.parse_args()
    report = validate_final_test_report(args.report, args.lineage)
    gate = report["gate"]
    print(
        json.dumps(
            {
                "failed_checks": gate["failed_checks"],
                "release_ready": gate["release_ready"],
                "report_path": report["report_path"],
                "report_sha256": report["report_sha256"],
                "schema_version": report["schema_version"],
                "view_count": report["evaluation_contract"]["view_count"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
