"""Create the immutable geometry-to-presentation release lineage evidence."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.atomic import canonical_json_bytes, write_bytes_fsync  # noqa: E402
from gvls.io.release_lineage import build_release_lineage  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry-quality", type=Path, required=True)
    parser.add_argument("--reconstructed-audit", type=Path, required=True)
    parser.add_argument("--edited-audit", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "release_lineage.json",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    report = build_release_lineage(
        args.geometry_quality,
        args.reconstructed_audit,
        args.edited_audit,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    write_bytes_fsync(temporary, canonical_json_bytes(report))
    os.replace(temporary, output)
    print(json.dumps({**report, "report_path": str(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
