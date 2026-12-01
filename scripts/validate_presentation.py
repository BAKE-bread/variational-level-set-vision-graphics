"""Independently inspect one completed Blender presentation directory."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.atomic import canonical_json_bytes, write_bytes_fsync  # noqa: E402
from gvls.io.presentation_audit import audit_presentation_directory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory.resolve(strict=True)
    audit_path = directory / "presentation_audit.json"
    if audit_path.exists():
        raise FileExistsError(f"refusing to overwrite {audit_path}")
    report = audit_presentation_directory(directory)
    temporary = audit_path.with_name(f".{audit_path.name}.{os.getpid()}.tmp")
    write_bytes_fsync(temporary, canonical_json_bytes(report))
    os.replace(temporary, audit_path)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["release_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
