"""Build the immutable input inventory used by training checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.data.manifest import build_dataset_manifest, write_manifest_atomic


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "manifests"
        / "nerf_synthetic.sha256.json",
    )
    args = parser.parse_args()
    manifest = build_dataset_manifest(args.dataset_root)
    manifest_hash = write_manifest_atomic(manifest, args.output)
    summary = {
        "dataset": manifest["dataset"],
        "file_count": len(manifest["files"]),
        "manifest_sha256": manifest_hash,
        "output": str(args.output.resolve()),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

