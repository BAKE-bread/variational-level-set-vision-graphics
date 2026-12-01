"""Deterministic SHA-256 inventory for JSON-referenced dataset inputs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from gvls.data.nerf_synthetic import (
    EXPECTED_SCENES,
    EXPECTED_SPLIT_COUNTS,
    _read_metadata,
    _resolve_frame_png,
)
from gvls.errors import ContractError


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
    except OSError as exc:
        raise ContractError(f"cannot hash input file: {path}") from exc
    return digest.hexdigest()


def build_dataset_manifest(dataset_root: Path | str) -> dict[str, Any]:
    """Hash exactly the metadata and RGBA files referenced by that metadata."""

    root = Path(dataset_root).resolve(strict=True)
    records: list[dict[str, Any]] = []
    scene_counts: dict[str, dict[str, int]] = {}
    seen: set[Path] = set()
    for scene_name in EXPECTED_SCENES:
        scene_dir = root / scene_name
        if not scene_dir.is_dir():
            raise ContractError(f"missing scene directory: {scene_name}")
        scene_counts[scene_name] = {}
        for split, expected_count in EXPECTED_SPLIT_COUNTS.items():
            metadata_path = (scene_dir / f"transforms_{split}.json").resolve(strict=True)
            metadata = _read_metadata(scene_dir, split)
            frames = metadata["frames"]
            if len(frames) != expected_count:
                raise ContractError(
                    f"{scene_name}/{split} must have {expected_count} frames"
                )
            scene_counts[scene_name][split] = len(frames)
            candidates = [metadata_path]
            for frame in frames:
                if not isinstance(frame, dict) or "file_path" not in frame:
                    raise ContractError(f"{scene_name}/{split} contains an invalid frame")
                candidates.append(_resolve_frame_png(scene_dir, frame["file_path"]))
            for path in candidates:
                if path in seen:
                    raise ContractError(f"input file is referenced more than once: {path}")
                seen.add(path)
                stat = path.stat()
                records.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "size": stat.st_size,
                        "sha256": _sha256(path),
                    }
                )
    records.sort(key=lambda item: item["path"])
    return {
        "schema_version": 1,
        "dataset": "nerf_synthetic",
        "scene_counts": scene_counts,
        "files": records,
    }


def write_manifest_atomic(manifest: dict[str, Any], output_path: Path | str) -> str:
    """Write canonical JSON atomically and return the manifest content hash."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    content_hash = hashlib.sha256(payload).hexdigest()
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, output)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    return content_hash

