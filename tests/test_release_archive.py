from __future__ import annotations

import json
from pathlib import Path

import pytest

from gvls.errors import ContractError
from gvls.io.atomic import canonical_json_bytes
from gvls.io.release_archive import (
    SOURCE_FILES,
    SOURCE_ROOTS,
    create_release_archive,
    source_tree_entries,
    tree_sha256,
    validate_release_archive,
)


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, dict):
        path.write_bytes(canonical_json_bytes(value))
    else:
        path.write_text(str(value), encoding="utf-8")


def _project(tmp_path: Path) -> tuple[Path, Path]:
    for root in SOURCE_ROOTS:
        _write(tmp_path / root / "placeholder.txt", root)
    for name in SOURCE_FILES:
        _write(tmp_path / name, name)
    payload = tmp_path / "artifacts" / "payload.bin"
    _write(payload, "payload")
    spec = tmp_path / "configs" / "release_archive.json"
    _write(
        spec,
        {
            "archive_root": "gvls-release-test",
            "release_evidence": ["artifacts/gate.json"],
            "release_gate": "artifacts/gate.json",
            "release_payload": ["artifacts/payload.bin"],
            "schema_version": 1,
        },
    )
    gate = tmp_path / "artifacts" / "gate.json"
    _write(
        gate,
        {
            "release_archive_created": False,
            "release_ready": True,
            "schema_version": 2,
            "source_tree_sha256": tree_sha256(source_tree_entries(tmp_path)),
        },
    )
    return spec, payload


def test_release_archive_is_manifested_and_refuses_overwrite(tmp_path: Path) -> None:
    spec, _ = _project(tmp_path)
    output = tmp_path / "release.zip"
    create_release_archive(output, project_root=tmp_path, spec=spec)
    audit = validate_release_archive(output)
    assert audit["release_ready"] is True
    assert audit["member_count"] > 2
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        create_release_archive(output, project_root=tmp_path, spec=spec)


def test_release_archive_rejects_noncanonical_spec(tmp_path: Path) -> None:
    spec, _ = _project(tmp_path)
    value = json.loads(spec.read_text(encoding="utf-8"))
    spec.write_text(json.dumps(value, indent=2), encoding="utf-8")
    with pytest.raises(ContractError, match="canonical"):
        create_release_archive(
            tmp_path / "release.zip",
            project_root=tmp_path,
            spec=spec,
        )
