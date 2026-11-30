from __future__ import annotations

import json
from pathlib import Path

import pytest

from gvls.errors import ContractError
from gvls.io.atomic import canonical_json_bytes, sha256_file
from gvls.io import release_lineage
from gvls.io.release_lineage import (
    build_release_lineage,
    validate_release_lineage_report,
)


@pytest.fixture(autouse=True)
def _recompute_stored_presentation_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    def recompute(directory: Path | str) -> dict[str, object]:
        path = Path(directory) / "presentation_audit.json"
        return json.loads(path.read_text(encoding="utf-8"))

    monkeypatch.setattr(release_lineage, "audit_presentation_directory", recompute)


def _write(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha256_file(path)


def _json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value))
    return sha256_file(path)


def _evidence(tmp_path: Path) -> tuple[Path, Path, Path]:
    checkpoint = tmp_path / "latest.safetensors"
    checkpoint_sha = _write(checkpoint, b"checkpoint")
    edited_sdf = tmp_path / "edited.npz"
    edited_sdf_sha = _write(edited_sdf, b"edited-sdf")
    config = tmp_path / "presentation.json"
    config_sha = _write(config, b"fixed-presentation-config")

    assets: dict[str, dict[str, str]] = {}
    evaluated: dict[str, tuple[Path, str]] = {}
    for role in ("reconstructed", "edited"):
        glb = tmp_path / "assets" / f"{role}.glb"
        ply = tmp_path / "assets" / f"{role}.ply"
        sdf = tmp_path / f"{role}-evaluated.npz"
        assets[role] = {
            "glb_path": str(glb),
            "glb_sha256": _write(glb, f"{role}-glb".encode()),
            "ply_path": str(ply),
            "ply_sha256": _write(ply, f"{role}-ply".encode()),
        }
        evaluated[role] = (sdf, _write(sdf, f"{role}-sdf".encode()))

    def quality_asset(role: str) -> dict[str, object]:
        sdf, sdf_sha = evaluated[role]
        return {
            "asset": {
                "export": {
                    **assets[role],
                    "vertex_color_mode": "multi_view_linear",
                    "topology": {
                        "watertight": True,
                        "winding_consistent": True,
                        "outward": True,
                    },
                }
            },
            "evaluated_sdf_path": str(sdf),
            "evaluated_sdf_sha256": sdf_sha,
        }

    quality = {
        "schema_version": 1,
        "gate": {"release_ready": True, "failed_checks": []},
        "training_diagnosis": {"remaining_stage_iterations": 0},
        "inputs": {
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_global_iteration": 14000,
            "checkpoint_stage_iteration": 8000,
            "edit_audit_checkpoint_sha256": checkpoint_sha,
            "edited_sdf_path": str(edited_sdf),
            "edited_sdf_sha256": edited_sdf_sha,
        },
        "reconstruction": quality_asset("reconstructed"),
        "edited_asset": quality_asset("edited"),
    }
    quality_path = tmp_path / "geometry_quality.json"
    _json(quality_path, quality)

    audit_paths: list[Path] = []
    for role in ("reconstructed", "edited"):
        directory = tmp_path / "presentation" / role
        output_paths: dict[str, str] = {}
        output_hashes: dict[str, str] = {}
        for key, filename in (
            ("hero_png", "hero.png"),
            ("presentation_blend", "presentation.blend"),
            ("turntable_mp4", "turntable_0001-0072.mp4"),
        ):
            path = directory / filename
            output_paths[key] = str(path)
            output_hashes[key] = _write(path, f"{role}-{key}".encode())
        manifest = {
            "schema_version": 2,
            "release_ready": True,
            "failed_checks": [],
            "mode": "complete",
            "asset_sha256": assets[role]["glb_sha256"],
            "config_path": str(config),
            "config_sha256": config_sha,
            "output_paths": output_paths,
            "output_hashes": output_hashes,
        }
        manifest_path = directory / "presentation_manifest.json"
        manifest_sha = _json(manifest_path, manifest)
        audit = {
            "schema_version": 2,
            "release_ready": True,
            "failed_checks": [],
            "asset_sha256": assets[role]["glb_sha256"],
            "config_sha256": config_sha,
            "presentation_directory": str(directory.resolve()),
            "presentation_manifest_sha256": manifest_sha,
            "output_hashes": output_hashes,
        }
        audit_path = directory / "presentation_audit.json"
        _json(audit_path, audit)
        audit_paths.append(audit_path)
    return quality_path, audit_paths[0], audit_paths[1]


def test_release_lineage_rebuilds_and_detects_stale_media(tmp_path: Path) -> None:
    quality, reconstructed, edited = _evidence(tmp_path)
    report = build_release_lineage(quality, reconstructed, edited)
    assert report["release_ready"] is True
    assert set(report["presentations"]) == {"reconstructed", "edited"}
    lineage_path = tmp_path / "release_lineage.json"
    _json(lineage_path, report)
    validated = validate_release_lineage_report(lineage_path)
    assert validated["report_sha256"] == sha256_file(lineage_path)

    hero = Path(report["presentations"]["reconstructed"]["outputs"]["hero_png"]["path"])
    hero.write_bytes(b"changed-after-attestation")
    with pytest.raises(ContractError, match="hash"):
        validate_release_lineage_report(lineage_path)


def test_release_lineage_rejects_cross_bound_presentation(tmp_path: Path) -> None:
    quality, reconstructed, edited = _evidence(tmp_path)
    quality_value = json.loads(quality.read_text(encoding="utf-8"))
    reconstructed_sha = quality_value["reconstruction"]["asset"]["export"][
        "glb_sha256"
    ]
    audit = json.loads(edited.read_text(encoding="utf-8"))
    audit["asset_sha256"] = reconstructed_sha
    edited.write_bytes(canonical_json_bytes(audit))
    with pytest.raises(ContractError, match="another GLB"):
        build_release_lineage(quality, reconstructed, edited)
