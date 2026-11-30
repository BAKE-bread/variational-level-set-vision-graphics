"""Bind geometry, appearance, and Blender presentation evidence into one lineage."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from gvls.errors import ContractError
from gvls.io.atomic import canonical_json_bytes, sha256_file
from gvls.io.presentation_audit import audit_presentation_directory

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ROLES = ("reconstructed", "edited")
_OUTPUT_NAMES = {
    "hero_png": "hero.png",
    "presentation_blend": "presentation.blend",
    "turntable_mp4": "turntable_0001-0072.mp4",
}
_LINEAGE_KEYS = frozenset(
    {
        "failed_checks",
        "geometry_quality",
        "presentations",
        "release_ready",
        "schema_version",
        "shared_presentation_config",
    }
)


def _read_object(path: Path | str, name: str) -> tuple[Path, dict[str, Any]]:
    try:
        resolved = Path(path).resolve(strict=True)
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read {name}") from exc
    if not resolved.is_file() or not isinstance(value, dict):
        raise ContractError(f"{name} must be a JSON object file")
    return resolved, value


def _object(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError(f"{name} must be an object")
    return value


def _sha(value: object, name: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ContractError(f"{name} must be a lowercase SHA-256")
    return value


def _path_string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ContractError(f"{name} must be a path string")
    return value


def _file(value: object, name: str, expected_sha256: object) -> tuple[Path, str]:
    if not isinstance(value, str):
        raise ContractError(f"{name} path must be a string")
    try:
        path = Path(value).resolve(strict=True)
    except OSError as exc:
        raise ContractError(f"{name} does not exist") from exc
    if not path.is_file():
        raise ContractError(f"{name} must be a file")
    expected = _sha(expected_sha256, f"{name} expected hash")
    actual = sha256_file(path)
    if actual != expected:
        raise ContractError(f"{name} hash does not match its evidence")
    return path, actual


def _release_ready(value: dict[str, Any], name: str, schema_version: int) -> None:
    if value.get("schema_version") != schema_version or isinstance(
        value.get("schema_version"), bool
    ):
        raise ContractError(f"{name} schema is incompatible")
    if value.get("release_ready") is not True or value.get("failed_checks") != []:
        raise ContractError(f"{name} is not release-ready")


def _quality_asset(
    quality: dict[str, Any], role: str
) -> tuple[dict[str, str], dict[str, Any]]:
    container_name = "reconstruction" if role == "reconstructed" else "edited_asset"
    container = _object(quality.get(container_name), f"quality {container_name}")
    asset = _object(container.get("asset"), f"quality {role} asset")
    export = _object(asset.get("export"), f"quality {role} export")
    glb_path, glb_sha256 = _file(
        export.get("glb_path"),
        f"{role} GLB",
        export.get("glb_sha256"),
    )
    ply_path, ply_sha256 = _file(
        export.get("ply_path"),
        f"{role} PLY",
        export.get("ply_sha256"),
    )
    if export.get("vertex_color_mode") != "multi_view_linear":
        raise ContractError(f"{role} asset does not use multi-view vertex color")
    topology = _object(export.get("topology"), f"{role} topology")
    if any(
        topology.get(key) is not True
        for key in ("watertight", "winding_consistent", "outward")
    ):
        raise ContractError(f"{role} asset topology is not release-ready")
    return (
        {
            "glb_path": str(glb_path),
            "glb_sha256": glb_sha256,
            "ply_path": str(ply_path),
            "ply_sha256": ply_sha256,
        },
        container,
    )


def _presentation(
    audit_path: Path | str,
    role: str,
    expected_asset_sha256: str,
) -> tuple[dict[str, Any], tuple[Path, str]]:
    audit_file, audit = _read_object(audit_path, f"{role} presentation audit")
    _release_ready(audit, f"{role} presentation audit", 2)
    if _sha(audit.get("asset_sha256"), f"{role} audit asset hash") != expected_asset_sha256:
        raise ContractError(f"{role} presentation is bound to another GLB")
    directory_value = audit.get("presentation_directory")
    if not isinstance(directory_value, str):
        raise ContractError(f"{role} presentation directory must be a string")
    try:
        directory = Path(directory_value).resolve(strict=True)
    except OSError as exc:
        raise ContractError(f"{role} presentation directory does not exist") from exc
    if not directory.is_dir() or audit_file.parent != directory:
        raise ContractError(f"{role} audit is outside its presentation directory")
    recomputed_audit = audit_presentation_directory(directory)
    if canonical_json_bytes(recomputed_audit) != canonical_json_bytes(audit):
        raise ContractError(f"{role} presentation audit no longer reproduces")

    manifest_file, manifest = _read_object(
        directory / "presentation_manifest.json",
        f"{role} presentation manifest",
    )
    _release_ready(manifest, f"{role} presentation manifest", 2)
    manifest_sha256 = sha256_file(manifest_file)
    if manifest_sha256 != _sha(
        audit.get("presentation_manifest_sha256"),
        f"{role} audit manifest hash",
    ):
        raise ContractError(f"{role} manifest changed after presentation audit")
    if _sha(manifest.get("asset_sha256"), f"{role} manifest asset hash") != expected_asset_sha256:
        raise ContractError(f"{role} manifest is bound to another GLB")
    if manifest.get("mode") != "complete":
        raise ContractError(f"{role} presentation is not a complete render")

    manifest_hashes = _object(manifest.get("output_hashes"), f"{role} output hashes")
    audit_hashes = _object(audit.get("output_hashes"), f"{role} audit output hashes")
    output_paths = _object(manifest.get("output_paths"), f"{role} output paths")
    outputs: dict[str, dict[str, str]] = {}
    for key, filename in _OUTPUT_NAMES.items():
        path, actual_sha256 = _file(
            output_paths.get(key),
            f"{role} {key}",
            manifest_hashes.get(key),
        )
        if path != (directory / filename).resolve():
            raise ContractError(f"{role} {key} path differs from the fixed contract")
        if audit_hashes.get(key) != actual_sha256:
            raise ContractError(f"{role} {key} changed after presentation audit")
        outputs[key] = {"path": str(path), "sha256": actual_sha256}

    config_path, config_sha256 = _file(
        manifest.get("config_path"),
        f"{role} presentation config",
        manifest.get("config_sha256"),
    )
    if audit.get("config_sha256") != config_sha256:
        raise ContractError(f"{role} presentation config changed after audit")
    return (
        {
            "audit_path": str(audit_file),
            "audit_sha256": sha256_file(audit_file),
            "directory": str(directory),
            "manifest_path": str(manifest_file),
            "manifest_sha256": manifest_sha256,
            "asset_sha256": expected_asset_sha256,
            "outputs": outputs,
        },
        (config_path, config_sha256),
    )


def build_release_lineage(
    geometry_quality_path: Path | str,
    reconstructed_audit_path: Path | str,
    edited_audit_path: Path | str,
) -> dict[str, Any]:
    """Recompute the complete immutable evidence graph for one release candidate."""

    quality_file, quality = _read_object(geometry_quality_path, "geometry quality")
    if quality.get("schema_version") != 1 or isinstance(
        quality.get("schema_version"), bool
    ):
        raise ContractError("geometry quality schema is incompatible")
    gate = _object(quality.get("gate"), "geometry quality gate")
    if gate.get("release_ready") is not True or gate.get("failed_checks") != []:
        raise ContractError("geometry quality is not release-ready")
    diagnosis = _object(quality.get("training_diagnosis"), "training diagnosis")
    if diagnosis.get("remaining_stage_iterations") != 0:
        raise ContractError("training stage is incomplete")
    inputs = _object(quality.get("inputs"), "geometry quality inputs")
    if (
        inputs.get("checkpoint_stage_iteration") != 8000
        or inputs.get("checkpoint_sha256") != inputs.get("edit_audit_checkpoint_sha256")
    ):
        raise ContractError("geometry quality checkpoint lineage is inconsistent")

    checkpoint_path, checkpoint_sha256 = _file(
        inputs.get("checkpoint_path"),
        "release checkpoint",
        inputs.get("checkpoint_sha256"),
    )
    edited_sdf_path, edited_sdf_sha256 = _file(
        inputs.get("edited_sdf_path"),
        "edited SDF",
        inputs.get("edited_sdf_sha256"),
    )
    assets: dict[str, dict[str, str]] = {}
    evaluated_sdfs: dict[str, dict[str, str]] = {}
    for role in _ROLES:
        assets[role], container = _quality_asset(quality, role)
        sdf_path, sdf_sha256 = _file(
            container.get("evaluated_sdf_path"),
            f"{role} evaluated SDF",
            container.get("evaluated_sdf_sha256"),
        )
        evaluated_sdfs[role] = {"path": str(sdf_path), "sha256": sdf_sha256}

    presentations: dict[str, dict[str, Any]] = {}
    presentation_configs: list[tuple[Path, str]] = []
    for role, audit_path in zip(
        _ROLES,
        (reconstructed_audit_path, edited_audit_path),
        strict=True,
    ):
        presentations[role], config = _presentation(
            audit_path,
            role,
            assets[role]["glb_sha256"],
        )
        presentation_configs.append(config)
    if presentation_configs[0] != presentation_configs[1]:
        raise ContractError("reconstructed and edited presentations use different configs")
    config_path, config_sha256 = presentation_configs[0]
    if presentations["reconstructed"]["directory"] == presentations["edited"]["directory"]:
        raise ContractError("reconstructed and edited presentations share one directory")

    return {
        "schema_version": 1,
        "failed_checks": [],
        "geometry_quality": {
            "path": str(quality_file),
            "sha256": sha256_file(quality_file),
            "checkpoint": {
                "path": str(checkpoint_path),
                "sha256": checkpoint_sha256,
                "global_iteration": inputs.get("checkpoint_global_iteration"),
                "stage_iteration": inputs.get("checkpoint_stage_iteration"),
            },
            "edited_sdf": {
                "path": str(edited_sdf_path),
                "sha256": edited_sdf_sha256,
            },
            "evaluated_sdfs": evaluated_sdfs,
            "assets": assets,
        },
        "presentations": presentations,
        "shared_presentation_config": {
            "path": str(config_path),
            "sha256": config_sha256,
        },
        "release_ready": True,
    }


def validate_release_lineage_report(path: Path | str) -> dict[str, Any]:
    """Rebuild a stored lineage report and require canonical byte equality."""

    report_path, stored = _read_object(path, "release lineage")
    if frozenset(stored) != _LINEAGE_KEYS:
        raise ContractError("release lineage fields do not match the fixed schema")
    _release_ready(stored, "release lineage", 1)
    quality = _object(stored.get("geometry_quality"), "lineage geometry quality")
    presentations = _object(stored.get("presentations"), "lineage presentations")
    if frozenset(presentations) != frozenset(_ROLES):
        raise ContractError("release lineage must contain reconstructed and edited roles")
    rebuilt = build_release_lineage(
        _path_string(quality.get("path"), "lineage geometry quality path"),
        _path_string(
            _object(
                presentations.get("reconstructed"), "reconstructed lineage"
            ).get("audit_path"),
            "reconstructed lineage audit path",
        ),
        _path_string(
            _object(presentations.get("edited"), "edited lineage").get(
                "audit_path"
            ),
            "edited lineage audit path",
        ),
    )
    if canonical_json_bytes(rebuilt) != canonical_json_bytes(stored):
        raise ContractError("release lineage is stale or was not canonically generated")
    return {**rebuilt, "report_path": str(report_path), "report_sha256": sha256_file(report_path)}
