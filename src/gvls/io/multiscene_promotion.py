"""Hash-linked promotion of one derived candidate into a frozen batch report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gvls.engine.multiscene_acceptance import BATCH_SCENES, batch_geometry_gate
from gvls.errors import ContractError
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync
from gvls.io.multiscene_report import validate_multiscene_report
from gvls.io.scene_candidate_report import validate_scene_candidate_report

SCHEMA_VERSION = 1
ROOT_KEYS = frozenset(
    {
        "aggregate_gate",
        "baseline_report_path",
        "baseline_report_sha256",
        "promoted_candidate_report_path",
        "promoted_candidate_report_sha256",
        "promoted_scene",
        "scene_gates",
        "schema_version",
    }
)


def _inputs(
    baseline_path: Path,
    candidate_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    validate_multiscene_report(baseline_path)
    candidate_audit = validate_scene_candidate_report(candidate_path)
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("cannot read promotion inputs") from exc
    scene = candidate_audit["scene"]
    if scene not in BATCH_SCENES:
        raise ContractError("promoted scene is outside the frozen batch")
    gates = {
        scene_name: (
            candidate["gate"]
            if scene_name == scene
            else baseline["scenes"][scene_name]["gate"]
        )
        for scene_name in BATCH_SCENES
    }
    return candidate_audit, gates


def write_multiscene_promotion(
    output: Path | str,
    *,
    baseline_report: Path | str,
    candidate_report: Path | str,
) -> Path:
    path = Path(output).resolve()
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    baseline = Path(baseline_report).resolve(strict=True)
    candidate = Path(candidate_report).resolve(strict=True)
    candidate_audit, gates = _inputs(baseline, candidate)
    payload = {
        "aggregate_gate": batch_geometry_gate(gates),
        "baseline_report_path": str(baseline),
        "baseline_report_sha256": sha256_file(baseline),
        "promoted_candidate_report_path": str(candidate),
        "promoted_candidate_report_sha256": sha256_file(candidate),
        "promoted_scene": candidate_audit["scene"],
        "scene_gates": gates,
        "schema_version": SCHEMA_VERSION,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_fsync(path, canonical_json_bytes(payload))
    return path


def validate_multiscene_promotion(path: Path | str) -> dict[str, Any]:
    try:
        resolved = Path(path).resolve(strict=True)
        raw = resolved.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("cannot read multiscene promotion") from exc
    if not isinstance(value, dict) or frozenset(value) != ROOT_KEYS:
        raise ContractError("multiscene promotion fields changed")
    if raw != canonical_json_bytes(value) or value.get("schema_version") != 1:
        raise ContractError("multiscene promotion is not canonical schema v1")
    baseline = Path(str(value.get("baseline_report_path"))).resolve(strict=True)
    candidate = Path(str(value.get("promoted_candidate_report_path"))).resolve(
        strict=True
    )
    if (
        sha256_file(baseline) != value.get("baseline_report_sha256")
        or sha256_file(candidate)
        != value.get("promoted_candidate_report_sha256")
    ):
        raise ContractError("multiscene promotion input hash changed")
    candidate_audit, gates = _inputs(baseline, candidate)
    if value.get("promoted_scene") != candidate_audit["scene"]:
        raise ContractError("multiscene promoted scene changed")
    if value.get("scene_gates") != gates:
        raise ContractError("multiscene promoted gates changed")
    aggregate = batch_geometry_gate(gates)
    if value.get("aggregate_gate") != aggregate:
        raise ContractError("multiscene promotion aggregate changed")
    return {
        **aggregate,
        "promoted_scene": candidate_audit["scene"],
        "report_path": str(resolved),
        "report_sha256": sha256_file(resolved),
        "schema_version": SCHEMA_VERSION,
    }
