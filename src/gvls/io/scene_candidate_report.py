"""Read-only inspection for one full-view derived scene candidate report."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gvls.engine.multiscene_acceptance import (
    MAX_EIKONAL_ABS_ERROR_MEAN,
    MIN_TRAIN_IOU_MEAN,
    MIN_VALIDATION_BOUNDARY_F_MEAN,
    MIN_VALIDATION_IOU_MEAN,
    prepare_frozen_geometry,
    scene_geometry_gate,
)
from gvls.errors import ContractError
from gvls.io.atomic import canonical_json_bytes, sha256_file
from gvls.io.checkpoint import CheckpointStore
from gvls.io.multiscene_report import (
    _object,
    _split,
    audit_derived_training_lineage,
    validate_multiscene_report,
)

SCHEMA_VERSION = 1
ROOT_KEYS = frozenset(
    {
        "baseline_report_path",
        "baseline_report_sha256",
        "candidate",
        "checks",
        "config_path",
        "config_sha256",
        "delta_from_baseline",
        "device",
        "failed_checks",
        "gate",
        "peak_memory_bytes",
        "scene",
        "schema_version",
        "training_lineage",
    }
)
CANDIDATE_KEYS = frozenset(
    {
        "checkpoint_metadata",
        "checkpoint_path",
        "geometry",
        "train",
        "validation",
    }
)
SUMMARY_FIELDS = (
    "silhouette_iou_mean",
    "silhouette_iou_p05",
    "silhouette_iou_min",
    "boundary_f_score_mean",
    "boundary_f_score_p05",
    "boundary_f_score_min",
    "silhouette_bce_mean",
)


def _summary_delta(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, float]:
    return {
        field: float(candidate[field]) - float(baseline[field])
        for field in SUMMARY_FIELDS
    }


def validate_scene_candidate_report(path: Path | str) -> dict[str, Any]:
    """Rehash lineage and recompute geometry, summaries, deltas, and check status."""

    try:
        resolved = Path(path).resolve(strict=True)
        raw = resolved.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("cannot read scene candidate report") from exc
    report = _object(value, "scene candidate report", ROOT_KEYS)
    if raw != canonical_json_bytes(report) or report.get("schema_version") != 1:
        raise ContractError("scene candidate report is not canonical schema v1")
    scene = report.get("scene")
    if not isinstance(scene, str) or not scene:
        raise ContractError("scene candidate name is invalid")
    baseline_path = Path(str(report.get("baseline_report_path"))).resolve(
        strict=True
    )
    validate_multiscene_report(baseline_path)
    if sha256_file(baseline_path) != report.get("baseline_report_sha256"):
        raise ContractError("scene candidate baseline report changed")
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline_scene = baseline["scenes"][scene]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ContractError("scene candidate baseline scene changed") from exc
    config_path = Path(str(report.get("config_path"))).resolve(strict=True)
    if sha256_file(config_path) != report.get("config_sha256"):
        raise ContractError("scene candidate config changed")
    candidate = _object(report.get("candidate"), "scene candidate", CANDIDATE_KEYS)
    checkpoint_path = Path(str(candidate.get("checkpoint_path"))).resolve(
        strict=True
    )
    stored_lineage = _object(
        report.get("training_lineage"),
        "stored scene candidate lineage",
    )
    stored_transfer = _object(
        stored_lineage.get("configuration_transfer"),
        "stored configuration transfer",
    )
    stored_transfer_record = _object(
        stored_transfer.get("record"),
        "stored configuration transfer record",
    )
    manifest_hash = stored_transfer_record.get("dataset_manifest_sha256")
    if not isinstance(manifest_hash, str):
        raise ContractError("scene candidate manifest hash is invalid")
    lineage = audit_derived_training_lineage(
        checkpoint_path.parent,
        manifest_sha256=manifest_hash,
    )
    if report.get("training_lineage") != lineage:
        raise ContractError("scene candidate training lineage changed")
    lineage_candidate = _object(
        lineage.get("candidate_checkpoint"),
        "scene lineage candidate",
    )
    if Path(str(lineage_candidate.get("path"))).resolve(strict=True) != checkpoint_path:
        raise ContractError("scene candidate checkpoint path changed")
    loaded = CheckpointStore().load(
        checkpoint_path,
        device="cpu",
        expected_config_sha256=str(report.get("config_sha256")),
        expected_dataset_manifest_sha256=manifest_hash,
    )
    if candidate.get("checkpoint_metadata") != asdict(loaded.metadata):
        raise ContractError("scene candidate checkpoint metadata changed")
    geometry = prepare_frozen_geometry(
        loaded.payload.phi,
        loaded.metadata.grid_resolution,
    ).evidence
    if candidate.get("geometry") != geometry:
        raise ContractError("scene candidate geometry changed")
    train_summary = _split(candidate.get("train"), "scene candidate train")
    validation_summary = _split(
        candidate.get("validation"),
        "scene candidate validation",
    )
    checks = {
        "eikonal_abs_error_mean": (
            geometry["mesh"]["quality"]["eikonal_abs_error_mean"]
            <= MAX_EIKONAL_ABS_ERROR_MEAN
        ),
        "train_silhouette_iou_mean": (
            train_summary["silhouette_iou_mean"] >= MIN_TRAIN_IOU_MEAN
        ),
        "validation_boundary_f_score_mean": (
            validation_summary["boundary_f_score_mean"]
            >= MIN_VALIDATION_BOUNDARY_F_MEAN
        ),
        "validation_silhouette_iou_mean": (
            validation_summary["silhouette_iou_mean"] >= MIN_VALIDATION_IOU_MEAN
        ),
    }
    if report.get("checks") != checks:
        raise ContractError("scene candidate metric checks changed")
    deltas = {
        "train": _summary_delta(
            train_summary,
            baseline_scene["train"]["summary"],
        ),
        "val": _summary_delta(
            validation_summary,
            baseline_scene["validation"]["summary"],
        ),
    }
    if report.get("delta_from_baseline") != deltas:
        raise ContractError("scene candidate baseline deltas changed")
    gate = scene_geometry_gate(
        train_summary,
        validation_summary,
        geometry,
        lineage,
    )
    if report.get("gate") != gate or report.get("failed_checks") != gate[
        "failed_checks"
    ]:
        raise ContractError("scene candidate gate changed")
    peak = report.get("peak_memory_bytes")
    if not isinstance(peak, int) or isinstance(peak, bool) or peak < 0:
        raise ContractError("scene candidate peak memory is invalid")
    if not isinstance(report.get("device"), str):
        raise ContractError("scene candidate device is invalid")
    return {
        **gate,
        "report_path": str(resolved),
        "report_sha256": sha256_file(resolved),
        "scene": scene,
        "schema_version": SCHEMA_VERSION,
    }
