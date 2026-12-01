"""Verified retention decisions for unresolved multiscene candidates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gvls.errors import ContractError
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync
from gvls.io.multiscene_promotion import validate_multiscene_promotion
from gvls.io.multiscene_report import _split, audit_derived_training_lineage
from gvls.io.scene_candidate_report import validate_scene_candidate_report

SCHEMA_VERSION = 1
RETAINED_SCENES = ("drums", "ficus", "mic", "ship")
SPEC_KEYS = frozenset(
    {"baseline_report", "promotion_report", "scenes", "schema_version"}
)
SCENE_SPEC_KEYS = frozenset(
    {
        "full_candidate_reports",
        "reason_code",
        "trial_directories",
        "visual_hull_report",
    }
)


def _object(
    value: object,
    name: str,
    keys: frozenset[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(value, dict) or (
        keys is not None and frozenset(value) != keys
    ):
        raise ContractError(f"{name} fields changed")
    return value


def _relative_path(
    value: object,
    workspace_root: Path,
    name: str,
    *,
    directory: bool = False,
) -> tuple[str, Path]:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{name} path is invalid")
    relative = Path(value)
    if relative.is_absolute():
        raise ContractError(f"{name} path must be workspace-relative")
    resolved = (workspace_root / relative).resolve(strict=True)
    if not resolved.is_relative_to(workspace_root):
        raise ContractError(f"{name} path escapes the workspace")
    if directory and not resolved.is_dir():
        raise ContractError(f"{name} must be a directory")
    if not directory and not resolved.is_file():
        raise ContractError(f"{name} must be a file")
    return relative.as_posix(), resolved


def _read_canonical(path: Path, name: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read {name}") from exc
    result = _object(value, name)
    if raw != canonical_json_bytes(result):
        raise ContractError(f"{name} is not canonical JSON")
    return result


def _trial(
    relative: str,
    directory: Path,
    manifest_sha256: str,
) -> dict[str, Any]:
    lineage = audit_derived_training_lineage(
        directory,
        manifest_sha256=manifest_sha256,
    )
    candidate = _object(
        lineage.get("candidate_checkpoint"),
        "trial candidate checkpoint",
    )
    metadata = _object(candidate.get("metadata"), "trial candidate metadata")
    transfer = _object(
        lineage.get("configuration_transfer"),
        "trial configuration transfer",
    )
    transfer_record = _object(transfer.get("record"), "trial transfer record")
    source = _object(transfer_record.get("source"), "trial transfer source")
    source_metadata = _object(
        source.get("checkpoint_metadata"),
        "trial source metadata",
    )
    target = _object(transfer_record.get("target"), "trial transfer target")
    return {
        "candidate_tensor_sha256": candidate["sha256"],
        "directory": relative,
        "final_validation_iou": metadata["validation_iou"],
        "loss_weights": target["loss_weights"],
        "sampling_policy": target.get(
            "sampling_policy",
            "view_natural_stratified_v2",
        ),
        "source_validation_iou": source_metadata["validation_iou"],
        "transfer_sha256": transfer["sha256"],
    }


def _visual_hull(relative: str, path: Path, scene: str) -> dict[str, Any]:
    report = _read_canonical(path, f"{scene} visual-hull report")
    if report.get("scene") != scene or report.get("resolution") != 192:
        raise ContractError("visual-hull scene or resolution changed")
    geometry_error = report.get("geometry_error")
    if not isinstance(geometry_error, str) or not geometry_error:
        raise ContractError("visual-hull diagnostic must retain its geometry failure")
    train = _split(report.get("train"), f"{scene} visual-hull train")
    validation = _split(
        report.get("validation"),
        f"{scene} visual-hull validation",
    )
    return {
        "geometry_error": geometry_error,
        "path": relative,
        "sha256": sha256_file(path),
        "train_iou_mean": train["silhouette_iou_mean"],
        "validation_boundary_f_score_mean": validation[
            "boundary_f_score_mean"
        ],
        "validation_iou_mean": validation["silhouette_iou_mean"],
    }


def _full_candidate(relative: str, path: Path, scene: str) -> dict[str, Any]:
    audit = validate_scene_candidate_report(path)
    if audit.get("scene") != scene or audit.get("geometry_acceptance_ready") is True:
        raise ContractError("retained full candidate unexpectedly passed")
    report = _read_canonical(path, f"{scene} full candidate report")
    candidate = _object(report.get("candidate"), "retained full candidate")
    geometry = _object(candidate.get("geometry"), "retained candidate geometry")
    mesh = _object(geometry.get("mesh"), "retained candidate mesh")
    quality = _object(mesh.get("quality"), "retained candidate quality")
    train = _split(candidate.get("train"), f"{scene} candidate train")
    validation = _split(
        candidate.get("validation"),
        f"{scene} candidate validation",
    )
    return {
        "eikonal_abs_error_mean": quality["eikonal_abs_error_mean"],
        "failed_checks": audit["failed_checks"],
        "path": relative,
        "sha256": sha256_file(path),
        "train_iou_mean": train["silhouette_iou_mean"],
        "validation_boundary_f_score_mean": validation[
            "boundary_f_score_mean"
        ],
        "validation_iou_mean": validation["silhouette_iou_mean"],
    }


def _build_payload(spec_path: Path, workspace_root: Path) -> dict[str, Any]:
    spec = _read_canonical(spec_path, "remaining-scene disposition spec")
    if frozenset(spec) != SPEC_KEYS or spec.get("schema_version") != 1:
        raise ContractError("remaining-scene disposition spec schema changed")
    baseline_relative, baseline_path = _relative_path(
        spec.get("baseline_report"),
        workspace_root,
        "baseline report",
    )
    promotion_relative, promotion_path = _relative_path(
        spec.get("promotion_report"),
        workspace_root,
        "promotion report",
    )
    promotion = validate_multiscene_promotion(promotion_path)
    if (
        promotion.get("passed_scene_count") != 3
        or tuple(promotion.get("failed_scenes", ())) != RETAINED_SCENES
    ):
        raise ContractError("promotion no longer matches the retained scene set")
    baseline = _read_canonical(baseline_path, "baseline report")
    inputs = _object(baseline.get("inputs"), "baseline inputs")
    manifest_sha256 = inputs.get("dataset_manifest_sha256")
    if not isinstance(manifest_sha256, str):
        raise ContractError("baseline manifest hash is invalid")
    baseline_scenes = _object(baseline.get("scenes"), "baseline scenes")
    scene_specs = _object(spec.get("scenes"), "disposition scene specs")
    if tuple(sorted(scene_specs)) != RETAINED_SCENES:
        raise ContractError("disposition scenes changed")

    scenes: dict[str, Any] = {}
    for scene in RETAINED_SCENES:
        scene_spec = _object(
            scene_specs.get(scene),
            f"{scene} disposition spec",
            SCENE_SPEC_KEYS,
        )
        reason_code = scene_spec.get("reason_code")
        if not isinstance(reason_code, str) or not reason_code:
            raise ContractError("disposition reason code is invalid")
        baseline_scene = _object(
            baseline_scenes.get(scene),
            f"{scene} baseline scene",
        )
        baseline_gate = _object(baseline_scene.get("gate"), f"{scene} baseline gate")
        if baseline_gate.get("geometry_acceptance_ready") is not False:
            raise ContractError("retained baseline scene unexpectedly passed")
        baseline_geometry = _object(
            baseline_scene.get("geometry"),
            f"{scene} baseline geometry",
        )
        baseline_mesh = _object(
            baseline_geometry.get("mesh"),
            f"{scene} baseline mesh",
        )
        baseline_quality = _object(
            baseline_mesh.get("quality"),
            f"{scene} baseline quality",
        )
        baseline_train = _split(
            baseline_scene.get("train"),
            f"{scene} baseline train",
        )
        baseline_validation = _split(
            baseline_scene.get("validation"),
            f"{scene} baseline validation",
        )

        visual_relative, visual_path = _relative_path(
            scene_spec.get("visual_hull_report"),
            workspace_root,
            f"{scene} visual-hull report",
        )
        visual = _visual_hull(visual_relative, visual_path, scene)
        if visual["train_iou_mean"] >= baseline_train["silhouette_iou_mean"]:
            raise ContractError("visual-hull diagnostic no longer underperforms baseline")

        trial_values = scene_spec.get("trial_directories")
        if not isinstance(trial_values, list) or not trial_values:
            raise ContractError("retained scene must contain at least one trial")
        trials = []
        for index, value in enumerate(trial_values):
            relative, directory = _relative_path(
                value,
                workspace_root,
                f"{scene} trial {index}",
                directory=True,
            )
            trials.append(_trial(relative, directory, manifest_sha256))

        candidate_values = scene_spec.get("full_candidate_reports")
        if not isinstance(candidate_values, list):
            raise ContractError("full candidate report list is invalid")
        candidates = []
        for index, value in enumerate(candidate_values):
            relative, path = _relative_path(
                value,
                workspace_root,
                f"{scene} full candidate {index}",
            )
            candidates.append(_full_candidate(relative, path, scene))

        scenes[scene] = {
            "baseline": {
                "eikonal_abs_error_mean": baseline_quality[
                    "eikonal_abs_error_mean"
                ],
                "failed_checks": baseline_gate["failed_checks"],
                "train_iou_mean": baseline_train["silhouette_iou_mean"],
                "validation_boundary_f_score_mean": baseline_validation[
                    "boundary_f_score_mean"
                ],
                "validation_iou_mean": baseline_validation[
                    "silhouette_iou_mean"
                ],
            },
            "full_candidates": candidates,
            "reason_code": reason_code,
            "retained": True,
            "trials": trials,
            "visual_hull": visual,
        }

    return {
        "aggregate": {
            "disposition_complete": True,
            "geometry_acceptance_ready": False,
            "passed_scene_count": 3,
            "required_scene_count": 7,
            "retained_scene_count": len(RETAINED_SCENES),
            "retained_scenes": list(RETAINED_SCENES),
        },
        "baseline_report": baseline_relative,
        "baseline_report_sha256": sha256_file(baseline_path),
        "promotion_report": promotion_relative,
        "promotion_report_sha256": sha256_file(promotion_path),
        "scenes": scenes,
        "schema_version": SCHEMA_VERSION,
        "spec_path": spec_path.relative_to(workspace_root).as_posix(),
        "spec_sha256": sha256_file(spec_path),
    }


def write_remaining_scene_disposition(
    output: Path | str,
    *,
    spec: Path | str,
    workspace_root: Path | str,
) -> Path:
    output_path = Path(output).resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    root = Path(workspace_root).resolve(strict=True)
    spec_path = Path(spec).resolve(strict=True)
    if not spec_path.is_relative_to(root):
        raise ContractError("disposition spec is outside the workspace")
    payload = _build_payload(spec_path, root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_fsync(output_path, canonical_json_bytes(payload))
    return output_path


def validate_remaining_scene_disposition(path: Path | str) -> dict[str, Any]:
    resolved = Path(path).resolve(strict=True)
    report = _read_canonical(resolved, "remaining-scene disposition report")
    workspace_root = resolved.parent.parent
    spec_value = report.get("spec_path")
    _, spec_path = _relative_path(
        spec_value,
        workspace_root,
        "disposition spec",
    )
    expected = _build_payload(spec_path, workspace_root)
    if report != expected:
        raise ContractError("remaining-scene disposition evidence changed")
    aggregate = _object(report.get("aggregate"), "disposition aggregate")
    return {
        **aggregate,
        "report_path": str(resolved),
        "report_sha256": sha256_file(resolved),
        "schema_version": SCHEMA_VERSION,
    }
