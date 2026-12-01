"""Training-lineage inspection and read-only validation for batch geometry reports."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gvls.data.training import NATURAL_SAMPLING_POLICY, SAMPLING_POLICIES
from gvls.engine.multiscene_acceptance import (
    BATCH_SCENES,
    batch_geometry_gate,
    prepare_frozen_geometry,
    scene_geometry_gate,
)
from gvls.engine.multiview import (
    ViewSilhouetteMetrics,
    summarize_silhouette_views,
)
from gvls.errors import ContractError
from gvls.io.atomic import canonical_json_bytes, sha256_file
from gvls.io.checkpoint import CheckpointMetadata, CheckpointStore
from gvls.io.configuration_transfer import audit_configuration_transfer

SCHEMA_VERSION = 2
IMPLEMENTATION_VERSION = "gvls-engine-v6"
SAMPLING_POLICY = NATURAL_SAMPLING_POLICY
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
TRAINING_EVENT_COUNT = 14000
VALIDATION_EVENT_COUNT = 140
_TRAINING_KEYS = frozenset(
    {
        "boundary_distance",
        "boundary_minimum",
        "boundary_projected_voxels",
        "box_boundary",
        "drlse",
        "eikonal",
        "global_iteration",
        "gradient_norm",
        "implementation_version",
        "iteration",
        "resolution",
        "sampling_foreground_fraction",
        "sampling_policy",
        "silhouette_bce",
        "surface_area",
        "total",
    }
)
_VALIDATION_KEYS = frozenset(
    {
        "best_tensor_sha256",
        "foreground_fraction",
        "global_iteration",
        "implementation_version",
        "is_best",
        "latest_tensor_sha256",
        "ray_count",
        "resolution",
        "sampling_foreground_fraction",
        "sampling_policy",
        "silhouette_bce",
        "silhouette_iou",
        "stage_iteration",
        "valid_fraction",
    }
)
_ROOT_KEYS = frozenset(
    {
        "aggregate_gate",
        "cuda_device",
        "device",
        "evaluation_contract",
        "inputs",
        "peak_memory_bytes",
        "scenes",
        "schema_version",
    }
)
_SCENE_KEYS = frozenset(
    {"gate", "geometry", "train", "training_lineage", "validation"}
)
_SPLIT_KEYS = frozenset({"per_view", "runtime", "summary"})


def evaluation_contract() -> dict[str, Any]:
    return {
        "boundary_tolerance_pixels": 2.0,
        "candidate_policy": (
            "completed_latest_no_selection_full_budget"
        ),
        "geometry_only": True,
        "image_size": 200,
        "ray_batch_size": 8192,
        "scenes": list(BATCH_SCENES),
        "target_splits": ["train", "val"],
        "training_schedule": [
            {"iterations": 2000, "resolution": 64},
            {"iterations": 4000, "resolution": 128},
            {"iterations": 8000, "resolution": 192},
        ],
        "view_count_per_split": 100,
    }


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _object(
    value: object,
    name: str,
    keys: frozenset[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(value, dict) or (
        keys is not None and frozenset(value) != keys
    ):
        raise ContractError(f"{name} fields do not match the fixed schema")
    return value


def _finite(value: object, name: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ContractError(f"{name} must be finite")
    return float(value)


def _sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ContractError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _read_json_line(raw: str, name: str) -> dict[str, Any]:
    try:
        value = json.loads(raw, object_pairs_hook=_reject_duplicate_pairs)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot decode {name}") from exc
    return _object(value, name)


def _validate_finite_values(record: dict[str, Any], name: str) -> None:
    for key, value in record.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ContractError(f"{name}.{key} must be finite")


def _schedule_position(global_iteration: int) -> tuple[int, int]:
    if global_iteration <= 2000:
        return 64, global_iteration
    if global_iteration <= 6000:
        return 128, global_iteration - 2000
    return 192, global_iteration - 6000


def _audit_training_metrics(path: Path) -> dict[str, Any]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ContractError("cannot read training metrics") from exc
    if len(lines) != TRAINING_EVENT_COUNT or any(not line for line in lines):
        raise ContractError("training metrics must contain exactly 14000 records")
    last: dict[str, Any] | None = None
    for global_iteration, raw in enumerate(lines, start=1):
        record = _read_json_line(raw, f"training metrics line {global_iteration}")
        if frozenset(record) != _TRAINING_KEYS:
            raise ContractError("training metric fields do not match schema")
        _validate_finite_values(record, "training metric")
        resolution, stage_iteration = _schedule_position(global_iteration)
        if (
            record.get("global_iteration") != global_iteration
            or record.get("iteration") != stage_iteration
            or record.get("resolution") != resolution
            or record.get("implementation_version") != IMPLEMENTATION_VERSION
            or record.get("sampling_policy") != SAMPLING_POLICY
            or not isinstance(record.get("boundary_projected_voxels"), int)
            or isinstance(record.get("boundary_projected_voxels"), bool)
            or int(record["boundary_projected_voxels"]) < 0
        ):
            raise ContractError("training metric schedule or policy changed")
        last = record
    assert last is not None
    return {
        "event_count": len(lines),
        "first_global_iteration": 1,
        "last_global_iteration": TRAINING_EVENT_COUNT,
        "last_record": last,
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
    }


def _audit_validation_metrics(path: Path) -> dict[str, Any]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ContractError("cannot read validation metrics") from exc
    if len(lines) != VALIDATION_EVENT_COUNT or any(not line for line in lines):
        raise ContractError("validation metrics must contain exactly 140 records")
    last: dict[str, Any] | None = None
    final_scale_best: dict[str, Any] | None = None
    for event_index, raw in enumerate(lines, start=1):
        global_iteration = event_index * 100
        record = _read_json_line(raw, f"validation metrics line {event_index}")
        if frozenset(record) != _VALIDATION_KEYS:
            raise ContractError("validation metric fields do not match schema")
        _validate_finite_values(record, "validation metric")
        resolution, stage_iteration = _schedule_position(global_iteration)
        if (
            record.get("global_iteration") != global_iteration
            or record.get("stage_iteration") != stage_iteration
            or record.get("resolution") != resolution
            or record.get("implementation_version") != IMPLEMENTATION_VERSION
            or record.get("sampling_policy") != SAMPLING_POLICY
            or record.get("ray_count") != 8192
            or not isinstance(record.get("is_best"), bool)
        ):
            raise ContractError("validation metric schedule or policy changed")
        _sha256(record.get("latest_tensor_sha256"), "latest tensor hash")
        if record["is_best"]:
            _sha256(record.get("best_tensor_sha256"), "best tensor hash")
            if resolution == 192:
                final_scale_best = record
        elif record.get("best_tensor_sha256") is not None:
            raise ContractError("non-best validation event contains a best hash")
        last = record
    if last is None or final_scale_best is None:
        raise ContractError("validation history lacks a final-scale best checkpoint")
    return {
        "event_count": len(lines),
        "final_scale_best_record": final_scale_best,
        "first_global_iteration": 100,
        "last_global_iteration": TRAINING_EVENT_COUNT,
        "last_record": last,
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
    }


def _checkpoint(
    path: Path,
    role: str,
    config_sha256: str,
    manifest_sha256: str,
) -> dict[str, Any]:
    loaded = CheckpointStore().load(
        path,
        device="cpu",
        expected_config_sha256=config_sha256,
        expected_dataset_manifest_sha256=manifest_sha256,
    )
    return {
        "metadata": asdict(loaded.metadata),
        "path": str(path.resolve()),
        "role": role,
        "sha256": sha256_file(path),
    }


def _metadata(record: dict[str, Any]) -> CheckpointMetadata:
    try:
        return CheckpointMetadata(**_object(record.get("metadata"), "metadata"))
    except TypeError as exc:
        raise ContractError("checkpoint metadata fields are invalid") from exc


def audit_training_lineage(
    scene_directory: Path | str,
    *,
    config_sha256: str,
    manifest_sha256: str,
) -> dict[str, Any]:
    """Validate tensors, sidecars, archives, and every scheduled metric record."""

    directory = Path(scene_directory).resolve(strict=True)
    if not directory.is_dir():
        raise ContractError("scene training directory must be a directory")
    _sha256(config_sha256, "config_sha256")
    _sha256(manifest_sha256, "manifest_sha256")
    selected = _checkpoint(
        directory / "best.safetensors",
        "best",
        config_sha256,
        manifest_sha256,
    )
    candidate = _checkpoint(
        directory / "latest.safetensors",
        "latest",
        config_sha256,
        manifest_sha256,
    )
    scale_64 = _checkpoint(
        directory / "scale_64_final.safetensors",
        "scale_64_final",
        config_sha256,
        manifest_sha256,
    )
    scale_128 = _checkpoint(
        directory / "scale_128_final.safetensors",
        "scale_128_final",
        config_sha256,
        manifest_sha256,
    )
    training = _audit_training_metrics(directory / "training_metrics.jsonl")
    validation = _audit_validation_metrics(directory / "validation_metrics.jsonl")
    selected_metadata = _metadata(selected)
    candidate_metadata = _metadata(candidate)
    scale_64_metadata = _metadata(scale_64)
    scale_128_metadata = _metadata(scale_128)
    last_validation = validation["last_record"]
    best_validation = validation["final_scale_best_record"]
    if (
        candidate_metadata.implementation_version != IMPLEMENTATION_VERSION
        or candidate_metadata.grid_resolution != 192
        or candidate_metadata.stage_iteration != 8000
        or candidate_metadata.global_iteration != 14000
        or last_validation.get("latest_tensor_sha256")
        != candidate_metadata.tensor_sha256
        or last_validation.get("silhouette_iou")
        != candidate_metadata.validation_iou
    ):
        raise ContractError("latest checkpoint does not close the fixed schedule")
    if (
        selected_metadata.implementation_version != IMPLEMENTATION_VERSION
        or selected_metadata.grid_resolution != 192
        or best_validation.get("best_tensor_sha256")
        != selected_metadata.tensor_sha256
        or best_validation.get("global_iteration")
        != selected_metadata.global_iteration
        or best_validation.get("stage_iteration")
        != selected_metadata.stage_iteration
        or best_validation.get("silhouette_iou")
        != selected_metadata.validation_iou
    ):
        raise ContractError("best checkpoint does not match final-scale selection")
    if (
        scale_64_metadata.grid_resolution != 64
        or scale_64_metadata.stage_iteration != 2000
        or scale_64_metadata.global_iteration != 2000
        or scale_128_metadata.grid_resolution != 128
        or scale_128_metadata.stage_iteration != 4000
        or scale_128_metadata.global_iteration != 6000
    ):
        raise ContractError("scale archives do not match the fixed schedule")
    return {
        "candidate_checkpoint": candidate,
        "directory": str(directory),
        "history_contract_valid": True,
        "scale_archives": {"128": scale_128, "64": scale_64},
        "training_metrics": training,
        "validation_selected_checkpoint": selected,
        "validation_metrics": validation,
    }


def _audit_derived_training_metrics(
    path: Path,
    *,
    first_global_iteration: int,
    last_global_iteration: int,
    first_stage_iteration: int,
    sampling_policy: str,
) -> dict[str, Any]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ContractError("cannot read derived training metrics") from exc
    expected_count = last_global_iteration - first_global_iteration + 1
    if len(lines) != expected_count or any(not line for line in lines):
        raise ContractError("derived training metric count changed")
    last: dict[str, Any] | None = None
    for offset, raw in enumerate(lines):
        global_iteration = first_global_iteration + offset
        stage_iteration = first_stage_iteration + offset
        record = _read_json_line(raw, f"derived training line {offset + 1}")
        if frozenset(record) != _TRAINING_KEYS:
            raise ContractError("derived training metric fields changed")
        _validate_finite_values(record, "derived training metric")
        if (
            record.get("global_iteration") != global_iteration
            or record.get("iteration") != stage_iteration
            or record.get("resolution") != 192
            or record.get("implementation_version") != IMPLEMENTATION_VERSION
            or record.get("sampling_policy") != sampling_policy
            or not isinstance(record.get("boundary_projected_voxels"), int)
            or isinstance(record.get("boundary_projected_voxels"), bool)
            or int(record["boundary_projected_voxels"]) < 0
        ):
            raise ContractError("derived training schedule or policy changed")
        last = record
    assert last is not None
    return {
        "event_count": expected_count,
        "first_global_iteration": first_global_iteration,
        "last_global_iteration": last_global_iteration,
        "last_record": last,
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
    }


def _audit_derived_validation_metrics(
    path: Path,
    *,
    source_global_iteration: int,
    source_stage_iteration: int,
    target_global_iteration: int,
    sampling_policy: str,
) -> dict[str, Any]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ContractError("cannot read derived validation metrics") from exc
    expected_globals = list(
        range(
            source_global_iteration + 100,
            target_global_iteration + 1,
            100,
        )
    )
    if len(lines) != len(expected_globals) or any(not line for line in lines):
        raise ContractError("derived validation metric count changed")
    last: dict[str, Any] | None = None
    best: dict[str, Any] | None = None
    for index, (global_iteration, raw) in enumerate(
        zip(expected_globals, lines, strict=True),
        start=1,
    ):
        record = _read_json_line(raw, f"derived validation line {index}")
        if frozenset(record) != _VALIDATION_KEYS:
            raise ContractError("derived validation metric fields changed")
        _validate_finite_values(record, "derived validation metric")
        stage_iteration = (
            source_stage_iteration
            + global_iteration
            - source_global_iteration
        )
        if (
            record.get("global_iteration") != global_iteration
            or record.get("stage_iteration") != stage_iteration
            or record.get("resolution") != 192
            or record.get("implementation_version") != IMPLEMENTATION_VERSION
            or record.get("sampling_policy") != sampling_policy
            or record.get("ray_count") != 8192
            or not isinstance(record.get("is_best"), bool)
        ):
            raise ContractError("derived validation schedule or policy changed")
        _sha256(record.get("latest_tensor_sha256"), "derived latest hash")
        if record["is_best"]:
            _sha256(record.get("best_tensor_sha256"), "derived best hash")
            best = record
        elif record.get("best_tensor_sha256") is not None:
            raise ContractError("derived non-best event contains a best hash")
        last = record
    if last is None or best is None:
        raise ContractError("derived validation history lacks a best checkpoint")
    return {
        "event_count": len(lines),
        "final_scale_best_record": best,
        "first_global_iteration": expected_globals[0],
        "last_global_iteration": expected_globals[-1],
        "last_record": last,
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
    }


def audit_derived_training_lineage(
    scene_directory: Path | str,
    *,
    manifest_sha256: str,
) -> dict[str, Any]:
    """Inspect a completed final-scale derivation and its full source lineage."""

    directory = Path(scene_directory).resolve(strict=True)
    transfer_path = directory / "configuration_transfer.json"
    transfer = audit_configuration_transfer(transfer_path)
    if transfer.get("dataset_manifest_sha256") != manifest_sha256:
        raise ContractError("derived lineage dataset manifest changed")
    source = _object(transfer.get("source"), "derived source")
    target = _object(transfer.get("target"), "derived target")
    sampling_policy = target.get(
        "sampling_policy",
        NATURAL_SAMPLING_POLICY,
    )
    if sampling_policy not in SAMPLING_POLICIES:
        raise ContractError("derived target sampling policy changed")
    source_checkpoint_path = Path(str(source.get("checkpoint_path"))).resolve(
        strict=True
    )
    source_lineage = audit_training_lineage(
        source_checkpoint_path.parent,
        config_sha256=str(source.get("config_sha256")),
        manifest_sha256=manifest_sha256,
    )
    source_candidate = _object(
        source_lineage.get("candidate_checkpoint"),
        "derived source candidate",
    )
    if (
        Path(str(source_candidate.get("path"))).resolve(strict=True)
        != source_checkpoint_path
        or source_candidate.get("sha256") != source.get("checkpoint_sha256")
    ):
        raise ContractError("derived source is not the completed latest checkpoint")
    schedule = target.get("scale_schedule")
    if not isinstance(schedule, list) or len(schedule) != 3:
        raise ContractError("derived target schedule changed")
    final_spec = _object(schedule[-1], "derived final scale")
    if final_spec.get("resolution") != 192:
        raise ContractError("derived target must finish at 192 cubed")
    target_stage_iteration = final_spec.get("iterations")
    if (
        not isinstance(target_stage_iteration, int)
        or isinstance(target_stage_iteration, bool)
        or target_stage_iteration <= 8000
        or target_stage_iteration % 100 != 0
    ):
        raise ContractError("derived final iteration budget is invalid")
    source_metadata = _metadata(source_candidate)
    target_global_iteration = (
        source_metadata.global_iteration
        + target_stage_iteration
        - source_metadata.stage_iteration
    )
    target_config_hash = _sha256(
        target.get("config_sha256"),
        "derived target config hash",
    )
    candidate = _checkpoint(
        directory / "latest.safetensors",
        "latest",
        target_config_hash,
        manifest_sha256,
    )
    selected = _checkpoint(
        directory / "best.safetensors",
        "best",
        target_config_hash,
        manifest_sha256,
    )
    candidate_metadata = _metadata(candidate)
    selected_metadata = _metadata(selected)
    training = _audit_derived_training_metrics(
        directory / "training_metrics.jsonl",
        first_global_iteration=source_metadata.global_iteration + 1,
        last_global_iteration=target_global_iteration,
        first_stage_iteration=source_metadata.stage_iteration + 1,
        sampling_policy=sampling_policy,
    )
    validation = _audit_derived_validation_metrics(
        directory / "validation_metrics.jsonl",
        source_global_iteration=source_metadata.global_iteration,
        source_stage_iteration=source_metadata.stage_iteration,
        target_global_iteration=target_global_iteration,
        sampling_policy=sampling_policy,
    )
    last_validation = validation["last_record"]
    best_validation = validation["final_scale_best_record"]
    if (
        candidate_metadata.implementation_version != IMPLEMENTATION_VERSION
        or candidate_metadata.grid_resolution != 192
        or candidate_metadata.stage_iteration != target_stage_iteration
        or candidate_metadata.global_iteration != target_global_iteration
        or last_validation.get("latest_tensor_sha256")
        != candidate_metadata.tensor_sha256
        or last_validation.get("silhouette_iou")
        != candidate_metadata.validation_iou
    ):
        raise ContractError("derived latest checkpoint does not close its schedule")
    if (
        selected_metadata.implementation_version != IMPLEMENTATION_VERSION
        or selected_metadata.grid_resolution != 192
        or best_validation.get("best_tensor_sha256")
        != selected_metadata.tensor_sha256
        or best_validation.get("global_iteration")
        != selected_metadata.global_iteration
        or best_validation.get("silhouette_iou")
        != selected_metadata.validation_iou
    ):
        raise ContractError("derived best checkpoint does not match selection")
    return {
        "candidate_checkpoint": candidate,
        "configuration_transfer": {
            "path": str(transfer_path.resolve()),
            "record": transfer,
            "sha256": sha256_file(transfer_path),
        },
        "derived_completion_valid": True,
        "directory": str(directory),
        "history_contract_valid": True,
        "scale_archives": source_lineage["scale_archives"],
        "source_training_lineage": source_lineage,
        "training_metrics": training,
        "validation_selected_checkpoint": selected,
        "validation_metrics": validation,
    }


def _views(value: object, name: str) -> tuple[ViewSilhouetteMetrics, ...]:
    if not isinstance(value, list) or len(value) != 100:
        raise ContractError(f"{name} must contain exactly 100 views")
    views: list[ViewSilhouetteMetrics] = []
    for index, item in enumerate(value):
        try:
            view = ViewSilhouetteMetrics(**_object(item, f"{name}[{index}]"))
        except TypeError as exc:
            raise ContractError(f"{name}[{index}] fields are invalid") from exc
        for field, field_value in asdict(view).items():
            _finite(field_value, f"{name}[{index}].{field}")
        views.append(view)
    if [view.view_id for view in views] != list(range(100)):
        raise ContractError(f"{name} view ids must equal 0..99")
    return tuple(views)


def _summary(views: tuple[ViewSilhouetteMetrics, ...]) -> dict[str, Any]:
    return asdict(
        summarize_silhouette_views(
            views,
            image_height=200,
            image_width=200,
            boundary_tolerance_pixels=2.0,
        )
    )


def _split(value: object, name: str) -> dict[str, Any]:
    split = _object(value, name, _SPLIT_KEYS)
    runtime = _object(
        split.get("runtime"),
        f"{name} runtime",
        frozenset({"elapsed_seconds"}),
    )
    if _finite(runtime.get("elapsed_seconds"), "elapsed_seconds") < 0.0:
        raise ContractError("split elapsed_seconds must be non-negative")
    views = _views(split.get("per_view"), f"{name} per_view")
    expected_summary = _summary(views)
    if split.get("summary") != expected_summary:
        raise ContractError(f"{name} summary does not reproduce")
    return expected_summary


def _read_report(path: Path | str) -> tuple[Path, bytes, dict[str, Any]]:
    try:
        resolved = Path(path).resolve(strict=True)
        raw = resolved.read_bytes()
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pairs,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("cannot read multiscene report") from exc
    report = _object(value, "multiscene report", _ROOT_KEYS)
    if raw != canonical_json_bytes(report):
        raise ContractError("multiscene report is not canonical JSON")
    return resolved, raw, report


def validate_multiscene_report(path: Path | str) -> dict[str, Any]:
    """Rehash all training inputs and recompute report summaries and mesh evidence."""

    report_path, _, report = _read_report(path)
    if report.get("schema_version") != SCHEMA_VERSION:
        raise ContractError("multiscene report schema is incompatible")
    if report.get("evaluation_contract") != evaluation_contract():
        raise ContractError("multiscene evaluation contract changed")
    inputs = _object(
        report.get("inputs"),
        "multiscene inputs",
        frozenset(
            {
                "config_path",
                "config_sha256",
                "dataset_manifest_path",
                "dataset_manifest_sha256",
                "dataset_root",
                "training_root",
            }
        ),
    )
    config_path = Path(str(inputs.get("config_path"))).resolve(strict=True)
    manifest_path = Path(str(inputs.get("dataset_manifest_path"))).resolve(
        strict=True
    )
    dataset_root = Path(str(inputs.get("dataset_root"))).resolve(strict=True)
    training_root = Path(str(inputs.get("training_root"))).resolve(strict=True)
    config_hash = _sha256(inputs.get("config_sha256"), "config hash")
    manifest_hash = _sha256(
        inputs.get("dataset_manifest_sha256"), "manifest hash"
    )
    if (
        not config_path.is_file()
        or not manifest_path.is_file()
        or not dataset_root.is_dir()
        or not training_root.is_dir()
        or sha256_file(config_path) != config_hash
        or sha256_file(manifest_path) != manifest_hash
    ):
        raise ContractError("multiscene input path or hash changed")
    scenes = _object(report.get("scenes"), "multiscene scenes")
    if tuple(sorted(scenes)) != tuple(sorted(BATCH_SCENES)):
        raise ContractError("multiscene report scene set changed")

    gates: dict[str, dict[str, Any]] = {}
    for scene_name in BATCH_SCENES:
        scene = _object(scenes.get(scene_name), scene_name, _SCENE_KEYS)
        expected_lineage = audit_training_lineage(
            training_root / scene_name,
            config_sha256=config_hash,
            manifest_sha256=manifest_hash,
        )
        if scene.get("training_lineage") != expected_lineage:
            raise ContractError(f"{scene_name} training lineage changed")
        candidate = _object(
            expected_lineage.get("candidate_checkpoint"),
            f"{scene_name} candidate",
        )
        loaded = CheckpointStore().load(
            str(candidate.get("path")),
            device="cpu",
            expected_config_sha256=config_hash,
            expected_dataset_manifest_sha256=manifest_hash,
        )
        geometry = prepare_frozen_geometry(
            loaded.payload.phi,
            loaded.metadata.grid_resolution,
        ).evidence
        if scene.get("geometry") != geometry:
            raise ContractError(f"{scene_name} geometry evidence changed")
        train_summary = _split(scene.get("train"), f"{scene_name} train")
        validation_summary = _split(
            scene.get("validation"), f"{scene_name} validation"
        )
        gate = scene_geometry_gate(
            train_summary,
            validation_summary,
            geometry,
            expected_lineage,
        )
        if scene.get("gate") != gate:
            raise ContractError(f"{scene_name} gate does not reproduce")
        gates[scene_name] = gate
    aggregate = batch_geometry_gate(gates)
    if report.get("aggregate_gate") != aggregate:
        raise ContractError("multiscene aggregate gate does not reproduce")
    if not isinstance(report.get("device"), str):
        raise ContractError("multiscene device must be a string")
    cuda_device = report.get("cuda_device")
    if cuda_device is not None and not isinstance(cuda_device, str):
        raise ContractError("multiscene cuda_device must be null or a string")
    peak = report.get("peak_memory_bytes")
    if not isinstance(peak, int) or isinstance(peak, bool) or peak < 0:
        raise ContractError("multiscene peak memory must be non-negative")
    return {
        **aggregate,
        "report_path": str(report_path),
        "report_sha256": sha256_file(report_path),
        "schema_version": SCHEMA_VERSION,
    }
