from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from gvls.engine.multiscene_acceptance import (
    BATCH_SCENES,
    batch_geometry_gate,
    scene_geometry_gate,
)
from gvls.engine.multiview import (
    ViewSilhouetteMetrics,
    summarize_silhouette_views,
)
from gvls.errors import ContractError
from gvls.io import multiscene_report
from gvls.io.atomic import canonical_json_bytes, sha256_file
from gvls.io.multiscene_report import validate_multiscene_report


def _summary(iou: float = 0.99, boundary: float = 0.94) -> dict[str, object]:
    return {
        "boundary_f_score_mean": boundary,
        "silhouette_iou_mean": iou,
        "view_count": 100,
    }


def _geometry(eikonal: float = 0.10) -> dict[str, object]:
    return {
        "boundary_minimum": 0.04,
        "boundary_minimum_voxels": 3.0,
        "mesh": {
            "face_count": 200,
            "vertex_count": 102,
            "quality": {
                "eikonal_abs_error_mean": eikonal,
                "normal_alignment_mean": 0.98,
                "surface_vertex_abs_sdf_max_voxels": 0.08,
            },
            "topology": {
                "cavity_shells": 0,
                "outward": True,
                "watertight": True,
                "winding_consistent": True,
            },
        },
        "sanitization": {},
    }


def _lineage() -> dict[str, object]:
    return {
        "candidate_checkpoint": {
            "metadata": {
                "global_iteration": 14000,
                "grid_resolution": 192,
                "stage_iteration": 8000,
            },
            "path": "candidate.safetensors",
            "role": "latest",
        },
        "history_contract_valid": True,
        "validation_selected_checkpoint": {
            "metadata": {
                "global_iteration": 12000,
                "grid_resolution": 192,
                "stage_iteration": 6000,
            },
            "role": "best",
        },
    }


def test_scene_and_batch_gate_accept_fixed_contract() -> None:
    gate = scene_geometry_gate(_summary(), _summary(), _geometry(), _lineage())
    assert gate["geometry_acceptance_ready"] is True
    aggregate = batch_geometry_gate({scene: gate for scene in BATCH_SCENES})
    assert aggregate == {
        "failed_scenes": [],
        "geometry_acceptance_ready": True,
        "passed_scene_count": 7,
        "required_scene_count": 7,
    }


def test_scene_gate_accepts_audited_completed_configuration_transfer() -> None:
    lineage = _lineage()
    lineage["candidate_checkpoint"]["metadata"] = {
        "global_iteration": 14100,
        "grid_resolution": 192,
        "stage_iteration": 8100,
    }
    lineage["validation_selected_checkpoint"]["metadata"] = {
        "global_iteration": 14100,
        "grid_resolution": 192,
        "stage_iteration": 8100,
    }
    lineage["derived_completion_valid"] = True
    lineage["configuration_transfer"] = {
        "record": {
            "source": {
                "checkpoint_metadata": {
                    "global_iteration": 14000,
                }
            }
        }
    }
    gate = scene_geometry_gate(_summary(), _summary(), _geometry(), lineage)
    assert gate["geometry_acceptance_ready"] is True


@pytest.mark.parametrize(
    ("train", "validation", "geometry", "failed"),
    [
        (_summary(iou=0.979), _summary(), _geometry(), "train_silhouette_iou_mean"),
        (
            _summary(),
            _summary(iou=0.949),
            _geometry(),
            "validation_silhouette_iou_mean",
        ),
        (
            _summary(),
            _summary(boundary=0.919),
            _geometry(),
            "validation_boundary_f_score_mean",
        ),
        (_summary(), _summary(), _geometry(eikonal=0.151), "eikonal_abs_error_mean"),
    ],
)
def test_scene_gate_rejects_quality_regressions(
    train: dict[str, object],
    validation: dict[str, object],
    geometry: dict[str, object],
    failed: str,
) -> None:
    gate = scene_geometry_gate(train, validation, geometry, _lineage())
    assert gate["geometry_acceptance_ready"] is False
    assert failed in gate["failed_checks"]


def test_scene_gate_rejects_nonfinite_metric() -> None:
    with pytest.raises(ContractError, match="finite"):
        scene_geometry_gate(
            _summary(iou=float("nan")),
            _summary(),
            _geometry(),
            _lineage(),
        )


def _view(view_id: int) -> ViewSilhouetteMetrics:
    return ViewSilhouetteMetrics(
        view_id=view_id,
        silhouette_iou=0.99,
        silhouette_bce=0.01,
        boundary_precision=0.95,
        boundary_recall=0.94,
        boundary_f_score=0.94,
        boundary_chamfer_mean_pixels=0.3,
        boundary_chamfer_p95_pixels=1.0,
        foreground_fraction=0.25,
        predicted_foreground_fraction=0.25,
    )


def _full_summary(views: tuple[ViewSilhouetteMetrics, ...]) -> dict[str, object]:
    return asdict(
        summarize_silhouette_views(
            views,
            image_height=200,
            image_width=200,
            boundary_tolerance_pixels=2.0,
        )
    )


def test_multiscene_report_recomputes_summaries_and_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "base.yaml"
    manifest_path = tmp_path / "manifest.json"
    dataset_root = tmp_path / "dataset"
    training_root = tmp_path / "training"
    config_path.write_text("config", encoding="utf-8")
    manifest_path.write_text("manifest", encoding="utf-8")
    dataset_root.mkdir()
    training_root.mkdir()
    lineage = _lineage()
    monkeypatch.setattr(
        multiscene_report,
        "audit_training_lineage",
        lambda *_args, **_kwargs: lineage,
    )

    class _Store:
        def load(self, *_args: object, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                payload=SimpleNamespace(phi=object()),
                metadata=SimpleNamespace(grid_resolution=192),
            )

    monkeypatch.setattr(multiscene_report, "CheckpointStore", _Store)
    monkeypatch.setattr(
        multiscene_report,
        "prepare_frozen_geometry",
        lambda *_args: SimpleNamespace(evidence=_geometry()),
    )
    views = tuple(_view(index) for index in range(100))
    summary = _full_summary(views)
    split = {
        "per_view": [asdict(view) for view in views],
        "runtime": {"elapsed_seconds": 1.0},
        "summary": summary,
    }
    scene_gate = scene_geometry_gate(summary, summary, _geometry(), lineage)
    scenes = {
        scene: {
            "gate": scene_gate,
            "geometry": _geometry(),
            "train": split,
            "training_lineage": lineage,
            "validation": split,
        }
        for scene in BATCH_SCENES
    }
    aggregate = batch_geometry_gate({scene: scene_gate for scene in BATCH_SCENES})
    report = {
        "aggregate_gate": aggregate,
        "cuda_device": None,
        "device": "cpu",
        "evaluation_contract": multiscene_report.evaluation_contract(),
        "inputs": {
            "config_path": str(config_path.resolve()),
            "config_sha256": sha256_file(config_path),
            "dataset_manifest_path": str(manifest_path.resolve()),
            "dataset_manifest_sha256": sha256_file(manifest_path),
            "dataset_root": str(dataset_root.resolve()),
            "training_root": str(training_root.resolve()),
        },
        "peak_memory_bytes": 0,
        "scenes": scenes,
        "schema_version": 2,
    }
    report_path = tmp_path / "multiscene.json"
    report_path.write_bytes(canonical_json_bytes(report))
    validated = validate_multiscene_report(report_path)
    assert validated["geometry_acceptance_ready"] is True
    assert validated["report_sha256"] == sha256_file(report_path)

    report["scenes"]["chair"]["validation"]["summary"][
        "silhouette_iou_mean"
    ] = 0.5
    report_path.write_bytes(canonical_json_bytes(report))
    with pytest.raises(ContractError, match="summary"):
        validate_multiscene_report(report_path)


def _training_record(global_iteration: int) -> dict[str, object]:
    resolution, stage = multiscene_report._schedule_position(global_iteration)
    return {
        "boundary_distance": 0.01,
        "boundary_minimum": 0.04,
        "boundary_projected_voxels": 0,
        "box_boundary": 0.0,
        "drlse": 0.1,
        "eikonal": 0.1,
        "global_iteration": global_iteration,
        "gradient_norm": 0.1,
        "implementation_version": "gvls-engine-v6",
        "iteration": stage,
        "resolution": resolution,
        "sampling_foreground_fraction": 0.2,
        "sampling_policy": "view_natural_stratified_v2",
        "silhouette_bce": 0.1,
        "surface_area": 1.0,
        "total": 0.1,
    }


def _validation_record(event_index: int) -> dict[str, object]:
    global_iteration = event_index * 100
    resolution, stage = multiscene_report._schedule_position(global_iteration)
    is_best = event_index in {1, 21, 61, 140}
    digest = f"{event_index:064x}"[-64:]
    return {
        "best_tensor_sha256": digest if is_best else None,
        "foreground_fraction": 0.2,
        "global_iteration": global_iteration,
        "implementation_version": "gvls-engine-v6",
        "is_best": is_best,
        "latest_tensor_sha256": digest,
        "ray_count": 8192,
        "resolution": resolution,
        "sampling_foreground_fraction": 0.2,
        "sampling_policy": "view_natural_stratified_v2",
        "silhouette_bce": 0.1,
        "silhouette_iou": 0.9,
        "stage_iteration": stage,
        "valid_fraction": 0.95,
    }


def test_metric_history_audit_rejects_schedule_drift(tmp_path: Path) -> None:
    training_path = tmp_path / "training.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    training_path.write_text(
        "\n".join(
            json.dumps(_training_record(index), sort_keys=True)
            for index in range(1, 14001)
        )
        + "\n",
        encoding="utf-8",
    )
    validation_path.write_text(
        "\n".join(
            json.dumps(_validation_record(index), sort_keys=True)
            for index in range(1, 141)
        )
        + "\n",
        encoding="utf-8",
    )
    assert multiscene_report._audit_training_metrics(training_path)[
        "event_count"
    ] == 14000
    assert multiscene_report._audit_validation_metrics(validation_path)[
        "event_count"
    ] == 140

    records = training_path.read_text(encoding="utf-8").splitlines()
    changed = json.loads(records[6000])
    changed["resolution"] = 128
    records[6000] = json.dumps(changed, sort_keys=True)
    training_path.write_text("\n".join(records) + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="schedule"):
        multiscene_report._audit_training_metrics(training_path)
