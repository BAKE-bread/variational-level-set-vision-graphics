from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from gvls.engine.multiview import (
    ViewSilhouetteMetrics,
    summarize_silhouette_views,
)
from gvls.errors import ContractError
from gvls.engine.final_test import final_test_gate
from gvls.io import final_test_report
from gvls.io.atomic import canonical_json_bytes, sha256_file
from gvls.io.final_test_report import validate_final_test_report


def _summary(iou: float = 0.96, boundary: float = 0.93) -> dict[str, object]:
    return {
        "view_count": 200,
        "silhouette_iou_mean": iou,
        "boundary_f_score_mean": boundary,
    }


def _appearance(
    mae: float = 0.10,
    psnr: float = 16.0,
    gain: float = 5.5,
) -> dict[str, object]:
    return {
        "target_split": "test",
        "target_view_count": 200,
        "rgb_mae_srgb": mae,
        "rgb_psnr_srgb": psnr,
        "psnr_gain_over_fixed_material": gain,
    }


def test_final_test_gate_accepts_only_the_declared_test_contract() -> None:
    gate = final_test_gate(_summary(), _appearance())
    assert gate["release_ready"] is True
    assert gate["failed_checks"] == []
    assert gate["thresholds"]["required_view_count"] == 200


@pytest.mark.parametrize(
    ("summary", "appearance", "failed"),
    [
        (_summary(iou=0.949), _appearance(), "test_silhouette_iou_mean"),
        (_summary(boundary=0.919), _appearance(), "test_boundary_f_score_mean"),
        (_summary(), _appearance(mae=0.111), "test_appearance_rgb_mae"),
        (_summary(), _appearance(psnr=15.49), "test_appearance_rgb_psnr"),
        (
            _summary(),
            _appearance(gain=4.99),
            "test_appearance_psnr_gain_over_fixed",
        ),
    ],
)
def test_final_test_gate_rejects_each_quality_regression(
    summary: dict[str, object],
    appearance: dict[str, object],
    failed: str,
) -> None:
    gate = final_test_gate(summary, appearance)
    assert gate["release_ready"] is False
    assert failed in gate["failed_checks"]


def test_final_test_gate_rejects_non_finite_metrics() -> None:
    with pytest.raises(ContractError, match="finite"):
        final_test_gate(_summary(iou=float("nan")), _appearance())


def _metric(view_id: int) -> ViewSilhouetteMetrics:
    return ViewSilhouetteMetrics(
        view_id=view_id,
        silhouette_iou=0.96,
        silhouette_bce=0.02,
        boundary_precision=0.94,
        boundary_recall=0.93,
        boundary_f_score=0.93,
        boundary_chamfer_mean_pixels=0.4,
        boundary_chamfer_p95_pixels=1.2,
        foreground_fraction=0.30,
        predicted_foreground_fraction=0.30,
    )


def test_final_test_report_recomputes_summaries_and_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lineage_path = tmp_path / "release_lineage.json"
    lineage_path.write_bytes(b"lineage")
    quality_path = tmp_path / "geometry_quality.json"
    glb_path = tmp_path / "reconstructed.glb"
    manifest_path = tmp_path / "dataset_manifest.json"
    glb_path.write_bytes(b"glb")
    manifest_path.write_bytes(b"manifest")
    color_sha256 = "c" * 64
    quality_path.write_text(
        json.dumps(
            {
                "reconstruction": {
                    "asset": {
                        "export": {
                            "glb_vertex_color_sha256": color_sha256,
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    checkpoint_sha256 = "a" * 64
    lineage = {
        "report_path": str(lineage_path.resolve()),
        "report_sha256": sha256_file(lineage_path),
        "geometry_quality": {
            "path": str(quality_path.resolve()),
            "checkpoint": {"sha256": checkpoint_sha256},
            "assets": {
                "reconstructed": {
                    "glb_path": str(glb_path.resolve()),
                }
            },
        },
    }
    monkeypatch.setattr(
        final_test_report,
        "validate_release_lineage_report",
        lambda _: lineage,
    )
    views = tuple(_metric(index) for index in range(200))
    summary = asdict(
        summarize_silhouette_views(
            views,
            image_height=200,
            image_width=200,
            boundary_tolerance_pixels=2.0,
        )
    )
    appearance = {
        **_appearance(),
        "schema_version": 1,
        "sample_count": 1000,
        "visible_vertex_count": 500,
        "visible_vertex_fraction": 0.5,
        "fixed_material_rgb_mae_srgb": 0.25,
        "fixed_material_rgb_psnr_srgb": 10.5,
    }
    appearance["psnr_gain_over_fixed_material"] = (
        float(appearance["rgb_psnr_srgb"])
        - float(appearance["fixed_material_rgb_psnr_srgb"])
    )
    report = {
        "schema_version": 1,
        "evaluation_contract": {
            "appearance_input": "published_glb_quantized_linear_color_0",
            "boundary_tolerance_pixels": 2.0,
            "candidate_policy": "frozen_no_selection_no_update",
            "image_size": 200,
            "ray_batch_size": 8192,
            "scene": "lego",
            "target_split": "test",
            "view_count": 200,
        },
        "inputs": {
            "checkpoint_sha256": checkpoint_sha256,
            "dataset_manifest_path": str(manifest_path.resolve()),
            "dataset_manifest_sha256": sha256_file(manifest_path),
            "geometry_quality_path": str(quality_path.resolve()),
            "geometry_quality_sha256": sha256_file(quality_path),
            "release_lineage_path": str(lineage_path.resolve()),
            "release_lineage_sha256": sha256_file(lineage_path),
            "reconstructed_glb_path": str(glb_path.resolve()),
            "reconstructed_glb_sha256": sha256_file(glb_path),
            "reconstructed_glb_vertex_color_sha256": color_sha256,
        },
        "reconstruction": {
            "appearance": appearance,
            "appearance_runtime": {"elapsed_seconds": 1.0},
            "multiview": summary,
            "per_view": [asdict(view) for view in views],
            "runtime": {"elapsed_seconds": 2.0},
        },
        "edited_asset": {
            "metric_semantics": (
                "observation_retention_not_reconstruction_accuracy"
            ),
            "multiview_observation_retention": summary,
            "per_view_observation_retention": [asdict(view) for view in views],
            "runtime": {"elapsed_seconds": 2.0},
        },
        "gate": final_test_gate(summary, appearance),
        "device": "cpu",
        "cuda_device": None,
        "peak_memory_bytes": 0,
    }
    report_path = tmp_path / "final_test.json"
    report_path.write_bytes(canonical_json_bytes(report))
    validated = validate_final_test_report(report_path, lineage_path)
    assert validated["report_sha256"] == sha256_file(report_path)

    report["reconstruction"]["multiview"]["silhouette_iou_mean"] = 0.99
    report_path.write_bytes(canonical_json_bytes(report))
    with pytest.raises(ContractError, match="summary"):
        validate_final_test_report(report_path, lineage_path)
