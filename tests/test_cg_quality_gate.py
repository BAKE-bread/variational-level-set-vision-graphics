from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("skimage")

from scripts.validate_stage_g_quality import _gate


def _passing_summary() -> dict[str, float]:
    return {
        "boundary_f_score_mean": 0.97,
        "silhouette_iou_mean": 0.98,
    }


def _passing_asset() -> dict[str, object]:
    return {
        "mesh_sdf_quality": {
            "eikonal_abs_error_mean": 0.09,
            "normal_alignment_mean": 1.0,
            "surface_vertex_abs_sdf_max_voxels": 0.1,
        },
        "export": {
            "vertex_color_mode": "multi_view_linear",
            "glb_vertex_color_sha256": "a" * 64,
            "topology": {
                "watertight": True,
                "winding_consistent": True,
                "outward": True,
                "cavity_shells": 0,
            }
        },
    }


def _passing_appearance_bake() -> dict[str, float | int]:
    return {
        "observed_surface_area_fraction": 0.70,
        "observed_vertex_fraction": 0.71,
        "source_view_count": 100,
    }


def _passing_appearance_validation() -> dict[str, float | int]:
    return {
        "psnr_gain_over_fixed_material": 6.0,
        "rgb_mae_srgb": 0.09,
        "rgb_psnr_srgb": 16.0,
        "target_view_count": 100,
    }


def test_quality_gate_rejects_an_incomplete_192_stage() -> None:
    asset = _passing_asset()
    gate = _gate(
        _passing_summary(),
        asset,
        asset,
        _passing_appearance_bake(),
        _passing_appearance_validation(),
        192,
        100,
    )
    assert gate["checks"]["training_stage_complete"] is False
    assert gate["failed_checks"] == ["training_stage_complete"]
    assert gate["release_ready"] is False
    assert gate["thresholds"]["required_stage_iterations"] == 8_000


def test_quality_gate_accepts_a_complete_192_stage() -> None:
    asset = _passing_asset()
    gate = _gate(
        _passing_summary(),
        asset,
        asset,
        _passing_appearance_bake(),
        _passing_appearance_validation(),
        192,
        8_000,
    )
    assert gate["checks"]["training_stage_complete"] is True
    assert gate["failed_checks"] == []
    assert gate["release_ready"] is True


def test_quality_gate_rejects_unvalidated_vertex_appearance() -> None:
    asset = _passing_asset()
    validation = _passing_appearance_validation()
    validation["rgb_mae_srgb"] = 0.2
    gate = _gate(
        _passing_summary(),
        asset,
        asset,
        _passing_appearance_bake(),
        validation,
        192,
        8_000,
    )
    assert gate["failed_checks"] == ["appearance_held_out_rgb_mae"]
    assert gate["release_ready"] is False
