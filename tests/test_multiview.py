from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from gvls.engine.multiview import (
    evaluate_silhouette_view,
    summarize_silhouette_views,
)


def _square() -> np.ndarray:
    mask = np.zeros((32, 32), dtype=np.bool_)
    mask[8:24, 8:24] = True
    return mask


def test_identical_silhouette_has_perfect_region_and_boundary_metrics() -> None:
    target = _square()
    probability = target.astype(np.float32)
    metric = evaluate_silhouette_view(probability, target, view_id=7)
    assert metric.silhouette_iou == 1.0
    assert metric.boundary_precision == 1.0
    assert metric.boundary_recall == 1.0
    assert metric.boundary_f_score == 1.0
    assert metric.boundary_chamfer_mean_pixels == 0.0


def test_shifted_silhouette_exposes_boundary_error_and_summary_worst_view() -> None:
    target = _square()
    shifted = np.zeros_like(target)
    shifted[8:24, 11:27] = True
    perfect = evaluate_silhouette_view(
        target.astype(np.float32),
        target,
        view_id=0,
    )
    degraded = evaluate_silhouette_view(
        shifted.astype(np.float32),
        target,
        view_id=1,
    )
    summary = summarize_silhouette_views(
        (perfect, degraded),
        image_height=32,
        image_width=32,
        boundary_tolerance_pixels=2.0,
    )
    assert degraded.silhouette_iou < 1.0
    assert degraded.boundary_f_score < 1.0
    assert degraded.boundary_chamfer_mean_pixels > 0.0
    assert summary.view_count == 2
    assert summary.total_ray_count == 2 * 32 * 32
    assert summary.foreground_fraction_bias_mean == pytest.approx(0.0)
    assert 0.0 <= summary.boundary_precision_mean <= 1.0
    assert 0.0 <= summary.boundary_recall_mean <= 1.0
    assert summary.worst_iou_view_id == 1
    assert summary.worst_boundary_view_id == 1


def test_missing_prediction_returns_finite_failure_metrics() -> None:
    target = _square()
    metric = evaluate_silhouette_view(
        np.zeros((32, 32), dtype=np.float32),
        target,
        view_id=3,
    )
    assert metric.silhouette_iou == 0.0
    assert metric.boundary_f_score == 0.0
    assert np.isfinite(metric.boundary_chamfer_mean_pixels)
