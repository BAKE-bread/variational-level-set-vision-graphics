"""Per-view silhouette and boundary metrics for complete validation splits."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage  # type: ignore[import-untyped]

from gvls.errors import ContractError, NumericalError


@dataclass(frozen=True, slots=True)
class ViewSilhouetteMetrics:
    view_id: int
    silhouette_iou: float
    silhouette_bce: float
    boundary_precision: float
    boundary_recall: float
    boundary_f_score: float
    boundary_chamfer_mean_pixels: float
    boundary_chamfer_p95_pixels: float
    foreground_fraction: float
    predicted_foreground_fraction: float


@dataclass(frozen=True, slots=True)
class MultiViewSilhouetteSummary:
    view_count: int
    image_height: int
    image_width: int
    total_ray_count: int
    boundary_tolerance_pixels: float
    silhouette_iou_mean: float
    silhouette_iou_median: float
    silhouette_iou_p05: float
    silhouette_iou_min: float
    silhouette_bce_mean: float
    silhouette_bce_p95: float
    silhouette_bce_max: float
    boundary_f_score_mean: float
    boundary_f_score_p05: float
    boundary_f_score_min: float
    boundary_precision_mean: float
    boundary_recall_mean: float
    boundary_chamfer_mean_pixels: float
    boundary_chamfer_p95_pixels: float
    foreground_fraction_mean: float
    predicted_foreground_fraction_mean: float
    foreground_fraction_bias_mean: float
    worst_iou_view_id: int
    worst_boundary_view_id: int


def _boundary(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    eroded = ndimage.binary_erosion(
        mask,
        structure=np.ones((3, 3), dtype=np.bool_),
        border_value=0,
    )
    return np.ascontiguousarray(mask & ~eroded, dtype=np.bool_)


def evaluate_silhouette_view(
    probability: NDArray[np.float32],
    target: NDArray[np.bool_],
    *,
    view_id: int,
    boundary_tolerance_pixels: float = 2.0,
) -> ViewSilhouetteMetrics:
    """Measure one full image at threshold 0.5 and a fixed pixel tolerance."""

    if (
        not isinstance(probability, np.ndarray)
        or probability.dtype != np.float32
        or probability.ndim != 2
        or probability.size == 0
    ):
        raise ContractError("probability must be non-empty float32[H,W]")
    if (
        not isinstance(target, np.ndarray)
        or target.dtype != np.bool_
        or target.shape != probability.shape
    ):
        raise ContractError("target must be bool[H,W] matching probability")
    if not isinstance(view_id, int) or isinstance(view_id, bool) or view_id < 0:
        raise ContractError("view_id must be a non-negative integer")
    if (
        not isinstance(boundary_tolerance_pixels, (int, float))
        or isinstance(boundary_tolerance_pixels, bool)
        or not math.isfinite(float(boundary_tolerance_pixels))
        or float(boundary_tolerance_pixels) <= 0.0
    ):
        raise ContractError("boundary_tolerance_pixels must be finite and positive")
    if not np.isfinite(probability).all():
        raise NumericalError("silhouette probability contains NaN or Inf")
    if np.any((probability < 0.0) | (probability > 1.0)):
        raise NumericalError("silhouette probability lies outside [0,1]")

    predicted = probability >= np.float32(0.5)
    union = int(np.count_nonzero(predicted | target))
    intersection = int(np.count_nonzero(predicted & target))
    iou = 1.0 if union == 0 else intersection / union
    clipped = np.clip(probability.astype(np.float64), 1e-6, 1.0 - 1e-6)
    target_float = target.astype(np.float64)
    bce = -np.mean(
        target_float * np.log(clipped)
        + (1.0 - target_float) * np.log(1.0 - clipped)
    )

    predicted_boundary = _boundary(predicted)
    target_boundary = _boundary(target)
    predicted_count = int(np.count_nonzero(predicted_boundary))
    target_count = int(np.count_nonzero(target_boundary))
    maximum_distance = math.hypot(*probability.shape)
    if predicted_count == 0 and target_count == 0:
        precision = recall = f_score = 1.0
        chamfer_distances = np.zeros(1, dtype=np.float64)
    elif predicted_count == 0 or target_count == 0:
        precision = recall = f_score = 0.0
        chamfer_distances = np.full(1, maximum_distance, dtype=np.float64)
    else:
        distance_to_target = ndimage.distance_transform_edt(~target_boundary)
        distance_to_prediction = ndimage.distance_transform_edt(~predicted_boundary)
        predicted_distance = distance_to_target[predicted_boundary]
        target_distance = distance_to_prediction[target_boundary]
        tolerance = float(boundary_tolerance_pixels)
        precision = float(np.mean(predicted_distance <= tolerance))
        recall = float(np.mean(target_distance <= tolerance))
        denominator = precision + recall
        f_score = 0.0 if denominator == 0.0 else 2.0 * precision * recall / denominator
        chamfer_distances = np.concatenate(
            (predicted_distance, target_distance)
        ).astype(np.float64, copy=False)
    if not np.isfinite(chamfer_distances).all():
        raise NumericalError("boundary distance contains NaN or Inf")
    return ViewSilhouetteMetrics(
        view_id=view_id,
        silhouette_iou=float(iou),
        silhouette_bce=float(bce),
        boundary_precision=float(precision),
        boundary_recall=float(recall),
        boundary_f_score=float(f_score),
        boundary_chamfer_mean_pixels=float(chamfer_distances.mean()),
        boundary_chamfer_p95_pixels=float(
            np.percentile(chamfer_distances, 95.0)
        ),
        foreground_fraction=float(target.mean()),
        predicted_foreground_fraction=float(predicted.mean()),
    )


def summarize_silhouette_views(
    views: tuple[ViewSilhouetteMetrics, ...],
    *,
    image_height: int,
    image_width: int,
    boundary_tolerance_pixels: float,
) -> MultiViewSilhouetteSummary:
    """Aggregate per-view metrics without allowing large objects to hide bad views."""

    if not views or len({view.view_id for view in views}) != len(views):
        raise ContractError("views must be non-empty with unique view_id values")
    if (
        not isinstance(image_height, int)
        or not isinstance(image_width, int)
        or image_height <= 0
        or image_width <= 0
    ):
        raise ContractError("image dimensions must be positive integers")
    if not math.isfinite(float(boundary_tolerance_pixels)) or (
        boundary_tolerance_pixels <= 0.0
    ):
        raise ContractError("boundary_tolerance_pixels must be finite and positive")

    iou = np.asarray([view.silhouette_iou for view in views], dtype=np.float64)
    bce = np.asarray([view.silhouette_bce for view in views], dtype=np.float64)
    boundary = np.asarray(
        [view.boundary_f_score for view in views],
        dtype=np.float64,
    )
    chamfer_mean = np.asarray(
        [view.boundary_chamfer_mean_pixels for view in views],
        dtype=np.float64,
    )
    chamfer_p95 = np.asarray(
        [view.boundary_chamfer_p95_pixels for view in views],
        dtype=np.float64,
    )
    precision = np.asarray(
        [view.boundary_precision for view in views],
        dtype=np.float64,
    )
    recall = np.asarray(
        [view.boundary_recall for view in views],
        dtype=np.float64,
    )
    foreground = np.asarray(
        [view.foreground_fraction for view in views],
        dtype=np.float64,
    )
    predicted_foreground = np.asarray(
        [view.predicted_foreground_fraction for view in views],
        dtype=np.float64,
    )
    if not all(
        np.isfinite(value).all()
        for value in (
            iou,
            bce,
            boundary,
            chamfer_mean,
            precision,
            recall,
            foreground,
            predicted_foreground,
        )
    ):
        raise NumericalError("multi-view summary input contains NaN or Inf")
    return MultiViewSilhouetteSummary(
        view_count=len(views),
        image_height=image_height,
        image_width=image_width,
        total_ray_count=len(views) * image_height * image_width,
        boundary_tolerance_pixels=float(boundary_tolerance_pixels),
        silhouette_iou_mean=float(iou.mean()),
        silhouette_iou_median=float(np.median(iou)),
        silhouette_iou_p05=float(np.percentile(iou, 5.0)),
        silhouette_iou_min=float(iou.min()),
        silhouette_bce_mean=float(bce.mean()),
        silhouette_bce_p95=float(np.percentile(bce, 95.0)),
        silhouette_bce_max=float(bce.max()),
        boundary_f_score_mean=float(boundary.mean()),
        boundary_f_score_p05=float(np.percentile(boundary, 5.0)),
        boundary_f_score_min=float(boundary.min()),
        boundary_precision_mean=float(precision.mean()),
        boundary_recall_mean=float(recall.mean()),
        boundary_chamfer_mean_pixels=float(chamfer_mean.mean()),
        boundary_chamfer_p95_pixels=float(np.percentile(chamfer_p95, 95.0)),
        foreground_fraction_mean=float(foreground.mean()),
        predicted_foreground_fraction_mean=float(predicted_foreground.mean()),
        foreground_fraction_bias_mean=float(
            (predicted_foreground - foreground).mean()
        ),
        worst_iou_view_id=views[int(np.argmin(iou))].view_id,
        worst_boundary_view_id=views[int(np.argmin(boundary))].view_id,
    )
