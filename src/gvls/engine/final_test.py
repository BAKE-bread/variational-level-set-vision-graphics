"""Fixed test-split evaluation check for an untouched NeRF Synthetic test split."""

from __future__ import annotations

import math
from typing import Any

from gvls.data.nerf_synthetic import EXPECTED_SPLIT_COUNTS
from gvls.errors import ContractError

MIN_TEST_SILHOUETTE_IOU_MEAN = 0.95
MIN_TEST_BOUNDARY_F_SCORE_MEAN = 0.92
MAX_TEST_RGB_MAE_SRGB = 0.11
MIN_TEST_RGB_PSNR_SRGB = 15.5
MIN_TEST_PSNR_GAIN_OVER_FIXED = 5.0


def _finite_metric(value: object, name: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ContractError(f"{name} must be finite")
    return float(value)


def final_test_gate(
    reconstruction_summary: dict[str, Any],
    appearance_validation: dict[str, Any],
) -> dict[str, Any]:
    """Apply thresholds declared before observing the 200-view test metrics."""

    expected_views = EXPECTED_SPLIT_COUNTS["test"]
    silhouette_iou = _finite_metric(
        reconstruction_summary.get("silhouette_iou_mean"),
        "test silhouette_iou_mean",
    )
    boundary_f = _finite_metric(
        reconstruction_summary.get("boundary_f_score_mean"),
        "test boundary_f_score_mean",
    )
    rgb_mae = _finite_metric(
        appearance_validation.get("rgb_mae_srgb"),
        "test rgb_mae_srgb",
    )
    rgb_psnr = _finite_metric(
        appearance_validation.get("rgb_psnr_srgb"),
        "test rgb_psnr_srgb",
    )
    psnr_gain = _finite_metric(
        appearance_validation.get("psnr_gain_over_fixed_material"),
        "test psnr_gain_over_fixed_material",
    )
    checks = {
        "test_appearance_rgb_mae": rgb_mae <= MAX_TEST_RGB_MAE_SRGB,
        "test_appearance_rgb_psnr": rgb_psnr >= MIN_TEST_RGB_PSNR_SRGB,
        "test_appearance_psnr_gain_over_fixed": (
            psnr_gain >= MIN_TEST_PSNR_GAIN_OVER_FIXED
        ),
        "test_boundary_f_score_mean": (
            boundary_f >= MIN_TEST_BOUNDARY_F_SCORE_MEAN
        ),
        "test_silhouette_iou_mean": (
            silhouette_iou >= MIN_TEST_SILHOUETTE_IOU_MEAN
        ),
        "test_view_contract": (
            reconstruction_summary.get("view_count") == expected_views
            and appearance_validation.get("target_split") == "test"
            and appearance_validation.get("target_view_count") == expected_views
        ),
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    return {
        "checks": checks,
        "failed_checks": failed,
        "release_ready": not failed,
        "thresholds": {
            "maximum_rgb_mae_srgb": MAX_TEST_RGB_MAE_SRGB,
            "minimum_boundary_f_score_mean": MIN_TEST_BOUNDARY_F_SCORE_MEAN,
            "minimum_psnr_gain_over_fixed_material": (
                MIN_TEST_PSNR_GAIN_OVER_FIXED
            ),
            "minimum_rgb_psnr_srgb": MIN_TEST_RGB_PSNR_SRGB,
            "minimum_silhouette_iou_mean": MIN_TEST_SILHOUETTE_IOU_MEAN,
            "required_split": "test",
            "required_view_count": expected_views,
        },
    }
