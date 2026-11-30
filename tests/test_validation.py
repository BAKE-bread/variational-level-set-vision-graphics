from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gvls.data.nerf_synthetic import load_scene_frames
from gvls.data.validation import build_fixed_validation_batch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "nerf_synthetic"


@pytest.mark.skipif(not DATASET_ROOT.is_dir(), reason="NeRF Synthetic is not installed")
def test_fixed_validation_batch_covers_every_view_and_is_deterministic() -> None:
    scene = load_scene_frames(
        DATASET_ROOT / "lego",
        "val",
        [0, 17],
        image_size=100,
    )
    first = build_fixed_validation_batch(scene, ray_count=201, seed=3407)
    second = build_fixed_validation_batch(scene, ray_count=201, seed=3407)
    counts = np.bincount(first.rays.view_id, minlength=2)
    assert counts.tolist() == [101, 100]
    assert np.array_equal(first.rays.pixels, second.rays.pixels)
    assert np.array_equal(first.target, second.target)
    expected = scene.silhouettes.mask[
        first.rays.view_id,
        first.rays.pixels[:, 1],
        first.rays.pixels[:, 0],
    ]
    assert np.array_equal(first.target[:, 0].astype(np.bool_), expected)

