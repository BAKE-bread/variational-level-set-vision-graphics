from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from demo.minimal_end_to_end import (
    View,
    build_reference_sdf,
    occupancy_to_sdf,
    render_mask,
    run_demo,
    silhouette_iou,
)


def test_sdf_sign_and_mask_contract() -> None:
    sdf = build_reference_sdf(24)
    assert sdf.shape == (24, 24, 24)
    assert sdf.dtype == np.float64
    assert float(sdf.min()) < 0.0 < float(sdf.max())
    mask = render_mask(sdf < 0.0, View(0.0, 0.0))
    assert mask.shape == (24, 24)
    assert mask.dtype == np.bool_
    assert 0 < int(mask.sum()) < mask.size


def test_occupancy_to_sdf_rejects_degenerate_volume() -> None:
    with pytest.raises(ValueError, match="both inside and outside"):
        occupancy_to_sdf(np.zeros((24, 24, 24), dtype=np.bool_))


def test_iou_rejects_two_empty_masks() -> None:
    empty = np.zeros((8, 8), dtype=np.bool_)
    with pytest.raises(ValueError, match="undefined"):
        silhouette_iou(empty, empty)


def test_end_to_end_acceptance(tmp_path: Path) -> None:
    metrics = run_demo(tmp_path, resolution=28, evolution_steps=3)
    assert metrics["input_silhouette_iou_mean"] >= 0.82
    assert metrics["held_out_silhouette_iou"] >= 0.72
    # A silhouette visual hull cannot recover concavities; this threshold guards
    # against pipeline regressions without claiming volumetric ground truth.
    assert metrics["synthetic_volume_iou"] >= 0.50
    assert metrics["edited_voxel_delta"] > 0
    assert metrics["mesh_vertices"] > 100
    assert metrics["mesh_faces"] > 100
    assert (tmp_path / "input_silhouettes.png").is_file()
    assert (tmp_path / "held_out_comparison.png").is_file()
    assert (tmp_path / "edited_mesh.obj").is_file()
    persisted = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert persisted == metrics
