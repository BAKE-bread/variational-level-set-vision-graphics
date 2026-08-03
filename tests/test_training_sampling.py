from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gvls.data.nerf_synthetic import load_scene_frames
from gvls.data.training import (
    BOUNDARY_SAMPLING_POLICY,
    BalancedRaySampler,
    IMPORTANCE_SAMPLING_POLICY,
    NaturalStratifiedRaySampler,
)
from gvls.errors import ContractError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "nerf_synthetic"


@pytest.mark.skipif(not DATASET_ROOT.is_dir(), reason="NeRF Synthetic is not installed")
def test_natural_stratified_sampler_matches_measured_prior_and_is_deterministic() -> None:
    scene = load_scene_frames(
        DATASET_ROOT / "lego",
        "train",
        [0, 17],
        image_size=100,
    )
    sampler = NaturalStratifiedRaySampler(scene, seed=3407)
    first = sampler.sample(200)
    second = NaturalStratifiedRaySampler(scene, seed=3407).sample(200)
    expected_foreground = round(200 * scene.silhouettes.mask.mean())
    assert np.count_nonzero(first.target == 1.0) == expected_foreground
    assert np.count_nonzero(first.target == 0.0) == 200 - expected_foreground
    assert np.array_equal(first.rays.pixels, second.rays.pixels)
    assert np.array_equal(first.rays.view_id, second.rays.view_id)
    assert np.max(np.abs(first.boundary_distance)) <= 20.0
    for view_index in range(scene.cameras.view_count):
        selection = first.rays.view_id == view_index
        assert np.count_nonzero(selection) == 100
        sampled_fraction = float(first.target[selection].mean())
        measured_fraction = float(
            scene.silhouettes.mask[view_index].mean()
        )
        assert abs(sampled_fraction - measured_fraction) <= 0.01
    assert sampler.policy_name == "view_natural_stratified_v2"
    assert BalancedRaySampler is NaturalStratifiedRaySampler


@pytest.mark.skipif(not DATASET_ROOT.is_dir(), reason="NeRF Synthetic is not installed")
def test_natural_stratified_sampler_accepts_odd_batch_with_both_classes() -> None:
    scene = load_scene_frames(
        DATASET_ROOT / "lego",
        "train",
        [0],
        image_size=100,
    )
    batch = NaturalStratifiedRaySampler(scene).sample(199)
    assert np.any(batch.target == 1.0)
    assert np.any(batch.target == 0.0)
    assert batch.target.shape == (199, 1)
    with pytest.raises(ContractError, match=r"\[2,8192\]"):
        NaturalStratifiedRaySampler(scene).sample(1)


@pytest.mark.skipif(not DATASET_ROOT.is_dir(), reason="NeRF Synthetic is not installed")
def test_iteration_batch_is_resume_deterministic() -> None:
    scene = load_scene_frames(
        DATASET_ROOT / "lego",
        "train",
        [0, 17],
        image_size=100,
    )
    sampler = NaturalStratifiedRaySampler(scene, seed=3407)
    first = sampler.sample_for_iteration(101, 200)
    resumed = NaturalStratifiedRaySampler(
        scene,
        seed=3407,
    ).sample_for_iteration(101, 200)
    following = sampler.sample_for_iteration(102, 200)
    assert np.array_equal(first.rays.pixels, resumed.rays.pixels)
    assert np.array_equal(first.rays.view_id, resumed.rays.view_id)
    assert not np.array_equal(first.rays.pixels, following.rays.pixels)


@pytest.mark.skipif(not DATASET_ROOT.is_dir(), reason="NeRF Synthetic is not installed")
def test_boundary_stratified_sampler_preserves_class_prior_and_focuses_band() -> None:
    scene = load_scene_frames(
        DATASET_ROOT / "mic",
        "train",
        [0, 17],
        image_size=100,
    )
    sampler = NaturalStratifiedRaySampler(
        scene,
        seed=3407,
        policy=BOUNDARY_SAMPLING_POLICY,
    )
    batch = sampler.sample_for_iteration(101, 200)
    expected_foreground = round(200 * scene.silhouettes.mask.mean())
    assert np.count_nonzero(batch.target == 1.0) == expected_foreground
    assert np.mean(np.abs(batch.boundary_distance) <= 2.0) >= 0.70
    assert sampler.policy_name == BOUNDARY_SAMPLING_POLICY


@pytest.mark.skipif(not DATASET_ROOT.is_dir(), reason="NeRF Synthetic is not installed")
def test_boundary_importance_sampler_normalizes_every_view_class_stratum() -> None:
    scene = load_scene_frames(
        DATASET_ROOT / "mic",
        "train",
        [0, 17],
        image_size=100,
    )
    sampler = NaturalStratifiedRaySampler(
        scene,
        seed=3407,
        policy=IMPORTANCE_SAMPLING_POLICY,
    )
    batch = sampler.sample_for_iteration(101, 200)
    assert np.mean(np.abs(batch.boundary_distance) <= 2.0) >= 0.70
    for view_index in range(scene.cameras.view_count):
        for target in (0.0, 1.0):
            selection = (
                (batch.rays.view_id == view_index)
                & (batch.target[:, 0] == target)
            )
            assert float(batch.sample_weight[selection].mean()) == pytest.approx(
                1.0,
                abs=1e-6,
            )
    assert sampler.policy_name == IMPORTANCE_SAMPLING_POLICY
