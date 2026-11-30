from __future__ import annotations

import numpy as np
import pytest

from gvls.data.contracts import CameraBatch, SilhouetteBatch
from gvls.data.rays import make_rays
from gvls.geometry.grid import GridSpec
from gvls.geometry.visual_hull import occupancy_to_sdf, visual_hull_occupancy
from gvls.errors import ContractError


def _normalize(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _look_at(eye: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    back = _normalize(eye)
    right = _normalize(np.cross(up_hint, back))
    up = np.cross(back, right)
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = np.stack((right, up, back), axis=1)
    matrix[:3, 3] = eye
    return matrix


def _sphere_silhouettes() -> tuple[CameraBatch, SilhouetteBatch]:
    positions = np.array(
        [
            [3.0, 0.0, 0.0],
            [-3.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, -3.0, 0.0],
            [0.0, 0.0, 3.0],
            [0.0, 0.0, -3.0],
        ],
        dtype=np.float32,
    )
    matrices = []
    for eye in positions:
        up_hint = (
            np.array([0.0, 0.0, 1.0], dtype=np.float32)
            if abs(float(eye[2])) < 2.0
            else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        )
        matrices.append(_look_at(eye, up_hint))
    image_size = 48
    k = np.array(
        [[55.0, 0.0, 24.0], [0.0, 55.0, 24.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    cameras = CameraBatch(
        c2w=np.stack(matrices).astype(np.float32),
        intrinsics=np.repeat(k[None, :, :], 6, axis=0),
        height=image_size,
        width=image_size,
    )
    u, v = np.meshgrid(
        np.arange(image_size, dtype=np.int64),
        np.arange(image_size, dtype=np.int64),
        indexing="xy",
    )
    pixels = np.stack((u.ravel(), v.ravel()), axis=1)
    masks = []
    for view_index in range(6):
        rays = make_rays(
            cameras,
            np.full(pixels.shape[0], view_index, dtype=np.int64),
            pixels,
        )
        b = np.sum(rays.origin * rays.direction, axis=1)
        c = np.sum(rays.origin * rays.origin, axis=1) - 0.6**2
        discriminant = b * b - c
        hit = (discriminant >= 0.0) & (-b + np.sqrt(np.maximum(discriminant, 0.0)) > 0.0)
        masks.append(hit.reshape(image_size, image_size))
    silhouettes = SilhouetteBatch(
        mask=np.stack(masks).astype(np.bool_),
        view_id=np.arange(6, dtype=np.int64),
    )
    return cameras, silhouettes


def test_visual_hull_and_sdf_preserve_sign_and_sphere_scale() -> None:
    cameras, silhouettes = _sphere_silhouettes()
    spec = GridSpec(
        resolution=32,
        bounds=np.array([[-1.0] * 3, [1.0] * 3], dtype=np.float32),
    )
    occupancy = visual_hull_occupancy(
        cameras,
        silhouettes,
        spec,
        chunk_size=4096,
    )
    points = spec.world_points(0, spec.point_count)
    target = (np.linalg.norm(points, axis=1) <= 0.6).reshape(occupancy.shape)
    intersection = np.count_nonzero(occupancy & target)
    union = np.count_nonzero(occupancy | target)
    assert intersection / union >= 0.70
    assert not occupancy[0].any() and not occupancy[-1].any()

    phi = occupancy_to_sdf(occupancy, spec.spacing)
    center = spec.resolution // 2
    assert phi[center, center, center] < 0.0
    assert phi[0, 0, 0] > 0.0
    assert phi.dtype == np.float32


def test_subvoxel_visual_hull_is_monotone_and_contract_checked() -> None:
    cameras, silhouettes = _sphere_silhouettes()
    spec = GridSpec(
        resolution=16,
        bounds=np.array([[-1.0] * 3, [1.0] * 3], dtype=np.float32),
    )
    legacy = visual_hull_occupancy(
        cameras,
        silhouettes,
        spec,
        chunk_size=4096,
    )
    conservative = visual_hull_occupancy(
        cameras,
        silhouettes,
        spec,
        chunk_size=4096,
        subvoxel_factor=4,
    )
    assert np.all(conservative[legacy])
    assert np.count_nonzero(conservative) > np.count_nonzero(legacy)
    assert not conservative[0].any() and not conservative[-1].any()

    with pytest.raises(ContractError, match="subvoxel_factor"):
        visual_hull_occupancy(
            cameras,
            silhouettes,
            spec,
            subvoxel_factor=2,
        )
    with pytest.raises(ContractError, match="chunk_size"):
        visual_hull_occupancy(
            cameras,
            silhouettes,
            spec,
            chunk_size=64,
            subvoxel_factor=4,
        )
