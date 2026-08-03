from __future__ import annotations

import numpy as np

from gvls.data.contracts import CameraBatch, RayBundle
from gvls.data.rays import make_rays, project_world_points, ray_aabb_intersection


def _identity_camera() -> CameraBatch:
    return CameraBatch(
        c2w=np.eye(4, dtype=np.float32)[None, :, :],
        intrinsics=np.array(
            [[[4.0, 0.0, 2.5], [0.0, 4.0, 2.5], [0.0, 0.0, 1.0]]],
            dtype=np.float32,
        ),
        height=5,
        width=5,
    )


def _bundle(origins: list[list[float]], directions: list[list[float]]) -> RayBundle:
    direction = np.asarray(directions, dtype=np.float32)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    count = len(origins)
    return RayBundle(
        origin=np.asarray(origins, dtype=np.float32),
        direction=direction,
        pixels=np.zeros((count, 2), dtype=np.int64),
        view_id=np.zeros(count, dtype=np.int64),
    )


def test_center_pixel_ray_uses_opengl_negative_z_and_round_trips() -> None:
    cameras = _identity_camera()
    pixels = np.array([[2, 2]], dtype=np.int64)
    rays = make_rays(cameras, np.array([0], dtype=np.int64), pixels)
    assert np.allclose(rays.origin[0], [0.0, 0.0, 0.0])
    assert np.allclose(rays.direction[0], [0.0, 0.0, -1.0])
    point = rays.origin + 2.0 * rays.direction
    projected, depth = project_world_points(cameras, 0, point.astype(np.float32))
    assert np.max(np.abs(projected - pixels)) < 1e-6
    assert np.allclose(depth, 2.0)


def test_ray_aabb_hit_miss_and_zero_length_tangent() -> None:
    rays = _bundle(
        origins=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-2.0, 0.0, -2.0]],
        directions=[[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [1.0, 1.0, 0.0]],
    )
    bounds = np.array([[-1.0, -1.0, -3.0], [1.0, 1.0, -1.0]], dtype=np.float32)
    near, far, valid = ray_aabb_intersection(rays, bounds)
    assert valid.tolist() == [True, False, True]
    assert np.allclose([near[0], far[0]], [1.0, 3.0])
    assert np.isclose(near[2], far[2])
    assert np.isfinite(near).all() and np.isfinite(far).all()
