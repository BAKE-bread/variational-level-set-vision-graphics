"""OpenGL camera rays, projection, and bounded ray-box intersection."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from gvls.data.contracts import CameraBatch, RayBundle
from gvls.errors import ContractError


def make_rays(
    cameras: CameraBatch,
    view_indices: NDArray[np.int64],
    pixels: NDArray[np.int64],
) -> RayBundle:
    """Create unit world-space rays for integer (u,v) pixel indices."""

    if not isinstance(view_indices, np.ndarray) or view_indices.dtype != np.int64:
        raise ContractError("view_indices must be an int64 ndarray")
    if not isinstance(pixels, np.ndarray) or pixels.dtype != np.int64:
        raise ContractError("pixels must be an int64 ndarray")
    if view_indices.ndim != 1 or pixels.shape != (view_indices.size, 2):
        raise ContractError("view_indices must be [N] and pixels must be [N,2]")
    if view_indices.size == 0:
        raise ContractError("ray request must be non-empty")
    if np.any((view_indices < 0) | (view_indices >= cameras.view_count)):
        raise ContractError("view index is outside the camera batch")
    u = pixels[:, 0]
    v = pixels[:, 1]
    if np.any((u < 0) | (u >= cameras.width) | (v < 0) | (v >= cameras.height)):
        raise ContractError("pixel index is outside the image")

    k = cameras.intrinsics[view_indices]
    local = np.stack(
        (
            (u.astype(np.float32) + 0.5 - k[:, 0, 2]) / k[:, 0, 0],
            -(v.astype(np.float32) + 0.5 - k[:, 1, 2]) / k[:, 1, 1],
            -np.ones(view_indices.size, dtype=np.float32),
        ),
        axis=1,
    )
    local /= np.linalg.norm(local, axis=1, keepdims=True)
    rotation = cameras.c2w[view_indices, :3, :3]
    direction = np.einsum("nij,nj->ni", rotation, local, optimize=True)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    origin = cameras.c2w[view_indices, :3, 3].copy()
    return RayBundle(
        origin=np.ascontiguousarray(origin, dtype=np.float32),
        direction=np.ascontiguousarray(direction, dtype=np.float32),
        pixels=np.ascontiguousarray(pixels, dtype=np.int64),
        view_id=np.ascontiguousarray(view_indices, dtype=np.int64),
    )


def project_world_points(
    cameras: CameraBatch,
    view_index: int,
    points: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Project world points to continuous image-index (u,v) and positive depth."""

    if not isinstance(view_index, int) or isinstance(view_index, bool):
        raise ContractError("view_index must be an integer")
    if view_index < 0 or view_index >= cameras.view_count:
        raise ContractError("view_index is outside the camera batch")
    if (
        not isinstance(points, np.ndarray)
        or points.dtype != np.float32
        or points.ndim != 2
        or points.shape[1] != 3
    ):
        raise ContractError("points must be float32[N,3]")
    if not np.isfinite(points).all():
        raise ContractError("points must be finite")

    rotation = cameras.c2w[view_index, :3, :3]
    translation = cameras.c2w[view_index, :3, 3]
    camera_points = (points - translation[None, :]) @ rotation
    depth = -camera_points[:, 2]
    safe_depth = np.where(np.abs(depth) > 1e-12, depth, np.float32(1.0))
    k = cameras.intrinsics[view_index]
    u = k[0, 0] * camera_points[:, 0] / safe_depth + k[0, 2] - 0.5
    v = -k[1, 1] * camera_points[:, 1] / safe_depth + k[1, 2] - 0.5
    pixels = np.stack((u, v), axis=1)
    return (
        np.ascontiguousarray(pixels, dtype=np.float32),
        np.ascontiguousarray(depth, dtype=np.float32),
    )


def ray_aabb_intersection(
    rays: RayBundle,
    bounds: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    """Return forward near/far distances; tangent hits are valid zero-length segments."""

    if (
        not isinstance(bounds, np.ndarray)
        or bounds.dtype != np.float32
        or bounds.shape != (2, 3)
    ):
        raise ContractError("bounds must be float32[2,3]")
    if not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ContractError("bounds must be finite with min strictly below max")

    count = rays.origin.shape[0]
    near = np.full(count, -np.inf, dtype=np.float32)
    far = np.full(count, np.inf, dtype=np.float32)
    valid = np.ones(count, dtype=np.bool_)
    epsilon = np.float32(1e-12)
    for axis in range(3):
        origin = rays.origin[:, axis]
        direction = rays.direction[:, axis]
        parallel = np.abs(direction) <= epsilon
        valid &= ~(parallel & ((origin < bounds[0, axis]) | (origin > bounds[1, axis])))
        moving = ~parallel
        axis_near = np.full(count, -np.inf, dtype=np.float32)
        axis_far = np.full(count, np.inf, dtype=np.float32)
        first = np.empty(count, dtype=np.float32)
        second = np.empty(count, dtype=np.float32)
        first[moving] = (bounds[0, axis] - origin[moving]) / direction[moving]
        second[moving] = (bounds[1, axis] - origin[moving]) / direction[moving]
        axis_near[moving] = np.minimum(first[moving], second[moving])
        axis_far[moving] = np.maximum(first[moving], second[moving])
        near = np.maximum(near, axis_near)
        far = np.minimum(far, axis_far)

    near = np.maximum(near, np.float32(0.0))
    valid &= far >= near
    near = np.where(valid, near, np.float32(0.0)).astype(np.float32, copy=False)
    far = np.where(valid, far, np.float32(0.0)).astype(np.float32, copy=False)
    return near, far, valid

