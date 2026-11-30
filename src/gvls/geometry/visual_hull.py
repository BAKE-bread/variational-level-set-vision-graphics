"""Chunked silhouette-cone intersection and EDT SDF construction."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage  # type: ignore[import-untyped]

from gvls.data.contracts import CameraBatch, SilhouetteBatch
from gvls.data.rays import project_world_points
from gvls.errors import ContractError, NumericalError
from gvls.geometry.grid import GridSpec


def _bilinear_foreground(
    mask: NDArray[np.bool_],
    pixels: NDArray[np.float32],
    depth: NDArray[np.float32],
) -> NDArray[np.bool_]:
    height, width = mask.shape
    x = pixels[:, 0]
    y = pixels[:, 1]
    valid = (
        (depth > np.float32(1e-6))
        & (x >= 0.0)
        & (x <= width - 1)
        & (y >= 0.0)
        & (y <= height - 1)
    )
    result = np.zeros(pixels.shape[0], dtype=np.bool_)
    valid_index = np.flatnonzero(valid)
    if valid_index.size == 0:
        return result
    xv = x[valid_index]
    yv = y[valid_index]
    x0 = np.floor(xv).astype(np.int64)
    y0 = np.floor(yv).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = xv - x0
    wy = yv - y0
    sampled = (
        mask[y0, x0].astype(np.float32) * (1.0 - wx) * (1.0 - wy)
        + mask[y0, x1].astype(np.float32) * wx * (1.0 - wy)
        + mask[y1, x0].astype(np.float32) * (1.0 - wx) * wy
        + mask[y1, x1].astype(np.float32) * wx * wy
    )
    result[valid_index] = sampled >= 0.5
    return result


def visual_hull_occupancy(
    cameras: CameraBatch,
    silhouettes: SilhouetteBatch,
    spec: GridSpec,
    *,
    chunk_size: int = 262_144,
    subvoxel_factor: int = 1,
) -> NDArray[np.bool_]:
    """Intersect silhouette cones at grid nodes or conservative cell samples.

    ``subvoxel_factor=1`` preserves the original grid-node contract exactly.
    Factor four tests the grid node and all 4^3 cell-centered subvoxels in its
    Voronoi cell; a coarse node is occupied when any one candidate survives
    every silhouette cone.  Including the grid node makes the factor-four
    result a monotone superset of the legacy result.
    """

    if cameras.view_count != silhouettes.view_count:
        raise ContractError("camera and silhouette view counts must match")
    if (cameras.height, cameras.width) != (
        silhouettes.height,
        silhouettes.width,
    ):
        raise ContractError("camera and silhouette image sizes must match")
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ContractError("chunk_size must be a positive integer")
    if (
        not isinstance(subvoxel_factor, int)
        or isinstance(subvoxel_factor, bool)
        or subvoxel_factor not in {1, 4}
    ):
        raise ContractError("subvoxel_factor must be 1 or 4")

    offsets: NDArray[np.float32]
    if subvoxel_factor == 1:
        offsets = np.zeros((1, 3), dtype=np.float32)
    else:
        unit = (
            (np.arange(subvoxel_factor, dtype=np.float32) + np.float32(0.5))
            / np.float32(subvoxel_factor)
            - np.float32(0.5)
        )
        offset_z, offset_y, offset_x = np.meshgrid(
            unit,
            unit,
            unit,
            indexing="ij",
        )
        subvoxel_offsets = np.stack(
            (offset_x, offset_y, offset_z),
            axis=-1,
        ).reshape(-1, 3)
        subvoxel_offsets *= spec.spacing[None, :]
        offsets = np.concatenate(
            (np.zeros((1, 3), dtype=np.float32), subvoxel_offsets),
            axis=0,
        )
        offsets = np.ascontiguousarray(offsets, dtype=np.float32)

    candidate_count = int(offsets.shape[0])
    if chunk_size < candidate_count:
        raise ContractError(
            "chunk_size must fit every candidate of one coarse grid node"
        )
    coarse_chunk_size = chunk_size // candidate_count

    flat_occupancy = np.zeros(spec.point_count, dtype=np.bool_)
    for start in range(0, spec.point_count, coarse_chunk_size):
        stop = min(start + coarse_chunk_size, spec.point_count)
        grid_points = spec.world_points(start, stop)
        points = np.ascontiguousarray(
            (grid_points[:, None, :] + offsets[None, :, :]).reshape(-1, 3),
            dtype=np.float32,
        )
        inside = np.ones(points.shape[0], dtype=np.bool_)
        for view_index in range(cameras.view_count):
            active = np.flatnonzero(inside)
            if active.size == 0:
                break
            pixels, depth = project_world_points(cameras, view_index, points[active])
            accepted = _bilinear_foreground(
                silhouettes.mask[view_index],
                pixels,
                depth,
            )
            inside[active] = accepted
        flat_occupancy[start:stop] = inside.reshape(
            stop - start,
            candidate_count,
        ).any(axis=1)
    resolution = spec.resolution
    occupancy = flat_occupancy.reshape(resolution, resolution, resolution)
    occupancy[[0, -1], :, :] = False
    occupancy[:, [0, -1], :] = False
    occupancy[:, :, [0, -1]] = False
    return np.ascontiguousarray(occupancy, dtype=np.bool_)


def occupancy_to_sdf(
    occupancy: NDArray[np.bool_],
    spacing_xyz: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Convert inside=True occupancy to phi<0 using exact Euclidean distances."""

    if (
        not isinstance(occupancy, np.ndarray)
        or occupancy.dtype != np.bool_
        or occupancy.ndim != 3
    ):
        raise ContractError("occupancy must be bool[D,H,W]")
    if (
        not isinstance(spacing_xyz, np.ndarray)
        or spacing_xyz.dtype != np.float32
        or spacing_xyz.shape != (3,)
        or not np.isfinite(spacing_xyz).all()
        or np.any(spacing_xyz <= 0.0)
    ):
        raise ContractError("spacing_xyz must be finite positive float32[3]")
    if not np.any(occupancy) or np.all(occupancy):
        raise ContractError("occupancy must contain both inside and outside voxels")

    # Array axes are (z,y,x), whereas the public spacing is (x,y,z).
    sampling_zyx = tuple(float(value) for value in spacing_xyz[::-1])
    outside_distance = ndimage.distance_transform_edt(
        ~occupancy,
        sampling=sampling_zyx,
    )
    inside_distance = ndimage.distance_transform_edt(
        occupancy,
        sampling=sampling_zyx,
    )
    phi = outside_distance - inside_distance
    if not np.isfinite(phi).all():
        raise NumericalError("EDT produced a non-finite SDF")
    return np.ascontiguousarray(phi, dtype=np.float32)
