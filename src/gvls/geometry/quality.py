"""Numerical fidelity metrics between a dense SDF and its extracted mesh."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gvls.errors import ContractError, NumericalError
from gvls.geometry.grid import DenseSDF


@dataclass(frozen=True, slots=True)
class MeshSDFQualityReport:
    """Scale-aware mesh diagnostics; distances use world units unless suffixed."""

    surface_vertex_abs_sdf_mean: float
    surface_vertex_abs_sdf_p95: float
    surface_vertex_abs_sdf_max: float
    surface_vertex_abs_sdf_max_voxels: float
    normal_alignment_mean: float
    normal_alignment_p05: float
    eikonal_abs_error_mean: float
    eikonal_abs_error_p95: float
    eikonal_sample_count: int
    connected_components: int
    component_surface_fractions: tuple[float, ...]
    largest_component_surface_fraction: float
    edge_length_mean_voxels: float
    edge_length_p95_voxels: float
    triangle_aspect_ratio_p95: float


def _validate_mesh_arrays(
    vertices: NDArray[np.float32],
    faces: NDArray[np.int64],
    vertex_normals: NDArray[np.float32],
) -> None:
    if (
        not isinstance(vertices, np.ndarray)
        or vertices.dtype != np.float32
        or vertices.ndim != 2
        or vertices.shape[1:] != (3,)
        or vertices.shape[0] == 0
    ):
        raise ContractError("vertices must be non-empty float32[N,3]")
    if (
        not isinstance(faces, np.ndarray)
        or faces.dtype != np.int64
        or faces.ndim != 2
        or faces.shape[1:] != (3,)
        or faces.shape[0] == 0
    ):
        raise ContractError("faces must be non-empty int64[F,3]")
    if (
        not isinstance(vertex_normals, np.ndarray)
        or vertex_normals.dtype != np.float32
        or vertex_normals.shape != vertices.shape
    ):
        raise ContractError("vertex_normals must be float32[N,3]")
    if np.any(faces < 0) or np.any(faces >= vertices.shape[0]):
        raise ContractError("faces contain an out-of-range vertex index")
    if not np.isfinite(vertices).all() or not np.isfinite(vertex_normals).all():
        raise NumericalError("mesh arrays contain NaN or Inf")


def _sample_trilinear(
    volume_zyxc: NDArray[np.float32],
    points_xyz: NDArray[np.float32],
    sdf: DenseSDF,
) -> NDArray[np.float32]:
    """Sample a ZYXC volume at world-space XYZ positions."""

    resolution = sdf.spec.resolution
    coordinates = (
        points_xyz.astype(np.float64) - sdf.spec.bounds[0].astype(np.float64)
    ) / sdf.spec.spacing.astype(np.float64)
    coordinates = np.clip(coordinates, 0.0, float(resolution - 1))
    lower_xyz = np.floor(coordinates).astype(np.int64)
    upper_xyz = np.minimum(lower_xyz + 1, resolution - 1)
    fraction = coordinates - lower_xyz

    x0, y0, z0 = lower_xyz.T
    x1, y1, z1 = upper_xyz.T
    fx, fy, fz = fraction.T
    result = np.zeros((points_xyz.shape[0], volume_zyxc.shape[3]), dtype=np.float64)
    for x_index, x_weight in ((x0, 1.0 - fx), (x1, fx)):
        for y_index, y_weight in ((y0, 1.0 - fy), (y1, fy)):
            for z_index, z_weight in ((z0, 1.0 - fz), (z1, fz)):
                weight = x_weight * y_weight * z_weight
                result += volume_zyxc[z_index, y_index, x_index] * weight[:, None]
    return np.ascontiguousarray(result, dtype=np.float32)


def _gradient_volume(sdf: DenseSDF) -> NDArray[np.float32]:
    phi_zyx = sdf.phi[0, 0]
    spacing = sdf.spec.spacing.astype(np.float64)
    gradient_z, gradient_y, gradient_x = np.gradient(
        phi_zyx.astype(np.float64),
        float(spacing[2]),
        float(spacing[1]),
        float(spacing[0]),
        edge_order=2,
    )
    return np.ascontiguousarray(
        np.stack((gradient_x, gradient_y, gradient_z), axis=-1),
        dtype=np.float32,
    )


def sample_sdf_gradient(
    sdf: DenseSDF,
    points_xyz: NDArray[np.float32],
    *,
    normalize: bool,
) -> NDArray[np.float32]:
    """Sample the renderer-consistent central SDF gradient at world points."""

    if not isinstance(sdf, DenseSDF):
        raise ContractError("sdf must be DenseSDF")
    if (
        not isinstance(points_xyz, np.ndarray)
        or points_xyz.dtype != np.float32
        or points_xyz.ndim != 2
        or points_xyz.shape[1:] != (3,)
        or points_xyz.shape[0] == 0
    ):
        raise ContractError("points_xyz must be non-empty float32[N,3]")
    if not isinstance(normalize, bool):
        raise ContractError("normalize must be bool")
    if not np.isfinite(points_xyz).all():
        raise NumericalError("points_xyz contains NaN or Inf")
    if np.any(points_xyz < sdf.spec.bounds[0]) or np.any(
        points_xyz > sdf.spec.bounds[1]
    ):
        raise ContractError("points_xyz lie outside SDF bounds")
    sampled = _sample_trilinear(_gradient_volume(sdf), points_xyz, sdf)
    if normalize:
        length = np.linalg.norm(sampled.astype(np.float64), axis=1)
        if np.any(length <= 1e-12) or not np.isfinite(length).all():
            raise NumericalError("sampled SDF gradient contains a zero vector")
        sampled = np.ascontiguousarray(sampled / length[:, None], dtype=np.float32)
    return sampled


def _component_surface_fractions(
    vertex_count: int,
    faces: NDArray[np.int64],
    double_area: NDArray[np.float64],
) -> tuple[float, ...]:
    parent = np.arange(vertex_count, dtype=np.int64)

    def find(index: int) -> int:
        root = index
        while int(parent[root]) != root:
            root = int(parent[root])
        while int(parent[index]) != index:
            following = int(parent[index])
            parent[index] = root
            index = following
        return root

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    for first, second, third in faces:
        union(int(first), int(second))
        union(int(second), int(third))
    areas: dict[int, float] = {}
    for face, area in zip(faces, 0.5 * double_area, strict=True):
        root = find(int(face[0]))
        areas[root] = areas.get(root, 0.0) + float(area)
    total = sum(areas.values())
    if not math.isfinite(total) or total <= 0.0:
        raise NumericalError("mesh surface area is non-finite or zero")
    return tuple(sorted((area / total for area in areas.values()), reverse=True))


def evaluate_mesh_sdf_quality(
    sdf: DenseSDF,
    vertices: NDArray[np.float32],
    faces: NDArray[np.int64],
    vertex_normals: NDArray[np.float32],
) -> MeshSDFQualityReport:
    """Evaluate extraction residual, SDF regularity, normals, and tessellation."""

    if not isinstance(sdf, DenseSDF):
        raise ContractError("sdf must be DenseSDF")
    _validate_mesh_arrays(vertices, faces, vertex_normals)
    if np.any(vertices < sdf.spec.bounds[0]) or np.any(vertices > sdf.spec.bounds[1]):
        raise ContractError("mesh vertices lie outside SDF bounds")

    phi_zyx = sdf.phi[0, 0]
    spacing = sdf.spec.spacing.astype(np.float64)
    gradient_zyxc = _gradient_volume(sdf)
    gradient_x = gradient_zyxc[..., 0].astype(np.float64)
    gradient_y = gradient_zyxc[..., 1].astype(np.float64)
    gradient_z = gradient_zyxc[..., 2].astype(np.float64)
    scalar_zyxc = np.ascontiguousarray(phi_zyx[..., None], dtype=np.float32)
    sampled_sdf = _sample_trilinear(scalar_zyxc, vertices, sdf)[:, 0]
    sampled_gradient = sample_sdf_gradient(sdf, vertices, normalize=False)
    gradient_length = np.linalg.norm(sampled_gradient.astype(np.float64), axis=1)
    normal_length = np.linalg.norm(vertex_normals.astype(np.float64), axis=1)
    if np.any(gradient_length <= 1e-12) or np.any(normal_length <= 1e-12):
        raise NumericalError("surface normal comparison encountered a zero vector")
    alignment = np.einsum(
        "ij,ij->i",
        sampled_gradient.astype(np.float64) / gradient_length[:, None],
        vertex_normals.astype(np.float64) / normal_length[:, None],
        optimize=True,
    )
    alignment = np.clip(alignment, -1.0, 1.0)

    grid_gradient_norm = np.sqrt(
        gradient_x * gradient_x + gradient_y * gradient_y + gradient_z * gradient_z
    )
    narrow_band = np.abs(phi_zyx.astype(np.float64)) <= 2.0 * float(spacing.max())
    eikonal_error = np.abs(grid_gradient_norm[narrow_band] - 1.0)
    if eikonal_error.size == 0 or not np.isfinite(eikonal_error).all():
        raise NumericalError("SDF narrow band contains no finite samples")

    triangle = vertices.astype(np.float64, copy=False)[faces]
    edges = np.stack(
        (
            np.linalg.norm(triangle[:, 1] - triangle[:, 0], axis=1),
            np.linalg.norm(triangle[:, 2] - triangle[:, 1], axis=1),
            np.linalg.norm(triangle[:, 0] - triangle[:, 2], axis=1),
        ),
        axis=1,
    )
    double_area = np.linalg.norm(
        np.cross(
            triangle[:, 1] - triangle[:, 0],
            triangle[:, 2] - triangle[:, 0],
        ),
        axis=1,
    )
    longest_edge = edges.max(axis=1)
    shortest_altitude = double_area / longest_edge
    if np.any(shortest_altitude <= 0.0):
        raise NumericalError("mesh contains a zero-area triangle")
    aspect_ratio = longest_edge / shortest_altitude
    component_fractions = _component_surface_fractions(
        vertices.shape[0],
        faces,
        double_area,
    )

    absolute_sdf = np.abs(sampled_sdf.astype(np.float64))
    minimum_spacing = float(spacing.min())
    values = (
        absolute_sdf,
        alignment,
        eikonal_error,
        edges,
        aspect_ratio,
    )
    if any(not np.isfinite(value).all() for value in values):
        raise NumericalError("mesh quality metric contains NaN or Inf")
    return MeshSDFQualityReport(
        surface_vertex_abs_sdf_mean=float(absolute_sdf.mean()),
        surface_vertex_abs_sdf_p95=float(np.percentile(absolute_sdf, 95.0)),
        surface_vertex_abs_sdf_max=float(absolute_sdf.max()),
        surface_vertex_abs_sdf_max_voxels=float(absolute_sdf.max() / minimum_spacing),
        normal_alignment_mean=float(alignment.mean()),
        normal_alignment_p05=float(np.percentile(alignment, 5.0)),
        eikonal_abs_error_mean=float(eikonal_error.mean()),
        eikonal_abs_error_p95=float(np.percentile(eikonal_error, 95.0)),
        eikonal_sample_count=int(eikonal_error.size),
        connected_components=len(component_fractions),
        component_surface_fractions=component_fractions,
        largest_component_surface_fraction=component_fractions[0],
        edge_length_mean_voxels=float(edges.mean() / minimum_spacing),
        edge_length_p95_voxels=float(np.percentile(edges, 95.0) / minimum_spacing),
        triangle_aspect_ratio_p95=float(np.percentile(aspect_ratio, 95.0)),
    )
