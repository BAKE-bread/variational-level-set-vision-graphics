"""Visibility-weighted multi-view vertex appearance for frozen SDF geometry."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError
from scipy.ndimage import map_coordinates  # type: ignore[import-untyped]
from scipy.sparse import coo_matrix, csr_matrix, diags  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]
from scipy.sparse.linalg import cg  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from gvls.data.contracts import SceneSplit
from gvls.data.rays import make_rays, project_world_points
from gvls.engine.schedule import scale_spec
from gvls.errors import ContractError, NumericalError
from gvls.geometry.grid import DenseSDF
from gvls.io.export_mesh import MeshData
from gvls.render.contracts import TorchRayBundle
from gvls.render.ggx import GGXMaterial
from gvls.render.neus import NeuSSilhouetteRenderer

APPEARANCE_IMAGE_SIZE = 200
APPEARANCE_RAY_BATCH_SIZE = 8192
APPEARANCE_TOP_K = 32
DEPTH_TOLERANCE_VOXELS = 2.0
MIN_SOURCE_ALPHA = 0.98
MIN_RENDERED_SILHOUETTE = 0.90
MIN_FACING_COSINE = 0.05
SOURCE_SURFACE_TOLERANCE_VOXELS = 1.0
HARMONIC_SOLVER_RTOL = 1e-6
HARMONIC_SOLVER_MAX_ITERATIONS = 4096

Float32Array = NDArray[np.float32]
UInt16Array = NDArray[np.uint16]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class VertexAppearance:
    """Opaque linear-light RGB attached one-to-one to mesh vertices."""

    linear_rgb: Float32Array
    observed: BoolArray
    observation_count: UInt16Array
    confidence: Float32Array

    def __post_init__(self) -> None:
        if (
            not isinstance(self.linear_rgb, np.ndarray)
            or self.linear_rgb.dtype != np.float32
            or self.linear_rgb.ndim != 2
            or self.linear_rgb.shape[1:] != (3,)
            or self.linear_rgb.shape[0] == 0
        ):
            raise ContractError("linear_rgb must be non-empty float32[N,3]")
        count = self.linear_rgb.shape[0]
        if (
            not isinstance(self.observed, np.ndarray)
            or self.observed.dtype != np.bool_
            or self.observed.shape != (count,)
        ):
            raise ContractError("observed must be bool[N]")
        if (
            not isinstance(self.observation_count, np.ndarray)
            or self.observation_count.dtype != np.uint16
            or self.observation_count.shape != (count,)
        ):
            raise ContractError("observation_count must be uint16[N]")
        if (
            not isinstance(self.confidence, np.ndarray)
            or self.confidence.dtype != np.float32
            or self.confidence.shape != (count,)
        ):
            raise ContractError("confidence must be float32[N]")
        if (
            not np.isfinite(self.linear_rgb).all()
            or np.any((self.linear_rgb < 0.0) | (self.linear_rgb > 1.0))
        ):
            raise ContractError("linear_rgb must be finite and lie in [0,1]")
        if (
            not np.isfinite(self.confidence).all()
            or np.any((self.confidence < 0.0) | (self.confidence > 1.0))
        ):
            raise ContractError("confidence must be finite and lie in [0,1]")
        if np.any(self.observed != (self.observation_count > 0)):
            raise ContractError("observed must equal observation_count > 0")
        for array in (
            self.linear_rgb,
            self.observed,
            self.observation_count,
            self.confidence,
        ):
            array.flags.writeable = False

    @property
    def vertex_count(self) -> int:
        return int(self.linear_rgb.shape[0])


@dataclass(frozen=True, slots=True)
class AppearanceBakeReport:
    schema_version: int
    source_split: str
    source_view_count: int
    image_size: int
    depth_tolerance_voxels: float
    minimum_source_alpha: float
    minimum_rendered_silhouette: float
    minimum_facing_cosine: float
    top_k: int
    vertex_count: int
    observed_vertex_count: int
    observed_vertex_fraction: float
    multiply_observed_vertex_fraction: float
    observed_surface_area_fraction: float
    retained_observation_count: int
    observation_count_p50: float
    observation_count_p95: float
    harmonic_filled_vertex_count: int
    fallback_component_count: int
    fallback_vertex_count: int
    fill_distance_p95_voxels: float
    fill_distance_max_voxels: float
    harmonic_relative_residual_max: float
    retained_rgb_mae_srgb: float
    retained_rgb_psnr_srgb: float
    linear_rgb_sha256: str


@dataclass(frozen=True, slots=True)
class AppearanceValidationReport:
    schema_version: int
    target_split: str
    target_view_count: int
    sample_count: int
    visible_vertex_count: int
    visible_vertex_fraction: float
    rgb_mae_srgb: float
    rgb_psnr_srgb: float
    fixed_material_rgb_mae_srgb: float
    fixed_material_rgb_psnr_srgb: float
    psnr_gain_over_fixed_material: float


@dataclass(frozen=True, slots=True)
class AppearanceTransferReport:
    schema_version: int
    source_surface_tolerance_voxels: float
    vertex_count: int
    source_surface_vertex_count: int
    outside_source_surface_vertex_count: int
    inside_source_surface_vertex_count: int
    new_surface_vertex_fraction: float
    transferred_observed_vertex_fraction: float
    source_nearest_distance_p95_voxels: float
    source_nearest_distance_max_voxels: float
    linear_rgb_sha256: str


def _linear_rgb_sha256(linear_rgb: Float32Array) -> str:
    canonical = np.ascontiguousarray(linear_rgb, dtype="<f4")
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def linear_rgb_to_srgb_numpy(linear_rgb: Float32Array) -> Float32Array:
    """Encode finite NumPy linear RGB without changing its shape."""

    if (
        not isinstance(linear_rgb, np.ndarray)
        or linear_rgb.dtype != np.float32
        or linear_rgb.ndim < 1
        or linear_rgb.shape[-1] != 3
        or not np.isfinite(linear_rgb).all()
        or np.any((linear_rgb < 0.0) | (linear_rgb > 1.0))
    ):
        raise ContractError("linear_rgb must be finite float32[...,3] in [0,1]")
    encoded = np.where(
        linear_rgb <= 0.0031308,
        12.92 * linear_rgb,
        1.055 * np.power(linear_rgb, 1.0 / 2.4) - 0.055,
    )
    return np.ascontiguousarray(np.clip(encoded, 0.0, 1.0), dtype=np.float32)


def _srgb_to_linear(srgb: Float32Array) -> Float32Array:
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )
    return np.ascontiguousarray(np.clip(linear, 0.0, 1.0), dtype=np.float32)


def _bilinear_sample(
    image: Float32Array,
    pixels: Float32Array,
) -> Float32Array:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.float32
        or image.ndim not in {2, 3}
        or image.shape[0] == 0
        or image.shape[1] == 0
    ):
        raise ContractError("bilinear image must be non-empty float32[H,W,(C)]")
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.float32
        or pixels.ndim != 2
        or pixels.shape[1:] != (2,)
        or not np.isfinite(pixels).all()
    ):
        raise ContractError("bilinear pixels must be finite float32[N,2]")
    height, width = image.shape[:2]
    x = np.clip(pixels[:, 0], 0.0, float(width - 1))
    y = np.clip(pixels[:, 1], 0.0, float(height - 1))
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = np.ascontiguousarray(x - x0, dtype=np.float32)
    wy = np.ascontiguousarray(y - y0, dtype=np.float32)
    first = image[y0, x0]
    second = image[y0, x1]
    third = image[y1, x0]
    fourth = image[y1, x1]
    if image.ndim == 2:
        result = (
            (1.0 - wx) * (1.0 - wy) * first
            + wx * (1.0 - wy) * second
            + (1.0 - wx) * wy * third
            + wx * wy * fourth
        )
    else:
        result = (
            ((1.0 - wx) * (1.0 - wy))[:, None] * first
            + (wx * (1.0 - wy))[:, None] * second
            + ((1.0 - wx) * wy)[:, None] * third
            + (wx * wy)[:, None] * fourth
        )
    return np.ascontiguousarray(result, dtype=np.float32)


def _load_rgba(path: Path) -> Float32Array:
    try:
        with Image.open(path) as image:
            image.load()
            if image.mode != "RGBA":
                raise ContractError(f"appearance source must be RGBA: {path}")
            rgba = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    except (OSError, UnidentifiedImageError) as exc:
        raise ContractError(f"cannot decode appearance source: {path}") from exc
    if rgba.ndim != 3 or rgba.shape[2] != 4 or not np.isfinite(rgba).all():
        raise ContractError(f"appearance source is invalid: {path}")
    return np.ascontiguousarray(rgba, dtype=np.float32)


def _image_pixels(height: int, width: int) -> NDArray[np.int64]:
    v, u = np.meshgrid(
        np.arange(height, dtype=np.int64),
        np.arange(width, dtype=np.int64),
        indexing="ij",
    )
    return np.ascontiguousarray(
        np.stack((u.reshape(-1), v.reshape(-1)), axis=1),
        dtype=np.int64,
    )


def _render_visibility(
    renderer: NeuSSilhouetteRenderer,
    phi: torch.Tensor,
    bounds: torch.Tensor,
    scene: SceneSplit,
    view_index: int,
    pixels: NDArray[np.int64],
    device: torch.device,
) -> tuple[Float32Array, Float32Array]:
    depth_parts: list[np.ndarray] = []
    silhouette_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, pixels.shape[0], APPEARANCE_RAY_BATCH_SIZE):
            stop = min(start + APPEARANCE_RAY_BATCH_SIZE, pixels.shape[0])
            rays_numpy = make_rays(
                scene.cameras,
                np.full(stop - start, view_index, dtype=np.int64),
                np.ascontiguousarray(pixels[start:stop], dtype=np.int64),
            )
            render = renderer(
                phi,
                bounds,
                TorchRayBundle.from_numpy(rays_numpy, device),
            )
            depth_parts.append(render.depth[:, 0].cpu().numpy())
            silhouette_parts.append(render.silhouette[:, 0].cpu().numpy())
    shape = (scene.cameras.height, scene.cameras.width)
    return (
        np.ascontiguousarray(np.concatenate(depth_parts).reshape(shape), dtype=np.float32),
        np.ascontiguousarray(
            np.concatenate(silhouette_parts).reshape(shape),
            dtype=np.float32,
        ),
    )


def _view_observations(
    sdf: DenseSDF,
    mesh: MeshData,
    scene: SceneSplit,
    view_index: int,
    depth: Float32Array,
    silhouette: Float32Array,
) -> tuple[NDArray[np.int64], Float32Array, Float32Array]:
    pixels, camera_depth = project_world_points(
        scene.cameras,
        view_index,
        mesh.vertices,
    )
    inside = (
        (camera_depth > 0.0)
        & (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] <= scene.cameras.width - 1)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] <= scene.cameras.height - 1)
    )
    camera = scene.cameras.c2w[view_index, :3, 3]
    to_camera = camera[None, :] - mesh.vertices
    ray_distance = np.linalg.norm(to_camera, axis=1)
    facing = np.einsum(
        "ij,ij->i",
        mesh.vertex_normals,
        to_camera / ray_distance[:, None],
        optimize=True,
    )
    sampled_silhouette = _bilinear_sample(silhouette, pixels)
    sampled_depth = _bilinear_sample(depth, pixels) / np.maximum(
        sampled_silhouette,
        np.float32(1e-6),
    )
    rgba = _load_rgba(scene.image_paths[view_index])
    source_pixels = np.empty_like(pixels)
    source_pixels[:, 0] = (
        (pixels[:, 0] + 0.5) * (rgba.shape[1] / scene.cameras.width) - 0.5
    )
    source_pixels[:, 1] = (
        (pixels[:, 1] + 0.5) * (rgba.shape[0] / scene.cameras.height) - 0.5
    )
    sampled_rgba = _bilinear_sample(rgba, source_pixels)
    depth_error_voxels = np.abs(sampled_depth - ray_distance) / float(
        sdf.spec.spacing[0]
    )
    accepted = (
        inside
        & (facing >= MIN_FACING_COSINE)
        & (sampled_silhouette >= MIN_RENDERED_SILHOUETTE)
        & (sampled_rgba[:, 3] >= MIN_SOURCE_ALPHA)
        & (depth_error_voxels <= DEPTH_TOLERANCE_VOXELS)
    )
    indices = np.ascontiguousarray(np.flatnonzero(accepted), dtype=np.int64)
    colors = _srgb_to_linear(
        np.ascontiguousarray(sampled_rgba[accepted, :3], dtype=np.float32)
    )
    weights = (
        np.square(facing[accepted])
        * np.square(sampled_rgba[accepted, 3])
        * np.exp(
            -0.5
            * np.square(
                depth_error_voxels[accepted] / DEPTH_TOLERANCE_VOXELS
            )
        )
    )
    return indices, colors, np.ascontiguousarray(weights, dtype=np.float32)


def _mesh_adjacency(mesh: MeshData) -> tuple[csr_matrix, NDArray[np.int32]]:
    faces = mesh.faces
    edges = np.concatenate(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]),
        axis=0,
    )
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    row = np.concatenate((edges[:, 0], edges[:, 1]))
    column = np.concatenate((edges[:, 1], edges[:, 0]))
    adjacency = coo_matrix(
        (np.ones(row.size, dtype=np.float64), (row, column)),
        shape=(mesh.vertices.shape[0], mesh.vertices.shape[0]),
    ).tocsr()
    _, labels = connected_components(adjacency, directed=False)
    return adjacency, np.ascontiguousarray(labels, dtype=np.int32)


def _fill_unobserved_harmonic(
    mesh: MeshData,
    colors: Float32Array,
    observed: BoolArray,
) -> tuple[Float32Array, int, int, int, float, float, float]:
    if colors.shape != (mesh.vertices.shape[0], 3) or observed.shape != (
        mesh.vertices.shape[0],
    ):
        raise ContractError("appearance fill arrays do not match the mesh")
    if not bool(np.any(observed)):
        raise NumericalError("appearance fusion produced no observed vertices")
    adjacency, labels = _mesh_adjacency(mesh)
    component_count = int(labels.max()) + 1
    anchored = np.bincount(
        labels[observed],
        minlength=component_count,
    ) > 0
    fallback = ~observed & ~anchored[labels]
    fillable = ~observed & anchored[labels]
    result = np.array(colors, copy=True, dtype=np.float64)
    fallback_color = np.mean(result[observed], axis=0)
    result[fallback] = fallback_color

    relative_residual_max = 0.0
    if bool(np.any(fillable)):
        unknown = np.flatnonzero(fillable)
        known = np.flatnonzero(observed)
        degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
        laplacian = diags(degree[unknown]) - adjacency[unknown][:, unknown]
        right_hand_side = adjacency[unknown][:, known] @ result[known]
        preconditioner = diags(1.0 / degree[unknown])
        for channel in range(3):
            solution, info = cg(
                laplacian,
                right_hand_side[:, channel],
                M=preconditioner,
                rtol=HARMONIC_SOLVER_RTOL,
                atol=0.0,
                maxiter=HARMONIC_SOLVER_MAX_ITERATIONS,
            )
            if info != 0 or not np.isfinite(solution).all():
                raise NumericalError("harmonic appearance fill did not converge")
            result[unknown, channel] = solution
            residual = laplacian @ solution - right_hand_side[:, channel]
            denominator = max(
                float(np.linalg.norm(right_hand_side[:, channel])),
                1e-12,
            )
            relative_residual_max = max(
                relative_residual_max,
                float(np.linalg.norm(residual)) / denominator,
            )

    fill_distances: list[np.ndarray] = []
    for component in range(component_count):
        component_observed = np.flatnonzero((labels == component) & observed)
        component_fillable = np.flatnonzero((labels == component) & fillable)
        if component_fillable.size == 0:
            continue
        distance, _ = cKDTree(mesh.vertices[component_observed]).query(
            mesh.vertices[component_fillable],
            k=1,
            workers=1,
        )
        fill_distances.append(np.asarray(distance, dtype=np.float64))
    if fill_distances:
        all_distances = np.concatenate(fill_distances)
    else:
        all_distances = np.zeros(0, dtype=np.float64)
    distance_p95 = (
        float(np.percentile(all_distances, 95.0)) if all_distances.size else 0.0
    )
    distance_max = float(np.max(all_distances)) if all_distances.size else 0.0
    return (
        np.ascontiguousarray(np.clip(result, 0.0, 1.0), dtype=np.float32),
        int(np.count_nonzero(fillable)),
        int(np.count_nonzero(~anchored)),
        int(np.count_nonzero(fallback)),
        distance_p95,
        distance_max,
        relative_residual_max,
    )


def _surface_area_fraction(mesh: MeshData, selected: BoolArray) -> float:
    triangle = mesh.vertices[mesh.faces].astype(np.float64, copy=False)
    face_area = 0.5 * np.linalg.norm(
        np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]),
        axis=1,
    )
    vertex_area = np.zeros(mesh.vertices.shape[0], dtype=np.float64)
    np.add.at(
        vertex_area,
        mesh.faces.reshape(-1),
        np.repeat(face_area / 3.0, 3),
    )
    return float(np.sum(vertex_area[selected]) / np.sum(vertex_area))


def _psnr(mean_squared_error: float) -> float:
    if not math.isfinite(mean_squared_error) or mean_squared_error < 0.0:
        raise NumericalError("RGB mean squared error is invalid")
    return 120.0 if mean_squared_error <= 1e-12 else -10.0 * math.log10(
        mean_squared_error
    )


def _validate_scene(scene: SceneSplit) -> None:
    if (
        scene.cameras.height != APPEARANCE_IMAGE_SIZE
        or scene.cameras.width != APPEARANCE_IMAGE_SIZE
    ):
        raise ContractError(
            f"appearance cameras must be {APPEARANCE_IMAGE_SIZE}x"
            f"{APPEARANCE_IMAGE_SIZE}"
        )


def _renderer_inputs(
    sdf: DenseSDF,
    device: torch.device,
) -> tuple[NeuSSilhouetteRenderer, torch.Tensor, torch.Tensor]:
    phi = torch.from_numpy(np.array(sdf.phi, copy=True)).to(device)
    bounds = torch.from_numpy(np.array(sdf.spec.bounds, copy=True)).to(device)
    renderer = (
        NeuSSilhouetteRenderer(
            inverse_scale=scale_spec(sdf.spec.resolution).inverse_scale
        )
        .to(device)
        .eval()
    )
    return renderer, phi, bounds


def bake_vertex_appearance(
    sdf: DenseSDF,
    mesh: MeshData,
    scene: SceneSplit,
    device: torch.device | str,
) -> tuple[VertexAppearance, AppearanceBakeReport]:
    """Fuse all accepted training observations and harmonically fill unseen surface."""

    _validate_scene(scene)
    if scene.split != "train":
        raise ContractError("appearance baking requires the train split")
    torch_device = torch.device(device)
    renderer, phi, bounds = _renderer_inputs(sdf, torch_device)
    pixels = _image_pixels(scene.cameras.height, scene.cameras.width)
    vertex_count = mesh.vertices.shape[0]
    top_weights = np.full(
        (vertex_count, APPEARANCE_TOP_K),
        -np.inf,
        dtype=np.float32,
    )
    top_colors = np.zeros(
        (vertex_count, APPEARANCE_TOP_K, 3),
        dtype=np.float32,
    )
    observation_count = np.zeros(vertex_count, dtype=np.uint16)
    for view_index in range(scene.cameras.view_count):
        depth, silhouette = _render_visibility(
            renderer,
            phi,
            bounds,
            scene,
            view_index,
            pixels,
            torch_device,
        )
        indices, colors, weights = _view_observations(
            sdf,
            mesh,
            scene,
            view_index,
            depth,
            silhouette,
        )
        observation_count[indices] += np.uint16(1)
        slots = np.argmin(top_weights[indices], axis=1)
        accepted = weights > top_weights[indices, slots]
        accepted_indices = indices[accepted]
        accepted_slots = slots[accepted]
        top_weights[accepted_indices, accepted_slots] = weights[accepted]
        top_colors[accepted_indices, accepted_slots] = colors[accepted]

    retained = top_weights > 0.0
    observed = observation_count > 0
    positive_weights = np.where(retained, top_weights, 0.0)
    weight_sum = np.sum(positive_weights, axis=1, keepdims=True)
    fused = np.sum(top_colors * positive_weights[:, :, None], axis=1) / np.maximum(
        weight_sum,
        np.float32(1e-8),
    )
    confidence = np.max(positive_weights, axis=1)
    (
        filled,
        harmonic_count,
        fallback_component_count,
        fallback_vertex_count,
        fill_distance_p95_world,
        fill_distance_max_world,
        harmonic_residual,
    ) = _fill_unobserved_harmonic(
        mesh,
        np.ascontiguousarray(fused, dtype=np.float32),
        np.ascontiguousarray(observed, dtype=np.bool_),
    )
    spacing = float(sdf.spec.spacing[0])
    appearance = VertexAppearance(
        linear_rgb=filled,
        observed=np.ascontiguousarray(observed, dtype=np.bool_),
        observation_count=np.ascontiguousarray(observation_count, dtype=np.uint16),
        confidence=np.ascontiguousarray(confidence, dtype=np.float32),
    )
    predicted_srgb = linear_rgb_to_srgb_numpy(appearance.linear_rgb)[:, None, :]
    source_srgb = linear_rgb_to_srgb_numpy(top_colors)
    residual = predicted_srgb - source_srgb
    retained_rgb = residual[retained]
    retained_mae = float(np.mean(np.abs(retained_rgb)))
    retained_mse = float(np.mean(np.square(retained_rgb)))
    report = AppearanceBakeReport(
        schema_version=1,
        source_split=scene.split,
        source_view_count=scene.cameras.view_count,
        image_size=APPEARANCE_IMAGE_SIZE,
        depth_tolerance_voxels=DEPTH_TOLERANCE_VOXELS,
        minimum_source_alpha=MIN_SOURCE_ALPHA,
        minimum_rendered_silhouette=MIN_RENDERED_SILHOUETTE,
        minimum_facing_cosine=MIN_FACING_COSINE,
        top_k=APPEARANCE_TOP_K,
        vertex_count=vertex_count,
        observed_vertex_count=int(np.count_nonzero(observed)),
        observed_vertex_fraction=float(np.mean(observed)),
        multiply_observed_vertex_fraction=float(np.mean(observation_count >= 2)),
        observed_surface_area_fraction=_surface_area_fraction(mesh, observed),
        retained_observation_count=int(np.count_nonzero(retained)),
        observation_count_p50=float(np.percentile(observation_count, 50.0)),
        observation_count_p95=float(np.percentile(observation_count, 95.0)),
        harmonic_filled_vertex_count=harmonic_count,
        fallback_component_count=fallback_component_count,
        fallback_vertex_count=fallback_vertex_count,
        fill_distance_p95_voxels=fill_distance_p95_world / spacing,
        fill_distance_max_voxels=fill_distance_max_world / spacing,
        harmonic_relative_residual_max=harmonic_residual,
        retained_rgb_mae_srgb=retained_mae,
        retained_rgb_psnr_srgb=_psnr(retained_mse),
        linear_rgb_sha256=_linear_rgb_sha256(appearance.linear_rgb),
    )
    return appearance, report


def evaluate_vertex_appearance(
    sdf: DenseSDF,
    mesh: MeshData,
    appearance: VertexAppearance,
    scene: SceneSplit,
    material: GGXMaterial,
    device: torch.device | str,
) -> AppearanceValidationReport:
    """Evaluate baked vertex RGB against a held-out calibrated scene split."""

    _validate_scene(scene)
    if scene.split == "train":
        raise ContractError("appearance validation requires a held-out split")
    if appearance.vertex_count != mesh.vertices.shape[0]:
        raise ContractError("appearance and mesh vertex counts do not match")
    torch_device = torch.device(device)
    renderer, phi, bounds = _renderer_inputs(sdf, torch_device)
    pixels = _image_pixels(scene.cameras.height, scene.cameras.width)
    predicted_srgb = linear_rgb_to_srgb_numpy(appearance.linear_rgb)
    fixed_linear = np.broadcast_to(
        np.asarray(material.base_color, dtype=np.float32),
        appearance.linear_rgb.shape,
    ).copy()
    fixed_srgb = linear_rgb_to_srgb_numpy(fixed_linear)
    visible = np.zeros(appearance.vertex_count, dtype=np.bool_)
    absolute_error = 0.0
    squared_error = 0.0
    fixed_absolute_error = 0.0
    fixed_squared_error = 0.0
    scalar_count = 0
    sample_count = 0
    for view_index in range(scene.cameras.view_count):
        depth, silhouette = _render_visibility(
            renderer,
            phi,
            bounds,
            scene,
            view_index,
            pixels,
            torch_device,
        )
        indices, colors, _ = _view_observations(
            sdf,
            mesh,
            scene,
            view_index,
            depth,
            silhouette,
        )
        source_srgb = linear_rgb_to_srgb_numpy(colors)
        residual = predicted_srgb[indices] - source_srgb
        fixed_residual = fixed_srgb[indices] - source_srgb
        absolute_error += float(np.sum(np.abs(residual), dtype=np.float64))
        squared_error += float(np.sum(np.square(residual), dtype=np.float64))
        fixed_absolute_error += float(
            np.sum(np.abs(fixed_residual), dtype=np.float64)
        )
        fixed_squared_error += float(
            np.sum(np.square(fixed_residual), dtype=np.float64)
        )
        scalar_count += int(residual.size)
        sample_count += int(indices.size)
        visible[indices] = True
    if scalar_count == 0:
        raise NumericalError("appearance validation produced no visible samples")
    mse = squared_error / scalar_count
    fixed_mse = fixed_squared_error / scalar_count
    psnr = _psnr(mse)
    fixed_psnr = _psnr(fixed_mse)
    return AppearanceValidationReport(
        schema_version=1,
        target_split=scene.split,
        target_view_count=scene.cameras.view_count,
        sample_count=sample_count,
        visible_vertex_count=int(np.count_nonzero(visible)),
        visible_vertex_fraction=float(np.mean(visible)),
        rgb_mae_srgb=absolute_error / scalar_count,
        rgb_psnr_srgb=psnr,
        fixed_material_rgb_mae_srgb=fixed_absolute_error / scalar_count,
        fixed_material_rgb_psnr_srgb=fixed_psnr,
        psnr_gain_over_fixed_material=psnr - fixed_psnr,
    )


def evaluate_published_vertex_colors(
    sdf: DenseSDF,
    mesh: MeshData,
    linear_rgb: Float32Array,
    scene: SceneSplit,
    material: GGXMaterial,
    device: torch.device | str,
) -> AppearanceValidationReport:
    """Evaluate the quantized linear COLOR_0 values of a published GLB."""

    if (
        not isinstance(linear_rgb, np.ndarray)
        or linear_rgb.dtype != np.float32
        or linear_rgb.shape != (mesh.vertices.shape[0], 3)
        or not np.isfinite(linear_rgb).all()
        or np.any((linear_rgb < 0.0) | (linear_rgb > 1.0))
    ):
        raise ContractError(
            "published linear_rgb must be finite float32[N,3] in [0,1]"
        )
    count = linear_rgb.shape[0]
    published = VertexAppearance(
        linear_rgb=np.array(linear_rgb, copy=True, dtype=np.float32),
        observed=np.zeros(count, dtype=np.bool_),
        observation_count=np.zeros(count, dtype=np.uint16),
        confidence=np.zeros(count, dtype=np.float32),
    )
    return evaluate_vertex_appearance(
        sdf,
        mesh,
        published,
        scene,
        material,
        device,
    )


def _sample_sdf_points(sdf: DenseSDF, points: Float32Array) -> Float32Array:
    if (
        not isinstance(points, np.ndarray)
        or points.dtype != np.float32
        or points.ndim != 2
        or points.shape[1:] != (3,)
        or not np.isfinite(points).all()
    ):
        raise ContractError("SDF sample points must be finite float32[N,3]")
    bounds = sdf.spec.bounds
    if np.any(points < bounds[0]) or np.any(points > bounds[1]):
        raise ContractError("SDF sample point lies outside the scene bounds")
    resolution = sdf.spec.resolution
    normalized = (points - bounds[0]) / (bounds[1] - bounds[0])
    xyz = normalized * np.float32(resolution - 1)
    coordinates = np.stack((xyz[:, 2], xyz[:, 1], xyz[:, 0]), axis=0)
    sampled = map_coordinates(
        sdf.phi[0, 0],
        coordinates,
        order=1,
        mode="nearest",
        prefilter=False,
    )
    return np.ascontiguousarray(sampled, dtype=np.float32)


def transfer_vertex_appearance(
    source_sdf: DenseSDF,
    source_mesh: MeshData,
    source: VertexAppearance,
    edited_mesh: MeshData,
    material: GGXMaterial,
) -> tuple[VertexAppearance, AppearanceTransferReport]:
    """Transfer source colors and mark genuinely new CSG surface with material RGB."""

    if source.vertex_count != source_mesh.vertices.shape[0]:
        raise ContractError("source appearance and mesh vertex counts do not match")
    distance, nearest = cKDTree(source_mesh.vertices).query(
        edited_mesh.vertices,
        k=1,
        workers=1,
    )
    source_phi = _sample_sdf_points(source_sdf, edited_mesh.vertices)
    spacing = float(source_sdf.spec.spacing[0])
    tolerance = SOURCE_SURFACE_TOLERANCE_VOXELS * spacing
    outside_source = source_phi > tolerance
    inside_source = source_phi < -tolerance
    new_surface = outside_source | inside_source
    source_surface = ~new_surface
    colors = np.ascontiguousarray(source.linear_rgb[nearest], dtype=np.float32)
    colors[new_surface] = np.asarray(material.base_color, dtype=np.float32)
    observed = np.ascontiguousarray(source.observed[nearest], dtype=np.bool_)
    observation_count = np.ascontiguousarray(
        source.observation_count[nearest],
        dtype=np.uint16,
    )
    confidence = np.ascontiguousarray(source.confidence[nearest], dtype=np.float32)
    observed[new_surface] = False
    observation_count[new_surface] = np.uint16(0)
    confidence[new_surface] = np.float32(0.0)
    appearance = VertexAppearance(
        linear_rgb=colors,
        observed=observed,
        observation_count=observation_count,
        confidence=confidence,
    )
    source_distances = np.asarray(distance[source_surface], dtype=np.float64) / spacing
    report = AppearanceTransferReport(
        schema_version=1,
        source_surface_tolerance_voxels=SOURCE_SURFACE_TOLERANCE_VOXELS,
        vertex_count=appearance.vertex_count,
        source_surface_vertex_count=int(np.count_nonzero(source_surface)),
        outside_source_surface_vertex_count=int(np.count_nonzero(outside_source)),
        inside_source_surface_vertex_count=int(np.count_nonzero(inside_source)),
        new_surface_vertex_fraction=float(np.mean(new_surface)),
        transferred_observed_vertex_fraction=float(np.mean(observed)),
        source_nearest_distance_p95_voxels=(
            float(np.percentile(source_distances, 95.0))
            if source_distances.size
            else 0.0
        ),
        source_nearest_distance_max_voxels=(
            float(np.max(source_distances)) if source_distances.size else 0.0
        ),
        linear_rgb_sha256=_linear_rgb_sha256(appearance.linear_rgb),
    )
    return appearance, report
