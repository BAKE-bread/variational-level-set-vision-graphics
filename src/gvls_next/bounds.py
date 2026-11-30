"""Adaptive cubic scene bounds and GPU visual-hull occupancy estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt  # type: ignore[import-untyped]

from gvls.data.contracts import SceneSplit
from gvls.errors import ContractError, NumericalError


@dataclass(frozen=True, slots=True)
class AdaptiveSceneBounds:
    """Isotropic cubic world-space bounds and coarse visual-hull occupancy."""

    bounds: NDArray[np.float32]  # float32[2, 3]
    object_min: NDArray[np.float32]  # float32[3]
    object_max: NDArray[np.float32]  # float32[3]
    center: NDArray[np.float32]  # float32[3]
    half_extent: float
    visual_hull_occupancy: NDArray[np.bool_]  # bool[R, R, R] in (z, y, x)
    visual_hull_sdf: NDArray[np.float32]  # float32[R, R, R] in (z, y, x)

    def to_tensor(self, device: torch.device) -> torch.Tensor:
        return torch.from_numpy(np.array(self.bounds, copy=True)).to(device)


@torch.no_grad()
def _project_visual_hull_gpu(
    scene: SceneSplit,
    bounds_min: NDArray[np.float32],
    bounds_max: NDArray[np.float32],
    resolution: int,
    device: torch.device,
    *,
    view_stride: int = 1,
    dilation_pixels: int = 1,
) -> NDArray[np.bool_]:
    """Compute a conservative multi-view visual hull occupancy grid on GPU/CPU."""

    if resolution < 16 or resolution > 256:
        raise ContractError("visual hull resolution must lie in [16, 256]")
    axes = [
        torch.linspace(
            float(bounds_min[axis]),
            float(bounds_max[axis]),
            resolution,
            dtype=torch.float32,
            device=device,
        )
        for axis in range(3)
    ]
    zz, yy, xx = torch.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    points = torch.stack((xx, yy, zz), dim=-1).reshape(-1, 3)

    height = scene.cameras.height
    width = scene.cameras.width

    masks_np = scene.silhouettes.mask
    masks_t = torch.from_numpy(np.array(masks_np, copy=True)).to(device)
    if dilation_pixels > 0:
        kernel = 2 * dilation_pixels + 1
        masks_f = masks_t.to(torch.float32).unsqueeze(1)
        masks_f = torch.nn.functional.max_pool2d(
            masks_f,
            kernel_size=kernel,
            stride=1,
            padding=dilation_pixels,
        )
        masks_t = masks_f.squeeze(1) > 0.5

    occupied = torch.ones(points.shape[0], dtype=torch.bool, device=device)
    view_indices = range(0, scene.cameras.view_count, max(1, view_stride))
    for view_index in view_indices:
        active_idx = torch.nonzero(occupied, as_tuple=False).squeeze(1)
        if active_idx.numel() == 0:
            break
        active_pts = points[active_idx]
        c2w = torch.from_numpy(
            np.array(scene.cameras.c2w[view_index], copy=True)
        ).to(device=device, dtype=torch.float32)
        k_mat = scene.cameras.intrinsics[view_index]
        fx = float(k_mat[0, 0])
        fy = float(k_mat[1, 1])
        cx = float(k_mat[0, 2])
        cy = float(k_mat[1, 2])
        trans = c2w[:3, 3]
        cam_pts = (active_pts - trans[None, :]) @ c2w[:3, :3]
        # OpenGL camera: forward is -Z, up is +Y, right is +X
        depth = -cam_pts[:, 2]
        valid_z = depth > 1e-4
        inv_z = 1.0 / depth.clamp_min(1e-4)
        u = cam_pts[:, 0] * inv_z * fx + cx - 0.5
        v = -cam_pts[:, 1] * inv_z * fy + cy - 0.5
        ui = torch.round(u).to(torch.int64)
        vi = torch.round(v).to(torch.int64)
        in_image = valid_z & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
        keep = torch.zeros_like(in_image)
        if bool(in_image.any()):
            view_mask = masks_t[view_index]
            keep[in_image] = view_mask[vi[in_image], ui[in_image]]
        occupied[active_idx] = keep

    return np.ascontiguousarray(
        occupied.reshape(resolution, resolution, resolution).cpu().numpy(),
        dtype=np.bool_,
    )


def _signed_distance_from_occupancy(
    occupancy: NDArray[np.bool_],
    spacing: float,
) -> NDArray[np.float32]:
    """Compute signed Euclidean distance (negative inside, positive outside)."""

    if not bool(np.any(occupancy)):
        raise NumericalError("visual hull occupancy is empty")
    outside_dist = distance_transform_edt(~occupancy) * spacing
    inside_dist = distance_transform_edt(occupancy) * spacing
    sdf = outside_dist - inside_dist
    return np.ascontiguousarray(sdf, dtype=np.float32)


def estimate_adaptive_bounds(
    scene: SceneSplit,
    *,
    device: torch.device | str = "cuda",
    search_half_extent: float = 2.0,
    minimum_half_extent: float = 1.2,
    margin: float = 0.20,
    probe_resolution: int = 96,
    occupancy_resolution: int = 96,
    dilation_pixels: int = 2,
) -> AdaptiveSceneBounds:
    """Estimate isotropic cubic bounds that enclose the full scene without clipping.

    Solves the v1 fixed [-1.2, 1.2]^3 clipping defect observed on Ship, Hotdog,
    and Mic while keeping [-1.2, 1.2]^3 centered at origin when the scene fits.
    """

    if scene.cameras.view_count < 4:
        raise ContractError("adaptive bounds estimation requires at least 4 views")
    if search_half_extent <= 0.0 or minimum_half_extent <= 0.0 or margin < 0.0:
        raise ContractError("bounds extents and margin must be positive")
    torch_device = torch.device(device)

    probe_min = np.full(3, -search_half_extent, dtype=np.float32)
    probe_max = np.full(3, search_half_extent, dtype=np.float32)
    probe_occ = _project_visual_hull_gpu(
        scene,
        probe_min,
        probe_max,
        probe_resolution,
        torch_device,
        view_stride=2,
        dilation_pixels=dilation_pixels,
    )
    if not bool(np.any(probe_occ)):
        # Retry with looser dilation for extremely thin foliage scenes.
        probe_occ = _project_visual_hull_gpu(
            scene,
            probe_min,
            probe_max,
            probe_resolution,
            torch_device,
            view_stride=4,
            dilation_pixels=max(4, dilation_pixels * 2),
        )
    if not bool(np.any(probe_occ)):
        raise NumericalError("could not locate occupied visual hull inside search cube")

    coords = np.linspace(
        -search_half_extent,
        search_half_extent,
        probe_resolution,
        dtype=np.float32,
    )
    z_idx, y_idx, x_idx = np.nonzero(probe_occ)
    obj_min = np.array(
        [coords[x_idx.min()], coords[y_idx.min()], coords[z_idx.min()]],
        dtype=np.float32,
    )
    obj_max = np.array(
        [coords[x_idx.max()], coords[y_idx.max()], coords[z_idx.max()]],
        dtype=np.float32,
    )

    max_abs = float(max(np.abs(obj_min).max(), np.abs(obj_max).max()))
    if max_abs + margin <= minimum_half_extent:
        center = np.zeros(3, dtype=np.float32)
        half_extent = float(minimum_half_extent)
    else:
        # Keep origin-centered when nearly symmetric, rounded up cleanly to 0.05.
        raw_extent = max_abs + margin
        half_extent = float(math.ceil(raw_extent * 20.0) / 20.0)
        center = np.zeros(3, dtype=np.float32)

    bounds_min = (center - half_extent).astype(np.float32)
    bounds_max = (center + half_extent).astype(np.float32)
    bounds = np.ascontiguousarray(
        np.stack((bounds_min, bounds_max), axis=0),
        dtype=np.float32,
    )

    occ = _project_visual_hull_gpu(
        scene,
        bounds_min,
        bounds_max,
        occupancy_resolution,
        torch_device,
        view_stride=1,
        dilation_pixels=dilation_pixels,
    )
    if not bool(np.any(occ)):
        occ = _project_visual_hull_gpu(
            scene,
            bounds_min,
            bounds_max,
            occupancy_resolution,
            torch_device,
            view_stride=2,
            dilation_pixels=max(4, dilation_pixels * 2),
        )
    spacing = float((bounds_max[0] - bounds_min[0]) / (occupancy_resolution - 1))
    vh_sdf = _signed_distance_from_occupancy(occ, spacing)

    return AdaptiveSceneBounds(
        bounds=bounds,
        object_min=obj_min,
        object_max=obj_max,
        center=center,
        half_extent=half_extent,
        visual_hull_occupancy=occ,
        visual_hull_sdf=vh_sdf,
    )
