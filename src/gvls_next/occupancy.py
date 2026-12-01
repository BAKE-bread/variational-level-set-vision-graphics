"""Narrow-band occupancy grid for fast empty-space skipping in NeuS."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional
from numpy.typing import NDArray
from torch import Tensor

from gvls.errors import ContractError
from gvls_next.model import NeuralVariationalSDF


class OccupancyGrid:
    """Boolean 3D occupancy grid in (z, y, x) matching adaptive scene bounds."""

    def __init__(
        self,
        bounds: Tensor,
        resolution: int = 96,
        *,
        initial_occupancy: NDArray[np.bool_] | None = None,
    ) -> None:
        if bounds.shape != (2, 3):
            raise ContractError("bounds must be float32[2, 3]")
        if not 16 <= resolution <= 256:
            raise ContractError("occupancy resolution must lie in [16, 256]")
        self.bounds = bounds.detach().clone()
        self.device = self.bounds.device
        self.resolution = resolution
        self.spacing = float(
            (self.bounds[1, 0] - self.bounds[0, 0]).item() / (resolution - 1)
        )
        if initial_occupancy is not None:
            if initial_occupancy.shape != (resolution, resolution, resolution):
                raise ContractError("initial_occupancy shape mismatch")
            occ = torch.from_numpy(np.array(initial_occupancy, copy=True)).to(
                device=self.device,
                dtype=torch.bool,
            )
            # Dilate by 2 voxels so the initial surface has comfortable freedom to move
            occ_f = occ.to(torch.float32)[None, None]
            occ_f = functional.max_pool3d(occ_f, kernel_size=5, stride=1, padding=2)
            self.grid = occ_f[0, 0] > 0.5
        else:
            self.grid = torch.ones(
                (resolution, resolution, resolution),
                dtype=torch.bool,
                device=self.device,
            )

        # Precompute voxel centers for fast periodic SDF refresh
        axes = [
            torch.linspace(
                float(self.bounds[0, axis].item()),
                float(self.bounds[1, axis].item()),
                resolution,
                dtype=torch.float32,
                device=self.device,
            )
            for axis in range(3)
        ]
        zz, yy, xx = torch.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
        self._centers = torch.stack((xx, yy, zz), dim=-1).reshape(-1, 3)

    @torch.no_grad()
    def update_from_model(
        self,
        model: NeuralVariationalSDF,
        *,
        band_voxels: float = 3.0,
        chunk_size: int = 131072,
    ) -> float:
        """Refresh occupancy from live SDF: keep interior and narrow exterior band."""

        threshold = band_voxels * self.spacing
        total = self._centers.shape[0]
        sdf_vals = torch.empty(total, dtype=torch.float32, device=self.device)
        for start in range(0, total, chunk_size):
            stop = min(start + chunk_size, total)
            sdf_vals[start:stop] = model.forward_sdf(self._centers[start:stop])[:, 0]
        # Keep voxels inside object or within band_voxels outside zero level set
        occ = (sdf_vals <= threshold).reshape(
            self.resolution,
            self.resolution,
            self.resolution,
        )
        # Retain existing grid cells if the current SDF threshold yields an empty mask
        if bool(occ.any()):
            occ_f = occ.to(torch.float32)[None, None]
            occ_f = functional.max_pool3d(occ_f, kernel_size=3, stride=1, padding=1)
            self.grid = occ_f[0, 0] > 0.5
        return float(self.grid.to(torch.float32).mean().item())

    @torch.no_grad()
    def query(self, points: Tensor) -> Tensor:
        """Return bool mask of points falling inside occupied cells."""

        bmin = self.bounds[0]
        bmax = self.bounds[1]
        norm = (points - bmin) / (bmax - bmin)
        inside = (
            (norm[..., 0] >= 0.0)
            & (norm[..., 0] <= 1.0)
            & (norm[..., 1] >= 0.0)
            & (norm[..., 1] <= 1.0)
            & (norm[..., 2] >= 0.0)
            & (norm[..., 2] <= 1.0)
        )
        idx = torch.round(norm.clamp(0.0, 1.0) * (self.resolution - 1)).to(torch.int64)
        occ = self.grid[idx[..., 2], idx[..., 1], idx[..., 0]]
        return inside & occ

    @torch.no_grad()
    def tighten_ray_intervals(
        self,
        origins: Tensor,
        directions: Tensor,
        near: Tensor,
        far: Tensor,
        valid: Tensor,
        *,
        probe_steps: int = 96,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Tighten [near, far] per ray to the first/last occupied voxel hit."""

        n_rays = origins.shape[0]
        t_lin = torch.linspace(0.0, 1.0, probe_steps, device=self.device)
        depths = near[:, None] + (far - near)[:, None] * t_lin[None, :]
        pts = origins[:, None, :] + directions[:, None, :] * depths[:, :, None]
        occ = self.query(pts) & valid[:, None]
        any_hit = occ.any(dim=1)
        if not bool(any_hit.any()):
            return near, far, torch.zeros_like(valid)

        # Find earliest and latest occupied step along each ray
        step_idx = torch.arange(probe_steps, device=self.device)[None, :].expand(
            n_rays, probe_steps
        )
        first_idx = torch.where(
            occ, step_idx, torch.full_like(step_idx, probe_steps)
        ).min(dim=1).values
        last_idx = torch.where(
            occ, step_idx, torch.full_like(step_idx, -1)
        ).max(dim=1).values

        # Pad by 1 probe step on both ends for safe boundary margin
        first_idx = (first_idx - 1).clamp(0, probe_steps - 1)
        last_idx = (last_idx + 1).clamp(0, probe_steps - 1)
        row = torch.arange(n_rays, device=self.device)
        t_near = depths[row, first_idx]
        t_far = depths[row, last_idx]
        hit_valid = any_hit & ((t_far - t_near) > 1e-5)
        t_near = torch.where(hit_valid, t_near, near)
        t_far = torch.where(hit_valid, t_far, far)
        return t_near, t_far, hit_valid
