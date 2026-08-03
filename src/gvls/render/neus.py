"""NeuS-discretized differentiable silhouette renderer for a dense SDF."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from gvls.errors import ContractError, NumericalError
from gvls.geometry.finite_difference import central_gradient
from gvls.render.contracts import RenderBatch, TorchRayBundle
from gvls.render.rays import (
    importance_depths,
    ray_aabb_intersection_torch,
    stratified_depths,
)
from gvls.render.sampler import sample_sdf, sample_volume

COARSE_SAMPLES = 96
IMPORTANCE_SAMPLES = 32


def _neus_interval_weights(
    sdf: Tensor,
    inverse_scale: Tensor,
    ray_valid: Tensor,
) -> tuple[Tensor, Tensor]:
    cdf = torch.sigmoid(inverse_scale * sdf)
    previous = cdf[:, :-1]
    following = cdf[:, 1:]
    alpha = ((previous - following).clamp_min(0.0) / (previous + 1e-6)).clamp(
        min=0.0,
        max=1.0,
    )
    alpha = alpha * ray_valid[:, None].to(alpha.dtype)
    survival = 1.0 - alpha + 1e-7
    transmittance = torch.cumprod(
        torch.cat((torch.ones_like(survival[:, :1]), survival), dim=1),
        dim=1,
    )[:, :-1]
    weights = alpha * transmittance
    return alpha, weights


class NeuSSilhouetteRenderer(nn.Module):
    """Render silhouette probability, expected depth, and outward normal."""

    def __init__(
        self,
        *,
        inverse_scale: float,
        coarse_samples: int = COARSE_SAMPLES,
        importance_samples: int = IMPORTANCE_SAMPLES,
    ) -> None:
        super().__init__()
        if (
            not isinstance(inverse_scale, (int, float))
            or isinstance(inverse_scale, bool)
            or not 1.0 <= float(inverse_scale) <= 512.0
        ):
            raise ContractError("inverse_scale must lie in [1,512]")
        if (
            not isinstance(coarse_samples, int)
            or isinstance(coarse_samples, bool)
            or not 8 <= coarse_samples <= 1024
        ):
            raise ContractError("coarse_samples must lie in [8,1024]")
        if (
            not isinstance(importance_samples, int)
            or isinstance(importance_samples, bool)
            or not 1 <= importance_samples <= 512
        ):
            raise ContractError("importance_samples must lie in [1,512]")
        self.inverse_scale = float(inverse_scale)
        self.coarse_samples = coarse_samples
        self.importance_samples = importance_samples

    def forward(
        self,
        phi: Tensor,
        bounds: Tensor,
        rays: TorchRayBundle,
        *,
        generator: torch.Generator | None = None,
    ) -> RenderBatch:
        if (
            not isinstance(phi, Tensor)
            or phi.dtype != torch.float32
            or phi.ndim != 5
            or phi.shape[0:2] != (1, 1)
            or len(set(phi.shape[2:])) != 1
        ):
            raise ContractError("phi must be cubic float32[1,1,D,H,W]")
        if phi.device != rays.origin.device or bounds.device != phi.device:
            raise ContractError("phi, bounds, and rays must reside on one device")
        if not bool(torch.isfinite(phi).all()):
            raise NumericalError("phi contains NaN or Inf")

        near, far, box_valid = ray_aabb_intersection_torch(rays, bounds)
        ray_valid = box_valid & ((far - near) > 1e-7)
        coarse_depth = stratified_depths(
            near,
            far,
            sample_count=self.coarse_samples,
            perturb=self.training,
            generator=generator,
        )
        coarse_points = (
            rays.origin[:, None, :]
            + rays.direction[:, None, :] * coarse_depth[:, :, None]
        )
        coarse_sdf = sample_sdf(phi, bounds, coarse_points)
        inverse_scale = torch.tensor(
            self.inverse_scale,
            dtype=torch.float32,
            device=phi.device,
        )
        _, coarse_weights = _neus_interval_weights(
            coarse_sdf,
            inverse_scale,
            ray_valid,
        )
        fine_depth = importance_depths(
            coarse_depth,
            coarse_weights,
            sample_count=self.importance_samples,
            perturb=self.training,
            generator=generator,
        )
        depths = torch.sort(torch.cat((coarse_depth, fine_depth), dim=1), dim=1).values
        points = (
            rays.origin[:, None, :]
            + rays.direction[:, None, :] * depths[:, :, None]
        )
        sdf = sample_sdf(phi, bounds, points)
        _, weights = _neus_interval_weights(sdf, inverse_scale, ray_valid)
        mid_depth = 0.5 * (depths[:, :-1] + depths[:, 1:])
        silhouette = torch.sum(weights, dim=1, keepdim=True).clamp(0.0, 1.0)
        depth = torch.sum(weights * mid_depth, dim=1, keepdim=True)

        resolution_xyz = torch.tensor(
            [phi.shape[4] - 1, phi.shape[3] - 1, phi.shape[2] - 1],
            dtype=torch.float32,
            device=phi.device,
        )
        spacing_xyz = (bounds[1] - bounds[0]) / resolution_xyz
        gradient_volume = central_gradient(phi, spacing_xyz)
        point_gradient = sample_volume(gradient_volume, bounds, points)
        interval_normal = functional.normalize(
            0.5 * (point_gradient[:, :-1, :] + point_gradient[:, 1:, :]),
            dim=2,
            eps=1e-8,
        )
        normal_sum = torch.sum(weights[:, :, None] * interval_normal, dim=1)
        normal = functional.normalize(normal_sum, dim=1, eps=1e-8)
        normal = torch.where(
            (silhouette[:, 0] > 1e-4)[:, None],
            normal,
            torch.zeros_like(normal),
        )
        depth = torch.where(ray_valid[:, None], depth, torch.zeros_like(depth))
        silhouette = torch.where(
            ray_valid[:, None],
            silhouette,
            torch.zeros_like(silhouette),
        )
        normal = torch.where(ray_valid[:, None], normal, torch.zeros_like(normal))
        if not bool(torch.isfinite(weights).all()):
            raise NumericalError("NeuS weights contain NaN or Inf")
        return RenderBatch(
            silhouette=silhouette,
            depth=depth,
            normal=normal,
            valid=ray_valid,
        )
