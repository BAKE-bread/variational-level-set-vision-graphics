"""Torch ray-box and hierarchical ray-sampling operators."""

from __future__ import annotations

import torch
from torch import Tensor

from gvls.errors import ContractError, NumericalError
from gvls.render.contracts import TorchRayBundle


def _validate_bounds(bounds: Tensor, device: torch.device) -> None:
    if (
        not isinstance(bounds, Tensor)
        or bounds.dtype != torch.float32
        or bounds.shape != (2, 3)
        or bounds.device != device
    ):
        raise ContractError("bounds must be float32[2,3] on the ray device")
    if not bool(torch.isfinite(bounds).all()) or bool(torch.any(bounds[0] >= bounds[1])):
        raise ContractError("bounds must be finite with min strictly below max")


def ray_aabb_intersection_torch(
    rays: TorchRayBundle,
    bounds: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return forward near/far values; tangent contacts remain valid."""

    _validate_bounds(bounds, rays.origin.device)
    count = rays.ray_count
    near = torch.full(
        (count,),
        -torch.inf,
        dtype=torch.float32,
        device=rays.origin.device,
    )
    far = torch.full(
        (count,),
        torch.inf,
        dtype=torch.float32,
        device=rays.origin.device,
    )
    valid = torch.ones(count, dtype=torch.bool, device=rays.origin.device)
    for axis in range(3):
        origin = rays.origin[:, axis]
        direction = rays.direction[:, axis]
        parallel = torch.abs(direction) <= 1e-12
        valid = valid & ~(
            parallel & ((origin < bounds[0, axis]) | (origin > bounds[1, axis]))
        )
        safe_direction = torch.where(parallel, torch.ones_like(direction), direction)
        first = (bounds[0, axis] - origin) / safe_direction
        second = (bounds[1, axis] - origin) / safe_direction
        axis_near = torch.where(
            parallel,
            torch.full_like(direction, -torch.inf),
            torch.minimum(first, second),
        )
        axis_far = torch.where(
            parallel,
            torch.full_like(direction, torch.inf),
            torch.maximum(first, second),
        )
        near = torch.maximum(near, axis_near)
        far = torch.minimum(far, axis_far)
    near = torch.clamp_min(near, 0.0)
    valid = valid & (far >= near)
    near = torch.where(valid, near, torch.zeros_like(near))
    far = torch.where(valid, far, torch.zeros_like(far))
    if not bool(torch.isfinite(near).all()) or not bool(torch.isfinite(far).all()):
        raise NumericalError("ray-box intersection produced NaN or Inf")
    return near, far, valid


def stratified_depths(
    near: Tensor,
    far: Tensor,
    *,
    sample_count: int,
    perturb: bool,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample one ordered point from each equal-length ray interval."""

    if (
        near.dtype != torch.float32
        or far.dtype != torch.float32
        or near.ndim != 1
        or far.shape != near.shape
        or far.device != near.device
    ):
        raise ContractError("near and far must be matching float32[N] tensors")
    if not isinstance(sample_count, int) or sample_count < 2:
        raise ContractError("sample_count must be an integer >=2")
    if bool(torch.any(far < near)):
        raise ContractError("far must be greater than or equal to near")
    base = torch.arange(
        sample_count,
        dtype=torch.float32,
        device=near.device,
    )
    if perturb:
        offset = torch.rand(
            (near.shape[0], sample_count),
            dtype=torch.float32,
            device=near.device,
            generator=generator,
        )
    else:
        offset = torch.full(
            (near.shape[0], sample_count),
            0.5,
            dtype=torch.float32,
            device=near.device,
        )
    fractions = (base[None, :] + offset) / float(sample_count)
    return near[:, None] + (far - near)[:, None] * fractions


def importance_depths(
    depths: Tensor,
    interval_weights: Tensor,
    *,
    sample_count: int,
    perturb: bool,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Inverse-CDF sample depth intervals using detached coarse NeuS weights."""

    if (
        depths.dtype != torch.float32
        or interval_weights.dtype != torch.float32
        or depths.ndim != 2
        or interval_weights.shape != (depths.shape[0], depths.shape[1] - 1)
        or interval_weights.device != depths.device
    ):
        raise ContractError("depth/weight shapes must be [N,S] and [N,S-1]")
    if not isinstance(sample_count, int) or sample_count <= 0:
        raise ContractError("sample_count must be a positive integer")
    weights = interval_weights.detach() + torch.tensor(
        1e-5,
        dtype=torch.float32,
        device=depths.device,
    )
    probability = weights / torch.sum(weights, dim=1, keepdim=True)
    cdf = torch.cumsum(probability, dim=1)
    cdf = torch.cat((torch.zeros_like(cdf[:, :1]), cdf), dim=1)
    if perturb:
        u = torch.rand(
            (depths.shape[0], sample_count),
            dtype=torch.float32,
            device=depths.device,
            generator=generator,
        )
    else:
        u = (
            torch.arange(sample_count, dtype=torch.float32, device=depths.device)[
                None, :
            ]
            + 0.5
        ) / float(sample_count)
        u = u.expand(depths.shape[0], -1)
    indices_above = torch.searchsorted(
        cdf.contiguous(),
        u.contiguous(),
        right=True,
    ).clamp(min=1, max=depths.shape[1] - 1)
    indices_below = indices_above - 1
    cdf_below = torch.gather(cdf, 1, indices_below)
    cdf_above = torch.gather(cdf, 1, indices_above)
    depth_below = torch.gather(depths, 1, indices_below)
    depth_above = torch.gather(depths, 1, indices_above)
    denominator = cdf_above - cdf_below
    fraction = torch.where(
        denominator > 1e-8,
        (u - cdf_below) / denominator,
        torch.zeros_like(u),
    )
    sampled = depth_below + fraction * (depth_above - depth_below)
    if not bool(torch.isfinite(sampled).all()):
        raise NumericalError("importance sampling produced NaN or Inf")
    return sampled

