"""Fixed 16-step narrow-band double-well distance repair."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from gvls.errors import ContractError, NumericalError
from gvls.geometry.finite_difference import (
    backward_divergence_neumann,
    forward_gradient_neumann,
)

REPAIR_ITERATIONS = 16
NARROW_BAND_WIDTH_VOXELS = 6.0
TIME_STEP_FACTOR = 0.1


def double_well_diffusion_coefficient(gradient_norm: Tensor) -> Tensor:
    if gradient_norm.dtype != torch.float32:
        raise ContractError("gradient_norm must be float32")
    if not bool(torch.isfinite(gradient_norm).all()) or bool(
        torch.any(gradient_norm < 0.0)
    ):
        raise NumericalError("gradient_norm must be finite and non-negative")
    two_pi = torch.tensor(
        2.0 * math.pi,
        dtype=torch.float32,
        device=gradient_norm.device,
    )
    safe_norm = torch.clamp_min(gradient_norm, 1e-6)
    below = torch.sin(two_pi * gradient_norm) / (two_pi * safe_norm)
    below = torch.where(
        gradient_norm <= 1e-6,
        torch.ones_like(below),
        below,
    )
    above = 1.0 - 1.0 / safe_norm
    return torch.where(gradient_norm <= 1.0, below, above)


def repair_narrow_band(
    phi: Tensor,
    bounds: Tensor,
    *,
    active_mask: Tensor | None = None,
) -> Tensor:
    """Repair active |phi|<=6h voxels while fixing the six scene-box faces."""

    if (
        not isinstance(phi, Tensor)
        or phi.dtype != torch.float32
        or phi.ndim != 5
        or phi.shape[0:2] != (1, 1)
        or len(set(phi.shape[2:])) != 1
        or phi.shape[2] < 3
    ):
        raise ContractError("phi must be cubic float32[1,1,D,H,W]")
    if (
        not isinstance(bounds, Tensor)
        or bounds.dtype != torch.float32
        or bounds.shape != (2, 3)
        or bounds.device != phi.device
    ):
        raise ContractError("bounds must be float32[2,3] on the phi device")
    if not bool(torch.isfinite(phi).all()) or not bool(torch.isfinite(bounds).all()):
        raise NumericalError("phi and bounds must be finite")
    if active_mask is None:
        active = torch.ones_like(phi, dtype=torch.bool)
    else:
        if (
            not isinstance(active_mask, Tensor)
            or active_mask.dtype != torch.bool
            or active_mask.shape != phi.shape
            or active_mask.device != phi.device
        ):
            raise ContractError(
                "active_mask must be bool with the same shape and device as phi"
            )
        if not bool(torch.any(active_mask)):
            raise ContractError("active_mask must contain at least one active voxel")
        active = active_mask
    resolution_xyz = torch.tensor(
        [phi.shape[4] - 1, phi.shape[3] - 1, phi.shape[2] - 1],
        dtype=torch.float32,
        device=phi.device,
    )
    spacing = (bounds[1] - bounds[0]) / resolution_xyz
    if not bool(
        torch.allclose(
            spacing,
            spacing[0].expand_as(spacing),
            atol=1e-6,
            rtol=0.0,
        )
    ):
        raise ContractError("DRLSE repair requires isotropic voxel spacing")
    h = spacing[0]
    time_step = TIME_STEP_FACTOR * h * h
    result = phi.detach().clone()
    scene_boundary = torch.zeros(
        phi.shape[2:],
        dtype=torch.bool,
        device=phi.device,
    )
    scene_boundary[[0, -1], :, :] = True
    scene_boundary[:, [0, -1], :] = True
    scene_boundary[:, :, [0, -1]] = True
    for _ in range(REPAIR_ITERATIONS):
        gradient = forward_gradient_neumann(result, spacing)
        norm = torch.sqrt(
            torch.sum(gradient * gradient, dim=1, keepdim=True) + 1e-12
        )
        coefficient = double_well_diffusion_coefficient(norm)
        force = backward_divergence_neumann(coefficient * gradient, spacing)
        band = (
            torch.abs(result) <= NARROW_BAND_WIDTH_VOXELS * h
        ) & active & ~scene_boundary[None, None]
        result = torch.where(band, result + time_step * force, result)
        if not bool(torch.isfinite(result).all()):
            raise NumericalError("DRLSE repair produced NaN or Inf")
    if not bool(torch.any(result < 0.0)) or not bool(torch.any(result > 0.0)):
        raise NumericalError("DRLSE repair destroyed the zero level set")
    return result.contiguous()
