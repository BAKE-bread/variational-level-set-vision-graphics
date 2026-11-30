"""World-coordinate trilinear sampling from 5D PyTorch volumes."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor

from gvls.errors import ContractError, NumericalError


def _validate(volume: Tensor, bounds: Tensor, points: Tensor) -> None:
    if (
        not isinstance(volume, Tensor)
        or volume.dtype != torch.float32
        or volume.ndim != 5
        or volume.shape[0] != 1
    ):
        raise ContractError("volume must be float32[1,C,D,H,W]")
    if (
        not isinstance(bounds, Tensor)
        or bounds.dtype != torch.float32
        or bounds.shape != (2, 3)
        or bounds.device != volume.device
    ):
        raise ContractError("bounds must be float32[2,3] on the volume device")
    if (
        not isinstance(points, Tensor)
        or points.dtype != torch.float32
        or points.ndim != 3
        or points.shape[2] != 3
        or points.device != volume.device
    ):
        raise ContractError("points must be float32[N,S,3] on the volume device")
    if not bool(torch.isfinite(volume).all()):
        raise NumericalError("volume contains NaN or Inf")
    if not bool(torch.isfinite(bounds).all()) or bool(torch.any(bounds[0] >= bounds[1])):
        raise ContractError("bounds must be finite with min strictly below max")
    if not bool(torch.isfinite(points).all()):
        raise NumericalError("sample points contain NaN or Inf")


def world_to_normalized(points: Tensor, bounds: Tensor) -> Tensor:
    """Map world xyz to grid_sample xyz with bounds exactly at -1 and +1."""

    return 2.0 * (points - bounds[0]) / (bounds[1] - bounds[0]) - 1.0


def sample_volume(volume: Tensor, bounds: Tensor, points: Tensor) -> Tensor:
    """Return trilinear samples as float32[N,S,C], using positive border padding."""

    _validate(volume, bounds, points)
    normalized = world_to_normalized(points, bounds)
    ray_count, sample_count, _ = normalized.shape
    grid = normalized.reshape(1, 1, ray_count, sample_count, 3)
    sampled = functional.grid_sample(
        volume,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    result = sampled[0, :, 0, :, :].permute(1, 2, 0)
    if not bool(torch.isfinite(result).all()):
        raise NumericalError("grid_sample produced NaN or Inf")
    return result


def sample_sdf(phi: Tensor, bounds: Tensor, points: Tensor) -> Tensor:
    """Return float32[N,S] samples from a one-channel SDF."""

    if phi.ndim != 5 or phi.shape[1] != 1:
        raise ContractError("phi must have shape [1,1,D,H,W]")
    return sample_volume(phi, bounds, points)[..., 0]
