"""PyTorch-side immutable ray and render result contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from gvls.errors import ContractError, NumericalError

if TYPE_CHECKING:
    from gvls.data.contracts import RayBundle


@dataclass(frozen=True, slots=True)
class TorchRayBundle:
    origin: Tensor
    direction: Tensor
    pixels: Tensor
    view_id: Tensor

    def __post_init__(self) -> None:
        tensors = (self.origin, self.direction, self.pixels, self.view_id)
        if any(not isinstance(value, Tensor) for value in tensors):
            raise ContractError("all TorchRayBundle fields must be torch.Tensor")
        count = self.origin.shape[0]
        if count == 0 or count > 8192:
            raise ContractError("TorchRayBundle ray count must be in [1,8192]")
        if self.origin.shape != (count, 3) or self.direction.shape != (count, 3):
            raise ContractError("origin and direction must have shape [N,3]")
        if self.pixels.shape != (count, 2) or self.view_id.shape != (count,):
            raise ContractError("pixels must be [N,2] and view_id must be [N]")
        if self.origin.dtype != torch.float32 or self.direction.dtype != torch.float32:
            raise ContractError("origin and direction must be float32")
        if self.pixels.dtype != torch.int64 or self.view_id.dtype != torch.int64:
            raise ContractError("pixels and view_id must be int64")
        device = self.origin.device
        if any(value.device != device for value in tensors):
            raise ContractError("all ray fields must reside on one device")
        if not bool(torch.isfinite(self.origin).all()) or not bool(
            torch.isfinite(self.direction).all()
        ):
            raise NumericalError("ray origin and direction must be finite")
        lengths = torch.linalg.vector_norm(self.direction, dim=1)
        if not bool(
            torch.allclose(lengths, torch.ones_like(lengths), atol=1e-5, rtol=0.0)
        ):
            raise ContractError("ray directions must be unit length within 1e-5")

    @classmethod
    def from_numpy(cls, rays: RayBundle, device: torch.device | str) -> TorchRayBundle:
        """Copy a validated NumPy RayBundle to one torch device."""

        return cls(
            origin=torch.from_numpy(np.array(rays.origin, copy=True)).to(device),
            direction=torch.from_numpy(np.array(rays.direction, copy=True)).to(device),
            pixels=torch.from_numpy(np.array(rays.pixels, copy=True)).to(device),
            view_id=torch.from_numpy(np.array(rays.view_id, copy=True)).to(device),
        )

    @property
    def ray_count(self) -> int:
        return int(self.origin.shape[0])


@dataclass(frozen=True, slots=True)
class RenderBatch:
    silhouette: Tensor
    depth: Tensor
    normal: Tensor
    valid: Tensor

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, Tensor)
            for value in (self.silhouette, self.depth, self.normal, self.valid)
        ):
            raise ContractError("all RenderBatch fields must be torch.Tensor")
        count = self.silhouette.shape[0]
        if self.silhouette.shape != (count, 1) or self.depth.shape != (count, 1):
            raise ContractError("silhouette and depth must have shape [N,1]")
        if self.normal.shape != (count, 3) or self.valid.shape != (count,):
            raise ContractError("normal must be [N,3] and valid must be [N]")
        if (
            self.silhouette.dtype != torch.float32
            or self.depth.dtype != torch.float32
            or self.normal.dtype != torch.float32
            or self.valid.dtype != torch.bool
        ):
            raise ContractError("render tensor dtypes violate the public contract")
        if not bool(torch.isfinite(self.silhouette).all()):
            raise NumericalError("silhouette contains NaN or Inf")
        if not bool(torch.isfinite(self.depth).all()):
            raise NumericalError("depth contains NaN or Inf")
        if not bool(torch.isfinite(self.normal).all()):
            raise NumericalError("normal contains NaN or Inf")
        if bool(torch.any((self.silhouette < 0.0) | (self.silhouette > 1.0))):
            raise NumericalError("silhouette lies outside [0,1]")
        if bool(torch.any(self.depth < 0.0)):
            raise NumericalError("depth must be non-negative")

    @property
    def transmittance(self) -> Tensor:
        """Final ray transmittance implied by the accumulated silhouette."""

        return 1.0 - self.silhouette
