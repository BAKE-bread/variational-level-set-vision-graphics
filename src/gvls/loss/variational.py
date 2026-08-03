"""Discrete generalized variational level-set energy."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, TypeAlias

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from gvls.errors import ContractError, NumericalError
from gvls.geometry.finite_difference import (
    central_gradient,
    forward_gradient_neumann,
)
from gvls.render.contracts import RenderBatch

BoundaryPolicy: TypeAlias = Literal[
    "legacy_distance_v1",
    "boundary_exponential_v2",
]
BOUNDARY_POLICIES: frozenset[str] = frozenset(
    {"legacy_distance_v1", "boundary_exponential_v2"}
)


@dataclass(frozen=True, slots=True)
class LossWeights:
    silhouette_bce: float = 1.0
    boundary_distance: float = 0.2
    surface_area: float = 0.0005
    drlse: float = 0.05
    box_boundary: float = 10.0

    def __post_init__(self) -> None:
        values = (
            self.silhouette_bce,
            self.boundary_distance,
            self.surface_area,
            self.drlse,
            self.box_boundary,
        )
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or value < 0.0
            for value in values
        ):
            raise ContractError("loss weights must be finite non-negative scalars")


@dataclass(frozen=True, slots=True)
class LossTerms:
    silhouette_bce: Tensor
    boundary_distance: Tensor
    surface_area: Tensor
    drlse: Tensor
    eikonal: Tensor
    box_boundary: Tensor
    total: Tensor

    def __post_init__(self) -> None:
        terms = (
            self.silhouette_bce,
            self.boundary_distance,
            self.surface_area,
            self.drlse,
            self.eikonal,
            self.box_boundary,
            self.total,
        )
        if any(
            not isinstance(term, Tensor)
            or term.dtype != torch.float32
            or term.ndim != 0
            for term in terms
        ):
            raise ContractError("every loss term must be a scalar float32 tensor")
        if any(not bool(torch.isfinite(term)) for term in terms):
            raise NumericalError("a variational loss term is NaN or Inf")

    def detached_metrics(self) -> dict[str, float]:
        return {
            "silhouette_bce": float(self.silhouette_bce.detach().cpu()),
            "boundary_distance": float(self.boundary_distance.detach().cpu()),
            "surface_area": float(self.surface_area.detach().cpu()),
            "drlse": float(self.drlse.detach().cpu()),
            "eikonal": float(self.eikonal.detach().cpu()),
            "box_boundary": float(self.box_boundary.detach().cpu()),
            "total": float(self.total.detach().cpu()),
        }


def smooth_dirac(phi: Tensor, epsilon: Tensor) -> Tensor:
    """Compact cosine Dirac approximation with support |phi|<=epsilon."""

    if epsilon.ndim != 0 or epsilon.dtype != torch.float32:
        raise ContractError("epsilon must be a scalar float32 tensor")
    if not bool(torch.isfinite(epsilon)) or bool(epsilon <= 0.0):
        raise ContractError("epsilon must be finite and positive")
    absolute = torch.abs(phi)
    inside = 0.5 / epsilon * (
        1.0 + torch.cos(torch.pi * phi / epsilon)
    )
    return torch.where(absolute <= epsilon, inside, torch.zeros_like(phi))


def double_well_density(gradient_norm: Tensor) -> Tensor:
    """Li et al. p2 density with minima at gradient norms zero and one."""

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
    below = (1.0 - torch.cos(two_pi * gradient_norm)) / (two_pi * two_pi)
    above = 0.5 * (gradient_norm - 1.0) ** 2
    return torch.where(gradient_norm <= 1.0, below, above)


def _validate_geometry(phi: Tensor, bounds: Tensor) -> Tensor:
    if (
        not isinstance(phi, Tensor)
        or phi.dtype != torch.float32
        or phi.ndim != 5
        or phi.shape[0:2] != (1, 1)
        or len(set(phi.shape[2:])) != 1
        or min(phi.shape[2:]) < 3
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
    if bool(torch.any(bounds[0] >= bounds[1])):
        raise ContractError("bounds minimum must be strictly below maximum")
    resolution_xyz = torch.tensor(
        [phi.shape[4] - 1, phi.shape[3] - 1, phi.shape[2] - 1],
        dtype=torch.float32,
        device=phi.device,
    )
    spacing = (bounds[1] - bounds[0]) / resolution_xyz
    if not bool(torch.allclose(spacing, spacing[0].expand_as(spacing), atol=1e-6, rtol=0.0)):
        raise ContractError("variational energy requires isotropic voxel spacing")
    return spacing


def _geometric_terms(
    phi: Tensor,
    bounds: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    spacing = _validate_geometry(phi, bounds)
    gradient = forward_gradient_neumann(phi, spacing)
    gradient_norm = torch.sqrt(torch.sum(gradient * gradient, dim=1, keepdim=True) + 1e-12)
    central = central_gradient(phi, spacing)
    central_norm = torch.sqrt(
        torch.sum(central * central, dim=1, keepdim=True) + 1e-12
    )
    h = spacing[0]
    voxel_volume = h * h * h
    epsilon = 1.5 * h
    surface_area = voxel_volume * torch.sum(
        smooth_dirac(phi, epsilon) * gradient_norm
    )
    drlse = voxel_volume * torch.sum(double_well_density(gradient_norm))

    boundary_mask = torch.zeros(
        phi.shape[2:],
        dtype=torch.bool,
        device=phi.device,
    )
    boundary_mask[[0, -1], :, :] = True
    boundary_mask[:, [0, -1], :] = True
    boundary_mask[:, :, [0, -1]] = True
    narrow_band = (
        torch.abs(phi.detach()) <= 2.0 * h
    ) & ~boundary_mask[None, None]
    if not bool(torch.any(narrow_band)):
        raise NumericalError("SDF contains no interior |phi|<=2h samples")
    eikonal = torch.mean((central_norm[narrow_band] - 1.0) ** 2)

    boundary_phi = phi[0, 0][boundary_mask]
    box_boundary = torch.mean(functional.relu(2.0 * h - boundary_phi) ** 2)
    return surface_area, drlse, eikonal, box_boundary


class VariationalEnergy(nn.Module):
    """Combine data and geometry terms using the sole production weights."""

    def __init__(
        self,
        weights: LossWeights | None = None,
        *,
        boundary_policy: BoundaryPolicy = "legacy_distance_v1",
    ) -> None:
        super().__init__()
        if boundary_policy not in BOUNDARY_POLICIES:
            raise ContractError(
                "boundary_policy must be legacy_distance_v1 or "
                "boundary_exponential_v2"
            )
        self.weights = weights if weights is not None else LossWeights()
        self.boundary_policy = boundary_policy

    def _boundary_term(
        self,
        predicted: Tensor,
        expected: Tensor,
        distance: Tensor,
        sample_weight: Tensor | None,
    ) -> Tensor:
        absolute_error = torch.abs(predicted - expected)
        if self.boundary_policy == "legacy_distance_v1":
            contribution = absolute_error * torch.abs(distance) / 20.0
            if sample_weight is None:
                return torch.mean(contribution)
            return torch.sum(contribution * sample_weight) / torch.sum(
                sample_weight
            )
        weight = torch.exp(
            -functional.relu(torch.abs(distance) - 1.0) / 2.0
        )
        if sample_weight is None:
            return torch.sum(absolute_error * weight) / torch.sum(weight)
        combined_weight = weight * sample_weight
        return torch.sum(absolute_error * combined_weight) / torch.sum(
            combined_weight
        )

    def forward(
        self,
        render: RenderBatch,
        target: Tensor,
        boundary_distance: Tensor,
        phi: Tensor,
        bounds: Tensor,
        *,
        sample_weight: Tensor | None = None,
    ) -> LossTerms:
        count = render.silhouette.shape[0]
        if (
            not isinstance(target, Tensor)
            or target.dtype != torch.float32
            or target.shape != (count, 1)
            or target.device != render.silhouette.device
        ):
            raise ContractError("target must be float32[N,1] on the render device")
        if (
            not isinstance(boundary_distance, Tensor)
            or boundary_distance.dtype != torch.float32
            or boundary_distance.shape != (count, 1)
            or boundary_distance.device != render.silhouette.device
        ):
            raise ContractError(
                "boundary_distance must be float32[N,1] on the render device"
            )
        if not bool(torch.isfinite(target).all()) or not bool(
            torch.isfinite(boundary_distance).all()
        ):
            raise NumericalError("training targets contain NaN or Inf")
        if bool(torch.any((target < 0.0) | (target > 1.0))):
            raise ContractError("target must lie in [0,1]")
        if bool(torch.any(torch.abs(boundary_distance) > 20.0)):
            raise ContractError("boundary_distance must lie in [-20,20]")
        if not bool(torch.any(render.valid)):
            raise ContractError("loss requires at least one valid ray")
        if sample_weight is not None:
            if (
                not isinstance(sample_weight, Tensor)
                or sample_weight.dtype != torch.float32
                or sample_weight.shape != (count, 1)
                or sample_weight.device != render.silhouette.device
            ):
                raise ContractError(
                    "sample_weight must be float32[N,1] on the render device"
                )
            if not bool(torch.isfinite(sample_weight).all()) or bool(
                torch.any(sample_weight <= 0.0)
            ):
                raise NumericalError("sample_weight must be finite and positive")

        predicted = render.silhouette[render.valid]
        expected = target[render.valid]
        distance = boundary_distance[render.valid]
        valid_weight = (
            sample_weight[render.valid]
            if sample_weight is not None
            else None
        )
        if valid_weight is None:
            silhouette_bce = functional.binary_cross_entropy(
                predicted.clamp(1e-6, 1.0 - 1e-6),
                expected,
                reduction="mean",
            )
        else:
            silhouette_pointwise = functional.binary_cross_entropy(
                predicted.clamp(1e-6, 1.0 - 1e-6),
                expected,
                reduction="none",
            )
            silhouette_bce = torch.sum(
                silhouette_pointwise * valid_weight
            ) / torch.sum(valid_weight)
        boundary_term = self._boundary_term(
            predicted,
            expected,
            distance,
            valid_weight,
        )
        surface_area, drlse, eikonal, box_boundary = _geometric_terms(
            phi,
            bounds,
        )
        total = (
            self.weights.silhouette_bce * silhouette_bce
            + self.weights.boundary_distance * boundary_term
            + self.weights.surface_area * surface_area
            + self.weights.drlse * (drlse + eikonal)
            + self.weights.box_boundary * box_boundary
        )
        return LossTerms(
            silhouette_bce=silhouette_bce,
            boundary_distance=boundary_term,
            surface_area=surface_area,
            drlse=drlse,
            eikonal=eikonal,
            box_boundary=box_boundary,
            total=total,
        )
