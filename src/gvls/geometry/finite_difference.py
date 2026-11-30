"""Differentiable finite differences for dense PyTorch SDF tensors."""

from __future__ import annotations

import torch
from torch import Tensor

from gvls.errors import ContractError, NumericalError


def _validate(phi: Tensor, spacing_xyz: Tensor) -> None:
    if not isinstance(phi, Tensor) or phi.dtype != torch.float32:
        raise ContractError("phi must be a float32 torch.Tensor")
    if phi.ndim != 5 or phi.shape[1] != 1 or min(phi.shape[2:]) < 3:
        raise ContractError("phi must have shape [B,1,D,H,W] with D,H,W>=3")
    if (
        not isinstance(spacing_xyz, Tensor)
        or spacing_xyz.dtype != torch.float32
        or spacing_xyz.shape != (3,)
        or spacing_xyz.device != phi.device
    ):
        raise ContractError("spacing_xyz must be float32[3] on the phi device")
    if not bool(torch.isfinite(phi).all()) or not bool(torch.isfinite(spacing_xyz).all()):
        raise NumericalError("phi and spacing_xyz must be finite")
    if bool(torch.any(spacing_xyz <= 0.0)):
        raise ContractError("spacing_xyz must be strictly positive")


def _derivative(phi: Tensor, spacing: Tensor, dimension: int) -> Tensor:
    size = phi.shape[dimension]
    left_slice = [slice(None)] * phi.ndim
    next_slice = [slice(None)] * phi.ndim
    left_slice[dimension] = slice(0, 1)
    next_slice[dimension] = slice(1, 2)
    left = (phi[tuple(next_slice)] - phi[tuple(left_slice)]) / spacing

    lower_slice = [slice(None)] * phi.ndim
    upper_slice = [slice(None)] * phi.ndim
    lower_slice[dimension] = slice(0, size - 2)
    upper_slice[dimension] = slice(2, size)
    middle = (phi[tuple(upper_slice)] - phi[tuple(lower_slice)]) / (
        torch.tensor(2.0, dtype=phi.dtype, device=phi.device) * spacing
    )

    previous_slice = [slice(None)] * phi.ndim
    right_slice = [slice(None)] * phi.ndim
    previous_slice[dimension] = slice(size - 2, size - 1)
    right_slice[dimension] = slice(size - 1, size)
    right = (phi[tuple(right_slice)] - phi[tuple(previous_slice)]) / spacing
    return torch.cat((left, middle, right), dim=dimension)


def central_gradient(phi: Tensor, spacing_xyz: Tensor) -> Tensor:
    """Return float32[B,3,D,H,W] derivatives ordered as (x,y,z)."""

    _validate(phi, spacing_xyz)
    derivative_x = _derivative(phi, spacing_xyz[0], dimension=4)
    derivative_y = _derivative(phi, spacing_xyz[1], dimension=3)
    derivative_z = _derivative(phi, spacing_xyz[2], dimension=2)
    gradient = torch.cat((derivative_x, derivative_y, derivative_z), dim=1)
    if not bool(torch.isfinite(gradient).all()):
        raise NumericalError("finite-difference gradient is non-finite")
    return gradient


def _forward_difference(phi: Tensor, spacing: Tensor, dimension: int) -> Tensor:
    size = phi.shape[dimension]
    current_slice = [slice(None)] * phi.ndim
    next_slice = [slice(None)] * phi.ndim
    current_slice[dimension] = slice(0, size - 1)
    next_slice[dimension] = slice(1, size)
    interior = (phi[tuple(next_slice)] - phi[tuple(current_slice)]) / spacing
    boundary_shape = list(phi.shape)
    boundary_shape[dimension] = 1
    boundary = torch.zeros(boundary_shape, dtype=phi.dtype, device=phi.device)
    return torch.cat((interior, boundary), dim=dimension)


def forward_gradient_neumann(phi: Tensor, spacing_xyz: Tensor) -> Tensor:
    """Forward gradient with a zero derivative on each positive boundary."""

    _validate(phi, spacing_xyz)
    derivative_x = _forward_difference(phi, spacing_xyz[0], dimension=4)
    derivative_y = _forward_difference(phi, spacing_xyz[1], dimension=3)
    derivative_z = _forward_difference(phi, spacing_xyz[2], dimension=2)
    gradient = torch.cat((derivative_x, derivative_y, derivative_z), dim=1)
    if not bool(torch.isfinite(gradient).all()):
        raise NumericalError("forward gradient is non-finite")
    return gradient


def _negative_adjoint_component(
    component: Tensor,
    spacing: Tensor,
    dimension: int,
) -> Tensor:
    size = component.shape[dimension]
    first_slice = [slice(None)] * component.ndim
    first_slice[dimension] = slice(0, 1)
    first = component[tuple(first_slice)] / spacing

    current_slice = [slice(None)] * component.ndim
    previous_slice = [slice(None)] * component.ndim
    current_slice[dimension] = slice(1, size - 1)
    previous_slice[dimension] = slice(0, size - 2)
    middle = (
        component[tuple(current_slice)] - component[tuple(previous_slice)]
    ) / spacing

    penultimate_slice = [slice(None)] * component.ndim
    penultimate_slice[dimension] = slice(size - 2, size - 1)
    last = -component[tuple(penultimate_slice)] / spacing
    return torch.cat((first, middle, last), dim=dimension)


def backward_divergence_neumann(vector: Tensor, spacing_xyz: Tensor) -> Tensor:
    """Negative adjoint of forward_gradient_neumann, returning [B,1,D,H,W]."""

    if (
        not isinstance(vector, Tensor)
        or vector.dtype != torch.float32
        or vector.ndim != 5
        or vector.shape[1] != 3
        or min(vector.shape[2:]) < 3
    ):
        raise ContractError("vector must be float32[B,3,D,H,W] with D,H,W>=3")
    if (
        not isinstance(spacing_xyz, Tensor)
        or spacing_xyz.dtype != torch.float32
        or spacing_xyz.shape != (3,)
        or spacing_xyz.device != vector.device
    ):
        raise ContractError("spacing_xyz must be float32[3] on the vector device")
    if not bool(torch.isfinite(vector).all()) or not bool(
        torch.isfinite(spacing_xyz).all()
    ):
        raise NumericalError("vector and spacing_xyz must be finite")
    if bool(torch.any(spacing_xyz <= 0.0)):
        raise ContractError("spacing_xyz must be strictly positive")
    divergence_x = _negative_adjoint_component(
        vector[:, 0:1],
        spacing_xyz[0],
        dimension=4,
    )
    divergence_y = _negative_adjoint_component(
        vector[:, 1:2],
        spacing_xyz[1],
        dimension=3,
    )
    divergence_z = _negative_adjoint_component(
        vector[:, 2:3],
        spacing_xyz[2],
        dimension=2,
    )
    divergence = divergence_x + divergence_y + divergence_z
    if not bool(torch.isfinite(divergence).all()):
        raise NumericalError("backward divergence is non-finite")
    return divergence

