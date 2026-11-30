"""Transactional single-scale AdamW reconstruction step."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from gvls.errors import ContractError, NumericalError
from gvls.loss.variational import VariationalEnergy
from gvls.render.contracts import TorchRayBundle
from gvls.render.neus import NeuSSilhouetteRenderer


@dataclass(frozen=True, slots=True)
class StepMetrics:
    iteration: int
    gradient_norm: float
    silhouette_bce: float
    boundary_distance: float
    surface_area: float
    drlse: float
    eikonal: float
    box_boundary: float
    total: float
    boundary_minimum: float
    boundary_projected_voxels: int


@dataclass(frozen=True, slots=True)
class BoundaryProjectionReport:
    projected_voxels: int
    minimum_before: float
    minimum_after: float
    maximum_delta: float


class SingleScaleTrainer:
    """Own exactly one SDF parameter and its non-transferable AdamW state."""

    def __init__(
        self,
        phi: nn.Parameter,
        bounds: Tensor,
        renderer: NeuSSilhouetteRenderer,
        energy: VariationalEnergy,
        *,
        learning_rate: float,
    ) -> None:
        if (
            not isinstance(phi, nn.Parameter)
            or phi.dtype != torch.float32
            or phi.ndim != 5
            or phi.shape[0:2] != (1, 1)
            or len(set(phi.shape[2:])) != 1
            or not phi.is_leaf
        ):
            raise ContractError("phi must be a leaf cubic float32 nn.Parameter")
        if (
            not isinstance(bounds, Tensor)
            or bounds.dtype != torch.float32
            or bounds.shape != (2, 3)
            or bounds.device != phi.device
        ):
            raise ContractError("bounds must be float32[2,3] on the phi device")
        if not isinstance(renderer, NeuSSilhouetteRenderer):
            raise ContractError("renderer must be NeuSSilhouetteRenderer")
        if not isinstance(energy, VariationalEnergy):
            raise ContractError("energy must be VariationalEnergy")
        if (
            not isinstance(learning_rate, (int, float))
            or isinstance(learning_rate, bool)
            or not math.isfinite(float(learning_rate))
            or learning_rate <= 0.0
        ):
            raise ContractError("learning_rate must be finite and positive")
        if not bool(torch.isfinite(phi).all()) or not bool(torch.isfinite(bounds).all()):
            raise NumericalError("phi and bounds must be finite")
        if bool(torch.any(bounds[0] >= bounds[1])):
            raise ContractError("bounds minimum must be strictly below maximum")
        self.phi = phi
        self.bounds = bounds
        self.renderer = renderer
        self.energy = energy
        self.optimizer = torch.optim.AdamW(
            [self.phi],
            lr=float(learning_rate),
            weight_decay=0.0,
        )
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
            raise ContractError("trainer requires isotropic voxel spacing")
        boundary = torch.zeros(
            phi.shape,
            dtype=torch.bool,
            device=phi.device,
        )
        boundary[:, :, [0, -1], :, :] = True
        boundary[:, :, :, [0, -1], :] = True
        boundary[:, :, :, :, [0, -1]] = True
        self._scene_boundary_index = torch.where(boundary)
        self._scene_boundary_margin = 2.0 * spacing[0]
        self.initial_boundary_projection = (
            self.enforce_scene_boundary_constraint()
        )
        self.iteration = 0

    @property
    def scene_boundary_margin(self) -> float:
        return float(self._scene_boundary_margin.detach().cpu())

    @property
    def scene_boundary_minimum(self) -> float:
        with torch.no_grad():
            values = self.phi[self._scene_boundary_index]
            return float(values.min().detach().cpu())

    def enforce_scene_boundary_constraint(self) -> BoundaryProjectionReport:
        """Project the six scene faces to phi>=2h and align Adam moments."""

        with torch.no_grad():
            values = self.phi[self._scene_boundary_index]
            minimum_before = float(values.min().detach().cpu())
            projected = values < self._scene_boundary_margin
            projected_voxels = int(
                torch.count_nonzero(projected).detach().cpu()
            )
            maximum_delta = (
                float(
                    (
                        self._scene_boundary_margin - values[projected]
                    )
                    .max()
                    .detach()
                    .cpu()
                )
                if projected_voxels
                else 0.0
            )
            projected_values = torch.maximum(
                values,
                self._scene_boundary_margin,
            )
            self.phi[self._scene_boundary_index] = projected_values
            constrained = (
                projected_values <= self._scene_boundary_margin
            )
            state = self.optimizer.state.get(self.phi)
            if state is not None:
                for key in ("exp_avg", "exp_avg_sq"):
                    moment = state.get(key)
                    if isinstance(moment, Tensor):
                        boundary_moment = moment[
                            self._scene_boundary_index
                        ]
                        boundary_moment[constrained] = 0.0
                        moment[
                            self._scene_boundary_index
                        ] = boundary_moment
            minimum_after = float(projected_values.min().detach().cpu())
        if minimum_after < self.scene_boundary_margin:
            raise NumericalError("scene-boundary projection failed")
        return BoundaryProjectionReport(
            projected_voxels=projected_voxels,
            minimum_before=minimum_before,
            minimum_after=minimum_after,
            maximum_delta=maximum_delta,
        )

    def _optimizer_snapshot(self) -> dict[str, object] | None:
        state = self.optimizer.state.get(self.phi)
        if state is None:
            return None
        return {
            key: value.detach().clone() if isinstance(value, Tensor) else copy.deepcopy(value)
            for key, value in state.items()
        }

    def _restore(
        self,
        phi_snapshot: Tensor,
        optimizer_snapshot: dict[str, object] | None,
    ) -> None:
        with torch.no_grad():
            self.phi.copy_(phi_snapshot)
        if optimizer_snapshot is None:
            self.optimizer.state.pop(self.phi, None)
        else:
            state = self.optimizer.state[self.phi]
            state.clear()
            state.update(optimizer_snapshot)
        self.phi.grad = None

    def step(
        self,
        rays: TorchRayBundle,
        target: Tensor,
        boundary_distance: Tensor,
        *,
        sample_weight: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> StepMetrics:
        """Update once; any exception restores both SDF and AdamW tensor state."""

        phi_snapshot = self.phi.detach().clone()
        optimizer_snapshot = self._optimizer_snapshot()
        self.optimizer.zero_grad(set_to_none=True)
        try:
            render = self.renderer(
                self.phi,
                self.bounds,
                rays,
                generator=generator,
            )
            terms = self.energy(
                render,
                target,
                boundary_distance,
                self.phi,
                self.bounds,
                sample_weight=sample_weight,
            )
            if not bool(torch.isfinite(terms.total)):
                raise NumericalError("total loss is NaN or Inf")
            terms.total.backward()
            if self.phi.grad is None:
                raise NumericalError("SDF gradient was not produced")
            if not bool(torch.isfinite(self.phi.grad).all()):
                raise NumericalError("SDF gradient contains NaN or Inf")
            gradient_norm_tensor = torch.nn.utils.clip_grad_norm_(
                [self.phi],
                max_norm=1.0,
            )
            if not bool(torch.isfinite(gradient_norm_tensor)):
                raise NumericalError("gradient norm is NaN or Inf")
            self.optimizer.step()
            boundary_projection = (
                self.enforce_scene_boundary_constraint()
            )
            if not bool(torch.isfinite(self.phi).all()):
                raise NumericalError("AdamW produced a non-finite SDF")
        except Exception:
            self._restore(phi_snapshot, optimizer_snapshot)
            raise

        self.iteration += 1
        metrics = terms.detached_metrics()
        return StepMetrics(
            iteration=self.iteration,
            gradient_norm=float(gradient_norm_tensor.detach().cpu()),
            silhouette_bce=metrics["silhouette_bce"],
            boundary_distance=metrics["boundary_distance"],
            surface_area=metrics["surface_area"],
            drlse=metrics["drlse"],
            eikonal=metrics["eikonal"],
            box_boundary=metrics["box_boundary"],
            total=metrics["total"],
            boundary_minimum=boundary_projection.minimum_after,
            boundary_projected_voxels=(
                boundary_projection.projected_voxels
            ),
        )
