"""Apply exact CSG commands followed by the mandatory DRLSE repair."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor

from gvls.errors import ContractError, NumericalError
from gvls.geometry.csg import (
    EditAuditRecord,
    EditCommand,
    apply_exact_csg,
    tensor_sha256,
)
from gvls.geometry.drlse import (
    NARROW_BAND_WIDTH_VOXELS,
    repair_narrow_band,
)

LOCAL_REPAIR_HALO_VOXELS = 2
MAXIMUM_REPAIR_ZERO_SHIFT_VOXELS = 0.75
REPAIR_TRUST_REGION_BISECTION_STEPS = 8


def _scene_boundary_minimum(phi: Tensor) -> Tensor:
    return min(
        phi[:, :, [0, -1]].min(),
        phi[:, :, :, [0, -1]].min(),
        phi[:, :, :, :, [0, -1]].min(),
    )


@dataclass(frozen=True, slots=True)
class EditRepairAudit:
    repair_metric_version: int
    repair_blend_factor: float
    repair_projection_steps: int
    active_voxels: int
    changed_voxels: int
    sign_changed_voxels: int
    changed_voxels_outside_active: int
    sign_changed_voxels_outside_active: int
    maximum_abs_delta: float
    maximum_sign_change_scalar_voxels: float
    maximum_sign_change_distance_voxels: float
    maximum_common_edge_zero_shift_voxels: float
    unconstrained_maximum_sign_change_distance_voxels: float
    unconstrained_maximum_common_edge_zero_shift_voxels: float
    lost_zero_crossing_edges: int
    gained_zero_crossing_edges: int


@dataclass(frozen=True, slots=True)
class EditResult:
    phi: Tensor
    exact_phi: Tensor
    command_audit: tuple[EditAuditRecord, ...]
    repair_audit: EditRepairAudit
    pre_repair_sha256: str
    post_repair_sha256: str


def _local_repair_domain(phi: Tensor, exact: Tensor, bounds: Tensor) -> Tensor:
    changed = exact != phi
    if not bool(torch.any(changed)):
        return torch.zeros_like(phi, dtype=torch.bool)
    kernel_size = 2 * LOCAL_REPAIR_HALO_VOXELS + 1
    support = functional.max_pool3d(
        changed.to(torch.float32),
        kernel_size=kernel_size,
        stride=1,
        padding=LOCAL_REPAIR_HALO_VOXELS,
    ) > 0.0
    resolution_xyz = torch.tensor(
        [phi.shape[4] - 1, phi.shape[3] - 1, phi.shape[2] - 1],
        dtype=torch.float32,
        device=phi.device,
    )
    spacing = (bounds[1] - bounds[0]) / resolution_xyz
    narrow_band = torch.abs(exact) <= NARROW_BAND_WIDTH_VOXELS * spacing[0]
    scene_boundary = torch.zeros(
        phi.shape[2:],
        dtype=torch.bool,
        device=phi.device,
    )
    scene_boundary[[0, -1], :, :] = True
    scene_boundary[:, [0, -1], :] = True
    scene_boundary[:, :, [0, -1]] = True
    domain = support & narrow_band & ~scene_boundary[None, None]
    return domain


def _incident_zero_crossing_distance(
    volume: Tensor,
    coordinates: Tensor,
) -> Tensor:
    center = volume[tuple(coordinates.unbind(dim=1))]
    minimum = torch.full_like(center, torch.inf)
    minimum = torch.where(center == 0.0, torch.zeros_like(minimum), minimum)
    for dimension in (2, 3, 4):
        for offset in (-1, 1):
            neighbor_axis = coordinates[:, dimension] + offset
            valid = (neighbor_axis >= 0) & (
                neighbor_axis < volume.shape[dimension]
            )
            positions = torch.nonzero(valid, as_tuple=False).squeeze(1)
            if positions.numel() == 0:
                continue
            neighbor_coordinates = coordinates[positions].clone()
            neighbor_coordinates[:, dimension] += offset
            neighbor = volume[
                tuple(neighbor_coordinates.unbind(dim=1))
            ]
            center_subset = center[positions]
            crosses = (center_subset < 0.0) != (neighbor < 0.0)
            if not bool(torch.any(crosses)):
                continue
            distance = torch.abs(center_subset) / (
                torch.abs(center_subset) + torch.abs(neighbor)
            )
            crossing_positions = positions[crosses]
            minimum[crossing_positions] = torch.minimum(
                minimum[crossing_positions],
                distance[crosses],
            )
    unresolved = torch.isinf(minimum)
    if not bool(torch.any(unresolved)):
        return minimum
    for z_offset in (-1, 0, 1):
        for y_offset in (-1, 0, 1):
            for x_offset in (-1, 0, 1):
                offsets = (z_offset, y_offset, x_offset)
                if sum(offset != 0 for offset in offsets) < 2:
                    continue
                valid = unresolved.clone()
                neighbor_coordinates = coordinates.clone()
                for dimension, offset in zip((2, 3, 4), offsets):
                    neighbor_coordinates[:, dimension] += offset
                    valid &= neighbor_coordinates[:, dimension] >= 0
                    valid &= (
                        neighbor_coordinates[:, dimension]
                        < volume.shape[dimension]
                    )
                positions = torch.nonzero(valid, as_tuple=False).squeeze(1)
                if positions.numel() == 0:
                    continue
                neighbor = volume[
                    tuple(neighbor_coordinates[positions].unbind(dim=1))
                ]
                center_subset = center[positions]
                crosses = (center_subset < 0.0) != (neighbor < 0.0)
                if not bool(torch.any(crosses)):
                    continue
                distance = torch.abs(center_subset) / (
                    torch.abs(center_subset) + torch.abs(neighbor)
                )
                distance *= math.sqrt(sum(offset * offset for offset in offsets))
                crossing_positions = positions[crosses]
                minimum[crossing_positions] = torch.minimum(
                    minimum[crossing_positions],
                    distance[crosses],
                )
    return minimum


def _measure_repair_displacement(
    exact: Tensor,
    repaired: Tensor,
    spacing: Tensor,
) -> tuple[float, float, float, int, int]:
    sign_changed = (repaired < 0.0) != (exact < 0.0)
    h = spacing[0]
    maximum_scalar = 0.0
    maximum_sign_distance = 0.0
    if bool(torch.any(sign_changed)):
        coordinates = torch.nonzero(sign_changed, as_tuple=False)
        maximum_scalar = float(
            (torch.max(torch.abs(exact[sign_changed])) / h).detach().cpu()
        )
        exact_distance = _incident_zero_crossing_distance(
            exact,
            coordinates,
        )
        repaired_distance = _incident_zero_crossing_distance(
            repaired,
            coordinates,
        )
        maximum_sign_distance = float(
            torch.max(exact_distance + repaired_distance).detach().cpu()
        )

    maximum_common_edge_shift = 0.0
    lost_edges = 0
    gained_edges = 0
    for dimension in (2, 3, 4):
        lower = [slice(None)] * exact.ndim
        upper = [slice(None)] * exact.ndim
        lower[dimension] = slice(None, -1)
        upper[dimension] = slice(1, None)
        lower_index = tuple(lower)
        upper_index = tuple(upper)
        exact_lower = exact[lower_index]
        exact_upper = exact[upper_index]
        repaired_lower = repaired[lower_index]
        repaired_upper = repaired[upper_index]
        exact_crossing = (exact_lower < 0.0) != (exact_upper < 0.0)
        repaired_crossing = (repaired_lower < 0.0) != (repaired_upper < 0.0)
        common = exact_crossing & repaired_crossing
        lost_edges += int(
            torch.count_nonzero(exact_crossing & ~repaired_crossing)
            .detach()
            .cpu()
        )
        gained_edges += int(
            torch.count_nonzero(repaired_crossing & ~exact_crossing)
            .detach()
            .cpu()
        )
        if bool(torch.any(common)):
            exact_fraction = exact_lower[common] / (
                exact_lower[common] - exact_upper[common]
            )
            repaired_fraction = repaired_lower[common] / (
                repaired_lower[common] - repaired_upper[common]
            )
            maximum_common_edge_shift = max(
                maximum_common_edge_shift,
                float(
                    torch.max(
                        torch.abs(exact_fraction - repaired_fraction)
                    )
                    .detach()
                    .cpu()
                ),
            )
    return (
        maximum_scalar,
        maximum_sign_distance,
        maximum_common_edge_shift,
        lost_edges,
        gained_edges,
    )


def _repair_within_trust_region(
    metrics: tuple[float, float, float, int, int],
) -> bool:
    return (
        all(math.isfinite(value) for value in metrics[:3])
        and metrics[1] <= MAXIMUM_REPAIR_ZERO_SHIFT_VOXELS
        and metrics[2] <= MAXIMUM_REPAIR_ZERO_SHIFT_VOXELS
    )


def _constrain_repair_displacement(
    exact: Tensor,
    candidate: Tensor,
    spacing: Tensor,
) -> tuple[
    Tensor,
    float,
    int,
    tuple[float, float, float, int, int],
    tuple[float, float, float, int, int],
]:
    unconstrained = _measure_repair_displacement(exact, candidate, spacing)
    if _repair_within_trust_region(unconstrained):
        return candidate, 1.0, 0, unconstrained, unconstrained

    lower = 0.0
    upper = 1.0
    accepted = exact.detach().clone()
    accepted_metrics = (0.0, 0.0, 0.0, 0, 0)
    delta = candidate - exact
    for _ in range(REPAIR_TRUST_REGION_BISECTION_STEPS):
        blend = 0.5 * (lower + upper)
        trial = exact + blend * delta
        trial_metrics = _measure_repair_displacement(exact, trial, spacing)
        if _repair_within_trust_region(trial_metrics):
            lower = blend
            accepted = trial
            accepted_metrics = trial_metrics
        else:
            upper = blend
    return (
        accepted.contiguous(),
        lower,
        REPAIR_TRUST_REGION_BISECTION_STEPS,
        unconstrained,
        accepted_metrics,
    )


class SDFEditor:
    """The sole production edit path: exact commands, then 16 repair steps."""

    def apply(
        self,
        phi: Tensor,
        bounds: Tensor,
        commands: tuple[EditCommand, ...],
    ) -> EditResult:
        if bool(_scene_boundary_minimum(phi) < 0.0):
            raise ContractError("input SDF crosses the scene bounds")
        exact, audit = apply_exact_csg(phi, bounds, commands)
        if bool(_scene_boundary_minimum(exact) < 0.0):
            raise ContractError("CSG result crosses the scene bounds")
        pre_repair_hash = tensor_sha256(exact)
        repair_domain = _local_repair_domain(phi, exact, bounds)
        candidate = (
            repair_narrow_band(
                exact,
                bounds,
                active_mask=repair_domain,
            )
            if bool(torch.any(repair_domain))
            else exact.detach().clone()
        )
        resolution_xyz = torch.tensor(
            [exact.shape[4] - 1, exact.shape[3] - 1, exact.shape[2] - 1],
            dtype=torch.float32,
            device=exact.device,
        )
        spacing = (bounds[1] - bounds[0]) / resolution_xyz
        (
            repaired,
            repair_blend_factor,
            repair_projection_steps,
            unconstrained_displacement,
            accepted_displacement,
        ) = _constrain_repair_displacement(exact, candidate, spacing)
        changed = repaired != exact
        sign_changed = (repaired < 0.0) != (exact < 0.0)
        changed_outside = changed & ~repair_domain
        sign_changed_outside = sign_changed & ~repair_domain
        changed_outside_count = int(
            torch.count_nonzero(changed_outside).detach().cpu()
        )
        sign_changed_outside_count = int(
            torch.count_nonzero(sign_changed_outside).detach().cpu()
        )
        if changed_outside_count or sign_changed_outside_count:
            raise NumericalError("local DRLSE repair changed voxels outside its domain")
        maximum_abs_delta = float(
            torch.max(torch.abs(repaired - exact)).detach().cpu()
        )
        if not math.isfinite(maximum_abs_delta):
            raise NumericalError("local DRLSE repair delta is non-finite")
        (
            maximum_sign_change_scalar_voxels,
            maximum_sign_change_distance_voxels,
            maximum_common_edge_zero_shift_voxels,
            lost_zero_crossing_edges,
            gained_zero_crossing_edges,
        ) = accepted_displacement
        displacement_metrics = (
            maximum_sign_change_scalar_voxels,
            maximum_sign_change_distance_voxels,
            maximum_common_edge_zero_shift_voxels,
        )
        if not all(math.isfinite(value) for value in displacement_metrics):
            raise NumericalError("local DRLSE displacement audit is non-finite")
        if (
            maximum_sign_change_distance_voxels
            > MAXIMUM_REPAIR_ZERO_SHIFT_VOXELS
        ):
            raise NumericalError(
                "local DRLSE sign-change displacement exceeds 0.75h"
            )
        if (
            maximum_common_edge_zero_shift_voxels
            > MAXIMUM_REPAIR_ZERO_SHIFT_VOXELS
        ):
            raise NumericalError(
                "local DRLSE common-edge zero shift exceeds 0.75h"
            )
        if bool(_scene_boundary_minimum(repaired) < 0.0):
            raise NumericalError("DRLSE repair crossed the scene bounds")
        repair_audit = EditRepairAudit(
            repair_metric_version=2,
            repair_blend_factor=repair_blend_factor,
            repair_projection_steps=repair_projection_steps,
            active_voxels=int(
                torch.count_nonzero(repair_domain).detach().cpu()
            ),
            changed_voxels=int(torch.count_nonzero(changed).detach().cpu()),
            sign_changed_voxels=int(
                torch.count_nonzero(sign_changed).detach().cpu()
            ),
            changed_voxels_outside_active=changed_outside_count,
            sign_changed_voxels_outside_active=sign_changed_outside_count,
            maximum_abs_delta=maximum_abs_delta,
            maximum_sign_change_scalar_voxels=(
                maximum_sign_change_scalar_voxels
            ),
            maximum_sign_change_distance_voxels=(
                maximum_sign_change_distance_voxels
            ),
            maximum_common_edge_zero_shift_voxels=(
                maximum_common_edge_zero_shift_voxels
            ),
            unconstrained_maximum_sign_change_distance_voxels=(
                unconstrained_displacement[1]
            ),
            unconstrained_maximum_common_edge_zero_shift_voxels=(
                unconstrained_displacement[2]
            ),
            lost_zero_crossing_edges=lost_zero_crossing_edges,
            gained_zero_crossing_edges=gained_zero_crossing_edges,
        )
        return EditResult(
            phi=repaired,
            exact_phi=exact.contiguous(),
            command_audit=audit,
            repair_audit=repair_audit,
            pre_repair_sha256=pre_repair_hash,
            post_repair_sha256=tensor_sha256(repaired),
        )
