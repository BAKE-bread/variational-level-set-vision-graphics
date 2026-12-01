"""Exact dense-SDF Boolean editing with immutable edit provenance records."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Literal, cast

import torch
from torch import Tensor

from gvls.errors import ContractError, NumericalError

Operation = Literal["union", "difference", "intersection"]


@dataclass(frozen=True, slots=True)
class SpherePrimitive:
    center: tuple[float, float, float]
    radius: float

    def __post_init__(self) -> None:
        if len(self.center) != 3 or any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            for value in self.center
        ):
            raise ContractError("sphere center must contain three finite scalars")
        if (
            not isinstance(self.radius, (int, float))
            or isinstance(self.radius, bool)
            or not math.isfinite(float(self.radius))
            or self.radius <= 0.0
        ):
            raise ContractError("sphere radius must be finite and positive")


@dataclass(frozen=True, slots=True)
class BoxPrimitive:
    center: tuple[float, float, float]
    half_extent: tuple[float, float, float]

    def __post_init__(self) -> None:
        values = self.center + self.half_extent
        if len(self.center) != 3 or len(self.half_extent) != 3 or any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            for value in values
        ):
            raise ContractError("box center and half_extent must contain finite triples")
        if any(value <= 0.0 for value in self.half_extent):
            raise ContractError("box half_extent values must be positive")


Primitive = SpherePrimitive | BoxPrimitive


@dataclass(frozen=True, slots=True)
class EditCommand:
    operation: Operation
    primitive: Primitive

    def __post_init__(self) -> None:
        if self.operation not in {"union", "difference", "intersection"}:
            raise ContractError("CSG operation must be union/difference/intersection")
        if not isinstance(self.primitive, (SpherePrimitive, BoxPrimitive)):
            raise ContractError("unsupported CSG primitive")


@dataclass(frozen=True, slots=True)
class EditAuditRecord:
    index: int
    operation: str
    primitive: str
    before_sha256: str
    after_sha256: str
    changed_voxel_count: int
    negative_voxels_before: int
    negative_voxels_after: int


def parse_edit_commands(value: object) -> tuple[EditCommand, ...]:
    """Parse a strict JSON-compatible command array with no extra fields."""

    if not isinstance(value, list) or not value:
        raise ContractError("edit command document must be a non-empty array")
    commands: list[EditCommand] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ContractError(f"edit command {index} must be an object")
        operation_value = item.get("operation")
        if operation_value not in {"union", "difference", "intersection"}:
            raise ContractError(
                f"command {index} operation must be union/difference/intersection"
            )
        operation = cast(Operation, operation_value)
        primitive_name = item.get("primitive")
        if primitive_name == "sphere":
            if set(item) != {"operation", "primitive", "center", "radius"}:
                raise ContractError(f"sphere command {index} fields do not match schema")
            center = _float_triple(item["center"], f"command {index} center")
            primitive: Primitive = SpherePrimitive(
                center=center,
                radius=_positive_float(item["radius"], f"command {index} radius"),
            )
        elif primitive_name == "box":
            if set(item) != {"operation", "primitive", "center", "half_extent"}:
                raise ContractError(f"box command {index} fields do not match schema")
            primitive = BoxPrimitive(
                center=_float_triple(item["center"], f"command {index} center"),
                half_extent=_float_triple(
                    item["half_extent"],
                    f"command {index} half_extent",
                    positive=True,
                ),
            )
        else:
            raise ContractError(f"command {index} primitive must be sphere or box")
        commands.append(EditCommand(operation=operation, primitive=primitive))
    return tuple(commands)


def _positive_float(value: object, name: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ContractError(f"{name} must be finite and positive")
    return float(value)


def _float_triple(
    value: object,
    name: str,
    *,
    positive: bool = False,
) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ContractError(f"{name} must be an array of length three")
    converted: list[float] = []
    for item in value:
        if (
            not isinstance(item, (int, float))
            or isinstance(item, bool)
            or not math.isfinite(float(item))
            or (positive and float(item) <= 0.0)
        ):
            raise ContractError(f"{name} contains an invalid scalar")
        converted.append(float(item))
    return converted[0], converted[1], converted[2]


def _validate_volume(phi: Tensor, bounds: Tensor) -> None:
    if (
        not isinstance(phi, Tensor)
        or phi.dtype != torch.float32
        or phi.ndim != 5
        or phi.shape[0:2] != (1, 1)
        or len(set(phi.shape[2:])) != 1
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
    if not bool(torch.any(phi < 0.0)) or not bool(torch.any(phi > 0.0)):
        raise ContractError("phi must contain both signs")


def _validate_primitive_bounds(primitive: Primitive, bounds: Tensor) -> None:
    lower = bounds[0].detach().cpu().tolist()
    upper = bounds[1].detach().cpu().tolist()
    if isinstance(primitive, SpherePrimitive):
        minimum = [primitive.center[i] - primitive.radius for i in range(3)]
        maximum = [primitive.center[i] + primitive.radius for i in range(3)]
    else:
        minimum = [
            primitive.center[i] - primitive.half_extent[i] for i in range(3)
        ]
        maximum = [
            primitive.center[i] + primitive.half_extent[i] for i in range(3)
        ]
    if any(minimum[i] < lower[i] or maximum[i] > upper[i] for i in range(3)):
        raise ContractError("edit primitive crosses the scene bounds")


def _primitive_sdf(phi: Tensor, bounds: Tensor, primitive: Primitive) -> Tensor:
    depth, height, width = phi.shape[2:]
    x = torch.linspace(
        bounds[0, 0],
        bounds[1, 0],
        width,
        dtype=torch.float32,
        device=phi.device,
    )[None, None, None, :]
    y = torch.linspace(
        bounds[0, 1],
        bounds[1, 1],
        height,
        dtype=torch.float32,
        device=phi.device,
    )[None, None, :, None]
    z = torch.linspace(
        bounds[0, 2],
        bounds[1, 2],
        depth,
        dtype=torch.float32,
        device=phi.device,
    )[None, :, None, None]
    if isinstance(primitive, SpherePrimitive):
        distance = torch.sqrt(
            (x - primitive.center[0]) ** 2
            + (y - primitive.center[1]) ** 2
            + (z - primitive.center[2]) ** 2
        ) - primitive.radius
    else:
        qx = torch.abs(x - primitive.center[0]) - primitive.half_extent[0]
        qy = torch.abs(y - primitive.center[1]) - primitive.half_extent[1]
        qz = torch.abs(z - primitive.center[2]) - primitive.half_extent[2]
        outside = torch.sqrt(
            torch.relu(qx) ** 2 + torch.relu(qy) ** 2 + torch.relu(qz) ** 2
        )
        maximum = torch.maximum(torch.maximum(qx, qy), qz)
        distance = outside + torch.minimum(maximum, torch.zeros_like(maximum))
    return distance[None, :, :, :, :]


def tensor_sha256(phi: Tensor) -> str:
    contiguous = phi.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(str(tuple(contiguous.shape)).encode("ascii"))
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(contiguous.numpy().tobytes(order="C"))
    return digest.hexdigest()


def apply_exact_csg(
    phi: Tensor,
    bounds: Tensor,
    commands: tuple[EditCommand, ...],
) -> tuple[Tensor, tuple[EditAuditRecord, ...]]:
    """Apply all exact Boolean commands without mutating the input tensor."""

    _validate_volume(phi, bounds)
    if not isinstance(commands, tuple) or not commands:
        raise ContractError("commands must be a non-empty tuple")
    if any(not isinstance(command, EditCommand) for command in commands):
        raise ContractError("commands contains an invalid value")
    for command in commands:
        _validate_primitive_bounds(command.primitive, bounds)

    current = phi.detach().clone()
    audit: list[EditAuditRecord] = []
    for index, command in enumerate(commands):
        before_hash = tensor_sha256(current)
        negative_before = int(torch.count_nonzero(current < 0.0).detach().cpu())
        primitive_sdf = _primitive_sdf(current, bounds, command.primitive)
        if command.operation == "union":
            following = torch.minimum(current, primitive_sdf)
        elif command.operation == "difference":
            following = torch.maximum(current, -primitive_sdf)
        else:
            following = torch.maximum(current, primitive_sdf)
        if not bool(torch.isfinite(following).all()):
            raise NumericalError("CSG operation produced NaN or Inf")
        changed = int(torch.count_nonzero(following != current).detach().cpu())
        negative_after = int(torch.count_nonzero(following < 0.0).detach().cpu())
        audit.append(
            EditAuditRecord(
                index=index,
                operation=command.operation,
                primitive=(
                    "sphere"
                    if isinstance(command.primitive, SpherePrimitive)
                    else "box"
                ),
                before_sha256=before_hash,
                after_sha256=tensor_sha256(following),
                changed_voxel_count=changed,
                negative_voxels_before=negative_before,
                negative_voxels_after=negative_after,
            )
        )
        current = following
    if not bool(torch.any(current < 0.0)) or not bool(torch.any(current > 0.0)):
        raise ContractError("CSG result must contain both signs")
    return current, tuple(audit)
