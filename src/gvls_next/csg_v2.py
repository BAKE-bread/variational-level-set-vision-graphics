"""Production CG implicit modeling: multi-primitive & smooth-boolean CSG + DRLSE repair."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
from torch import Tensor

from gvls.errors import ContractError
from gvls.geometry.csg import tensor_sha256
from gvls.geometry.drlse import NARROW_BAND_WIDTH_VOXELS, repair_narrow_band

CGOperation = Literal[
    "union",
    "difference",
    "intersection",
    "smooth_union",
    "smooth_difference",
]


@dataclass(frozen=True, slots=True)
class CylinderPrimitive:
    """Axis-aligned vertical (Z) capped cylinder."""

    center: tuple[float, float, float]
    radius: float
    half_height: float


@dataclass(frozen=True, slots=True)
class TorusPrimitive:
    """Horizontal torus lying in XY plane around Z axis."""

    center: tuple[float, float, float]
    major_radius: float
    minor_radius: float


@dataclass(frozen=True, slots=True)
class BoxPrimitiveV2:
    """Rounded or sharp axis-aligned box."""

    center: tuple[float, float, float]
    half_extent: tuple[float, float, float]
    bevel_radius: float = 0.0


@dataclass(frozen=True, slots=True)
class SpherePrimitiveV2:
    center: tuple[float, float, float]
    radius: float


@dataclass(frozen=True, slots=True)
class PlaneCutPrimitive:
    """Half-space SDF: dot(x - point, unit_normal) (negative on kept side)."""

    point: tuple[float, float, float]
    normal: tuple[float, float, float]


CGPrimitive = (
    SpherePrimitiveV2
    | BoxPrimitiveV2
    | CylinderPrimitive
    | TorusPrimitive
    | PlaneCutPrimitive
)


@dataclass(frozen=True, slots=True)
class SmoothCSGCommand:
    """One CG implicit modeling command with optional C1 polynomial smooth fillet."""

    operation: CGOperation
    primitive: CGPrimitive
    smooth_k: float = 0.0

    def __post_init__(self) -> None:
        if self.operation in {"smooth_union", "smooth_difference"} and self.smooth_k <= 0.0:
            raise ContractError("smooth boolean operations require smooth_k > 0")
        if not math.isfinite(self.smooth_k) or self.smooth_k < 0.0:
            raise ContractError("smooth_k must be finite and non-negative")


def _grid_coords(shape: tuple[int, int, int], bounds: Tensor) -> Tensor:
    d, h, w = shape
    device = bounds.device
    xs = torch.linspace(float(bounds[0, 0]), float(bounds[1, 0]), w, device=device)
    ys = torch.linspace(float(bounds[0, 1]), float(bounds[1, 1]), h, device=device)
    zs = torch.linspace(float(bounds[0, 2]), float(bounds[1, 2]), d, device=device)
    zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")
    return torch.stack((xx, yy, zz), dim=-1)


def evaluate_primitive_sdf(
    primitive: CGPrimitive,
    coords: Tensor,  # [D, H, W, 3]
) -> Tensor:
    """Evaluate exact analytical signed distance field (negative inside)."""

    device = coords.device
    if isinstance(primitive, SpherePrimitiveV2):
        c = torch.tensor(primitive.center, dtype=torch.float32, device=device)
        return torch.linalg.vector_norm(coords - c, dim=-1) - float(primitive.radius)

    if isinstance(primitive, BoxPrimitiveV2):
        c = torch.tensor(primitive.center, dtype=torch.float32, device=device)
        b = torch.tensor(primitive.half_extent, dtype=torch.float32, device=device)
        r = float(primitive.bevel_radius)
        q = torch.abs(coords - c) - (b - r).clamp_min(1e-5)
        outside = torch.linalg.vector_norm(torch.clamp_min(q, 0.0), dim=-1)
        inside = torch.clamp_max(torch.amax(q, dim=-1), 0.0)
        return outside + inside - r

    if isinstance(primitive, CylinderPrimitive):
        c = torch.tensor(primitive.center, dtype=torch.float32, device=device)
        p = coords - c
        d_rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12) - float(
            primitive.radius
        )
        d_z = torch.abs(p[..., 2]) - float(primitive.half_height)
        outside = torch.sqrt(
            torch.clamp_min(d_rad, 0.0) ** 2 + torch.clamp_min(d_z, 0.0) ** 2 + 1e-12
        )
        inside = torch.clamp_max(torch.maximum(d_rad, d_z), 0.0)
        return outside + inside

    if isinstance(primitive, TorusPrimitive):
        c = torch.tensor(primitive.center, dtype=torch.float32, device=device)
        p = coords - c
        q_x = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12) - float(
            primitive.major_radius
        )
        return torch.sqrt(q_x * q_x + p[..., 2] ** 2 + 1e-12) - float(
            primitive.minor_radius
        )

    if isinstance(primitive, PlaneCutPrimitive):
        pt = torch.tensor(primitive.point, dtype=torch.float32, device=device)
        n = torch.tensor(primitive.normal, dtype=torch.float32, device=device)
        n = n / torch.linalg.vector_norm(n).clamp_min(1e-8)
        return torch.sum((coords - pt) * n, dim=-1)

    raise ContractError(f"unsupported primitive: {type(primitive)}")


def smooth_min_poly(a: Tensor, b: Tensor, k: float) -> Tensor:
    """Inigo Quilez cubic polynomial smooth minimum (C1 smooth fillet union)."""

    h = torch.clamp(0.5 + 0.5 * (b - a) / float(k), 0.0, 1.0)
    return b * (1.0 - h) + a * h - float(k) * h * (1.0 - h)


def smooth_max_poly(a: Tensor, b: Tensor, k: float) -> Tensor:
    """Polynomial smooth maximum (used for smooth difference / intersection)."""

    return -smooth_min_poly(-a, -b, k)


def apply_smooth_csg_and_repair(
    phi: Tensor,  # float32[1, 1, D, H, W]
    bounds: Tensor,  # float32[2, 3]
    commands: tuple[SmoothCSGCommand, ...],
    *,
    drlse_repair: bool = True,
) -> tuple[Tensor, dict[str, Any]]:
    """Apply smooth/exact multi-primitive CSG commands + local DRLSE repair."""

    if not commands:
        raise ContractError("commands must be non-empty")
    d, h, w = int(phi.shape[2]), int(phi.shape[3]), int(phi.shape[4])
    coords = _grid_coords((d, h, w), bounds)
    current = phi.detach().clone()
    records: list[dict[str, Any]] = []

    for idx, cmd in enumerate(commands):
        before_hash = tensor_sha256(current)
        neg_before = int(torch.count_nonzero(current < 0.0).item())
        prim_sdf = evaluate_primitive_sdf(cmd.primitive, coords)[None, None]

        if cmd.operation == "union":
            updated = torch.minimum(current, prim_sdf)
        elif cmd.operation == "difference":
            updated = torch.maximum(current, -prim_sdf)
        elif cmd.operation == "intersection":
            updated = torch.maximum(current, prim_sdf)
        elif cmd.operation == "smooth_union":
            updated = smooth_min_poly(current, prim_sdf, cmd.smooth_k)
        elif cmd.operation == "smooth_difference":
            updated = smooth_max_poly(current, -prim_sdf, cmd.smooth_k)
        else:
            raise ContractError(f"unsupported operation: {cmd.operation}")

        # Keep outer boundary faces strictly positive (>= 2h)
        spacing = float((bounds[1, 0] - bounds[0, 0]).item() / (w - 1))
        margin = 2.0 * spacing
        updated[:, :, [0, -1], :, :] = torch.clamp_min(
            updated[:, :, [0, -1], :, :], margin
        )
        updated[:, :, :, [0, -1], :] = torch.clamp_min(
            updated[:, :, :, [0, -1], :], margin
        )
        updated[:, :, :, :, [0, -1]] = torch.clamp_min(
            updated[:, :, :, :, [0, -1]], margin
        )

        changed = int(torch.count_nonzero(torch.abs(updated - current) > 1e-6).item())
        neg_after = int(torch.count_nonzero(updated < 0.0).item())
        records.append(
            {
                "index": idx,
                "operation": cmd.operation,
                "primitive": type(cmd.primitive).__name__,
                "params": asdict(cmd.primitive),
                "smooth_k": cmd.smooth_k,
                "before_sha256": before_hash,
                "after_sha256": tensor_sha256(updated),
                "changed_voxels": changed,
                "negative_voxels_before": neg_before,
                "negative_voxels_after": neg_after,
            }
        )
        current = updated

    repaired = current
    repair_changed = 0
    if drlse_repair:
        changed_mask = torch.abs(current - phi) > 1e-5
        if bool(changed_mask.any()):
            spacing = float((bounds[1, 0] - bounds[0, 0]).item() / (w - 1))
            support = (
                torch.nn.functional.max_pool3d(
                    changed_mask.to(torch.float32),
                    kernel_size=5,
                    stride=1,
                    padding=2,
                )
                > 0.0
            )
            band = torch.abs(current) <= NARROW_BAND_WIDTH_VOXELS * spacing
            boundary = torch.zeros((d, h, w), dtype=torch.bool, device=phi.device)
            boundary[[0, -1], :, :] = True
            boundary[:, [0, -1], :] = True
            boundary[:, :, [0, -1]] = True
            active = support & band & ~boundary[None, None]
            if bool(active.any()):
                repaired = repair_narrow_band(current, bounds, active_mask=active)
                repair_changed = int(torch.count_nonzero(repaired != current).item())

    edit_summary = {
        "schema_version": 2,
        "commands": records,
        "drlse_repair_enabled": drlse_repair,
        "drlse_repaired_voxels": repair_changed,
        "pre_repair_sha256": tensor_sha256(current),
        "post_repair_sha256": tensor_sha256(repaired),
    }
    return repaired, edit_summary
