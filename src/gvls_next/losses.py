"""Generalized variational level-set loss for neural multi-view SDF optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor

from gvls.errors import ContractError
from gvls_next.model import NeuralVariationalSDF
from gvls_next.renderer import NeuralRenderOutput


@dataclass(frozen=True, slots=True)
class VariationalLossWeights:
    """Loss weights balancing photometric fidelity, MVS NCC, PBR, and SDF quality."""

    rgb: float = 1.0
    silhouette_bce: float = 0.25
    eikonal: float = 0.28
    drlse: float = 0.03
    curvature: float = 0.0005
    box_boundary: float = 1.0
    free_space: float = 0.06
    orientation: float = 0.02
    patch_ncc: float = 0.06
    pbr_rgb: float = 0.50

    def __post_init__(self) -> None:
        for val in (
            self.rgb,
            self.silhouette_bce,
            self.eikonal,
            self.drlse,
            self.curvature,
            self.box_boundary,
            self.free_space,
            self.orientation,
            self.patch_ncc,
            self.pbr_rgb,
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ContractError("loss weights must be finite non-negative floats")


@dataclass(frozen=True, slots=True)
class VariationalLossResult:
    total: Tensor
    rgb: Tensor
    silhouette_bce: Tensor
    eikonal: Tensor
    drlse: Tensor
    curvature: Tensor
    box_boundary: Tensor
    free_space: Tensor
    orientation: Tensor
    patch_ncc: Tensor
    pbr_rgb: Tensor

    def as_floats(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach().cpu()),
            "rgb": float(self.rgb.detach().cpu()),
            "silhouette_bce": float(self.silhouette_bce.detach().cpu()),
            "eikonal": float(self.eikonal.detach().cpu()),
            "drlse": float(self.drlse.detach().cpu()),
            "curvature": float(self.curvature.detach().cpu()),
            "box_boundary": float(self.box_boundary.detach().cpu()),
            "free_space": float(self.free_space.detach().cpu()),
            "orientation": float(self.orientation.detach().cpu()),
            "patch_ncc": float(self.patch_ncc.detach().cpu()),
            "pbr_rgb": float(self.pbr_rgb.detach().cpu()),
        }


def double_well_drlse(grad_norm: Tensor) -> Tensor:
    """Li et al. p2 double-well potential with minima at |grad phi| in {0, 1}."""

    two_pi = 2.0 * math.pi
    below = (1.0 - torch.cos(two_pi * grad_norm)) / (two_pi * two_pi)
    above = 0.5 * torch.square(grad_norm - 1.0)
    return torch.where(grad_norm <= 1.0, below, above)


def sample_box_faces(
    bounds: Tensor,
    num_points: int,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Uniformly sample points on the 6 exterior faces of the cubic scene bounds."""

    device = bounds.device
    bmin = bounds[0]
    bmax = bounds[1]
    pts = bmin[None, :] + (bmax - bmin)[None, :] * torch.rand(
        (num_points, 3),
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    face = torch.randint(0, 6, (num_points,), device=device, generator=generator)
    axis = face // 2
    side = face % 2
    row = torch.arange(num_points, device=device)
    vals = torch.where(side == 0, bmin[axis], bmax[axis])
    pts[row, axis] = vals
    return pts


def compute_variational_loss(
    model: NeuralVariationalSDF,
    render: NeuralRenderOutput,
    target_rgb: Tensor,
    target_alpha: Tensor,
    background: Tensor,
    *,
    weights: VariationalLossWeights,
    fd_epsilon: float,
    curvature_scale: float = 1.0,
    patch_ncc_loss: Tensor | None = None,
    is_pinhole: Tensor | None = None,
    global_eikonal_samples: int = 1024,
    boundary_samples: int = 256,
    generator: torch.Generator | None = None,
) -> VariationalLossResult:
    """Evaluate joint photometric + MVS NCC + PBR + free-space + Eikonal + DRLSE energy."""

    device = render.rgb.device
    zero = torch.tensor(0.0, dtype=torch.float32, device=device)

    # Composite GT RGBA over the exact same per-ray random background
    gt_composited = target_rgb * target_alpha + background * (1.0 - target_alpha)
    rgb_loss = functional.smooth_l1_loss(render.rgb, gt_composited, beta=0.1)

    pbr_loss = (
        functional.smooth_l1_loss(render.pbr_rgb, gt_composited, beta=0.1)
        if render.pbr_rgb is not None
        else zero
    )
    if model.pbr_field is not None and render.pbr_rgb is not None:
        pbr_loss = pbr_loss + model.pbr_field.regularization_loss(
            render.pbr_roughness,
            render.pbr_metallic,
        )

    pred_sil = render.silhouette.clamp(1e-6, 1.0 - 1e-6)
    non_pinhole = (
        ~is_pinhole if is_pinhole is not None else torch.ones(pred_sil.shape[0], dtype=torch.bool, device=device)
    )
    if bool(non_pinhole.any()):
        sil_loss = functional.binary_cross_entropy(
            pred_sil[non_pinhole],
            target_alpha[non_pinhole],
        )
    else:
        sil_loss = zero

    # Free-space carving on true background rays (excluding sub-pixel wire-mesh pinholes!)
    bg_mask = (target_alpha[:, 0] < 0.05) & render.valid & non_pinhole
    if bool(bg_mask.any()):
        free_margin = 0.015 * model.half_extent
        free_space_loss = torch.mean(
            torch.square(functional.relu(free_margin - render.ray_min_sdf[bg_mask]))
        )
    else:
        free_space_loss = zero

    # Ref-NeRF / NeuS normal orientation penalty (penalizes inverted back-facing surface normals)
    if render.active_grad.shape[0] > 0:
        unit_n = functional.normalize(render.active_grad, dim=-1, eps=1e-8)
        dot_dn = torch.sum(render.active_ray_dirs * unit_n, dim=-1, keepdim=True)
        orient_loss = torch.mean(
            render.active_weights.detach() * torch.square(functional.relu(dot_dn))
        )
    else:
        orient_loss = zero

    ncc_val = patch_ncc_loss if patch_ncc_loss is not None else zero

    # Sample additional random interior points for global Eikonal/DRLSE stability
    bmin = model.bounds[0]
    bmax = model.bounds[1]
    rand_pts = bmin[None, :] + (bmax - bmin)[None, :] * torch.rand(
        (global_eikonal_samples, 3),
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    _, rand_grad, rand_lap = model.gradient_and_laplacian(rand_pts, fd_epsilon)

    if render.active_grad.shape[0] > 0:
        all_grad = torch.cat((render.active_grad, rand_grad), dim=0)
        surface_lap = render.active_laplacian
    else:
        all_grad = rand_grad
        surface_lap = rand_lap

    grad_norm = torch.sqrt(torch.sum(all_grad * all_grad, dim=-1) + 1e-12)
    eikonal_loss = torch.mean(torch.square(grad_norm - 1.0))
    drlse_loss = torch.mean(double_well_drlse(grad_norm))

    # Clamp extreme discrete Laplacian outliers to prevent training spikes
    curv_loss = torch.mean(torch.abs(surface_lap).clamp(max=100.0))

    # Enforce closed zero level set inside scene bounds: phi >= margin on the 6 faces
    face_pts = sample_box_faces(model.bounds, boundary_samples, generator=generator)
    face_sdf = model.forward_sdf(face_pts)
    margin = 0.05 * model.half_extent
    box_loss = torch.mean(torch.square(functional.relu(margin - face_sdf)))

    total = (
        weights.rgb * rgb_loss
        + weights.pbr_rgb * pbr_loss
        + weights.silhouette_bce * sil_loss
        + weights.free_space * free_space_loss
        + weights.orientation * orient_loss
        + weights.patch_ncc * ncc_val
        + weights.eikonal * eikonal_loss
        + weights.drlse * drlse_loss
        + (weights.curvature * curvature_scale) * curv_loss
        + weights.box_boundary * box_loss
    )
    return VariationalLossResult(
        total=total,
        rgb=rgb_loss,
        silhouette_bce=sil_loss,
        eikonal=eikonal_loss,
        drlse=drlse_loss,
        curvature=curv_loss,
        box_boundary=box_loss,
        free_space=free_space_loss,
        orientation=orient_loss,
        patch_ncc=ncc_val,
        pbr_rgb=pbr_loss,
    )
