"""Held-out silhouette evaluation on a fixed ray set."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional
from torch import Tensor

from gvls.data.validation import FixedValidationBatch
from gvls.errors import ContractError, NumericalError
from gvls.render.contracts import TorchRayBundle
from gvls.render.neus import NeuSSilhouetteRenderer


@dataclass(frozen=True, slots=True)
class ValidationMetrics:
    silhouette_iou: float
    silhouette_bce: float
    valid_fraction: float
    foreground_fraction: float
    ray_count: int


def binary_silhouette_iou(
    predicted: Tensor,
    target: Tensor,
) -> Tensor:
    """Compute IoU at the fixed 0.5 threshold, including invalid rays as zero."""

    if (
        not isinstance(predicted, Tensor)
        or not isinstance(target, Tensor)
        or predicted.dtype != torch.float32
        or target.dtype != torch.float32
        or predicted.shape != target.shape
        or predicted.ndim != 2
        or predicted.shape[1] != 1
        or predicted.device != target.device
    ):
        raise ContractError("predicted and target must be matching float32[N,1]")
    if not bool(torch.isfinite(predicted).all()) or not bool(torch.isfinite(target).all()):
        raise NumericalError("IoU inputs contain NaN or Inf")
    predicted_binary = predicted >= 0.5
    target_binary = target >= 0.5
    intersection = torch.count_nonzero(predicted_binary & target_binary).to(torch.float32)
    union = torch.count_nonzero(predicted_binary | target_binary).to(torch.float32)
    if bool(union == 0):
        return torch.ones((), dtype=torch.float32, device=predicted.device)
    return intersection / union


def evaluate_fixed_validation(
    renderer: NeuSSilhouetteRenderer,
    phi: Tensor,
    bounds: Tensor,
    batch: FixedValidationBatch,
) -> ValidationMetrics:
    """Render one immutable validation batch without retaining gradients."""

    if not isinstance(renderer, NeuSSilhouetteRenderer):
        raise ContractError("renderer must be NeuSSilhouetteRenderer")
    device = phi.device
    rays = TorchRayBundle.from_numpy(batch.rays, device)
    target = torch.from_numpy(np.array(batch.target, copy=True)).to(device)
    previous_training = renderer.training
    renderer.eval()
    try:
        with torch.no_grad():
            result = renderer(phi, bounds, rays)
            iou = binary_silhouette_iou(result.silhouette, target)
            bce = functional.binary_cross_entropy(
                result.silhouette.clamp(1e-6, 1.0 - 1e-6),
                target,
            )
    finally:
        renderer.train(previous_training)
    if not bool(torch.isfinite(iou)) or not bool(torch.isfinite(bce)):
        raise NumericalError("validation metric is NaN or Inf")
    return ValidationMetrics(
        silhouette_iou=float(iou.detach().cpu()),
        silhouette_bce=float(bce.detach().cpu()),
        valid_fraction=float(result.valid.to(torch.float32).mean().cpu()),
        foreground_fraction=float(target.mean().cpu()),
        ray_count=batch.rays.origin.shape[0],
    )

