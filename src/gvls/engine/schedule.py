"""The immutable 64^3 -> 128^3 -> 192^3 reconstruction schedule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from gvls.errors import ContractError, NumericalError

if TYPE_CHECKING:
    from gvls.engine.trainer import SingleScaleTrainer


@dataclass(frozen=True, slots=True)
class ScaleSpec:
    resolution: int
    iterations: int
    inverse_scale: float
    learning_rate: float
    coarse_samples: int
    importance_samples: int


ScaleSchedule: TypeAlias = tuple[ScaleSpec, ScaleSpec, ScaleSpec]


SCALE_SCHEDULE: ScaleSchedule = (
    ScaleSpec(64, 2_000, 16.0, 0.002, 96, 32),
    ScaleSpec(128, 4_000, 64.0, 0.001, 96, 32),
    ScaleSpec(192, 8_000, 128.0, 0.0005, 96, 32),
)


def schedule_with_iterations(
    iterations: tuple[int, int, int],
    *,
    coarse_samples: tuple[int, int, int] = (96, 96, 96),
    importance_samples: tuple[int, int, int] = (32, 32, 32),
) -> ScaleSchedule:
    """Return the fixed scales with config-provenanced stage budgets."""

    if (
        not isinstance(iterations, tuple)
        or len(iterations) != 3
        or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            or value % 100 != 0
            for value in iterations
        )
    ):
        raise ContractError(
            "scale iterations must be three positive multiples of 100"
        )
    if (
        not isinstance(coarse_samples, tuple)
        or len(coarse_samples) != 3
        or any(
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 8 <= value <= 1024
        for value in coarse_samples
        )
    ):
        raise ContractError("coarse sample counts must lie in [8,1024]")
    if (
        not isinstance(importance_samples, tuple)
        or len(importance_samples) != 3
        or any(
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 1 <= value <= 512
        for value in importance_samples
        )
    ):
        raise ContractError("importance sample counts must lie in [1,512]")
    return tuple(
        ScaleSpec(
            resolution=base.resolution,
            iterations=iteration_count,
            inverse_scale=base.inverse_scale,
            learning_rate=base.learning_rate,
            coarse_samples=coarse_count,
            importance_samples=importance_count,
        )
        for base, iteration_count, coarse_count, importance_count in zip(
            SCALE_SCHEDULE,
            iterations,
            coarse_samples,
            importance_samples,
            strict=True,
        )
    )  # type: ignore[return-value]


def scale_spec(
    resolution: int,
    *,
    schedule: ScaleSchedule = SCALE_SCHEDULE,
) -> ScaleSpec:
    for spec in schedule:
        if spec.resolution == resolution:
            return spec
    raise ContractError("resolution must be one of 64, 128, or 192")


def upsample_sdf_parameter(
    phi: Tensor,
    next_resolution: int,
) -> nn.Parameter:
    """Upsample one scheduled level and return a new leaf parameter."""

    if (
        not isinstance(phi, Tensor)
        or phi.dtype != torch.float32
        or phi.ndim != 5
        or phi.shape[0:2] != (1, 1)
        or len(set(phi.shape[2:])) != 1
    ):
        raise ContractError("phi must be cubic float32[1,1,D,H,W]")
    transitions = {64: 128, 128: 192}
    current_resolution = int(phi.shape[2])
    if transitions.get(current_resolution) != next_resolution:
        raise ContractError("only 64->128 and 128->192 transitions are accepted")
    if not bool(torch.isfinite(phi).all()):
        raise NumericalError("cannot upsample a non-finite SDF")
    with torch.no_grad():
        resized = functional.interpolate(
            phi.detach(),
            size=(next_resolution, next_resolution, next_resolution),
            mode="trilinear",
            align_corners=True,
        )
    parameter = nn.Parameter(resized.contiguous(), requires_grad=True)
    if not parameter.is_leaf:
        raise NumericalError("upsampled SDF must be a new leaf parameter")
    return parameter


def advance_scale(
    trainer: SingleScaleTrainer,
    *,
    schedule: ScaleSchedule = SCALE_SCHEDULE,
) -> SingleScaleTrainer:
    """Advance only after the exact iteration budget and rebuild AdamW empty."""

    from gvls.engine.trainer import SingleScaleTrainer
    from gvls.render.neus import NeuSSilhouetteRenderer

    if not isinstance(trainer, SingleScaleTrainer):
        raise ContractError("trainer must be SingleScaleTrainer")
    current = scale_spec(int(trainer.phi.shape[2]), schedule=schedule)
    if trainer.iteration != current.iterations:
        raise ContractError(
            f"scale {current.resolution} requires exactly {current.iterations} iterations"
        )
    if current.resolution == schedule[-1].resolution:
        raise ContractError("the 192^3 stage is final and cannot advance")
    next_resolution = {64: 128, 128: 192}[current.resolution]
    following = scale_spec(next_resolution, schedule=schedule)
    next_phi = upsample_sdf_parameter(trainer.phi, following.resolution)
    next_renderer = NeuSSilhouetteRenderer(
        inverse_scale=following.inverse_scale,
        coarse_samples=following.coarse_samples,
        importance_samples=following.importance_samples,
    ).to(next_phi.device)
    next_renderer.train(trainer.renderer.training)
    return SingleScaleTrainer(
        next_phi,
        trainer.bounds,
        next_renderer,
        trainer.energy,
        learning_rate=following.learning_rate,
    )
