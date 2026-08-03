"""Validation cadence, best-checkpoint selection, and safe resume wiring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from torch import Tensor, nn

from gvls.data.validation import FixedValidationBatch
from gvls.engine.evaluate import ValidationMetrics, evaluate_fixed_validation
from gvls.engine.schedule import SCALE_SCHEDULE, ScaleSchedule, scale_spec
from gvls.engine.trainer import SingleScaleTrainer
from gvls.errors import CheckpointMismatchError, ContractError, NumericalError
from gvls.io.checkpoint import (
    CheckpointMetadata,
    CheckpointPayload,
    CheckpointRecord,
    CheckpointStore,
    LoadedCheckpoint,
)
from gvls.loss.variational import BoundaryPolicy, LossWeights, VariationalEnergy
from gvls.render.neus import NeuSSilhouetteRenderer

VALIDATION_INTERVAL = 100


@dataclass(frozen=True, slots=True)
class ValidationEvent:
    metrics: ValidationMetrics
    is_best: bool
    checkpoint: CheckpointMetadata | None
    latest_checkpoint: CheckpointMetadata | None = None


def checkpoint_payload_from_trainer(
    trainer: SingleScaleTrainer,
) -> CheckpointPayload:
    if trainer.scene_boundary_minimum < trainer.scene_boundary_margin:
        raise NumericalError(
            "trainer SDF violates the scene-boundary constraint"
        )
    state = trainer.optimizer.state.get(trainer.phi)
    if state is None:
        raise ContractError("AdamW state is empty; at least one successful step is required")
    if frozenset(state) != {"step", "exp_avg", "exp_avg_sq"}:
        raise ContractError("AdamW tensor state fields do not match the fixed optimizer")
    return CheckpointPayload(
        phi=trainer.phi.detach(),
        optimizer_exp_avg=state["exp_avg"],
        optimizer_exp_avg_sq=state["exp_avg_sq"],
        optimizer_step=state["step"],
    )


class BestCheckpointTracker:
    """Evaluate every 100 successful stage steps and retain the highest IoU."""

    def __init__(
        self,
        validation_batch: FixedValidationBatch,
        tensor_path: Path | str,
        *,
        config_sha256: str,
        dataset_manifest_sha256: str,
        seed: int = 3407,
        latest_tensor_path: Path | str | None = None,
        initial_best_iou: float = -1.0,
        initial_latest_iou: float = -1.0,
    ) -> None:
        if not isinstance(validation_batch, FixedValidationBatch):
            raise ContractError("validation_batch must be FixedValidationBatch")
        self.validation_batch = validation_batch
        self.tensor_path = Path(tensor_path)
        self.latest_tensor_path = (
            Path(latest_tensor_path) if latest_tensor_path is not None else None
        )
        self.config_sha256 = config_sha256
        self.dataset_manifest_sha256 = dataset_manifest_sha256
        self.seed = seed
        if not -1.0 <= initial_best_iou <= 1.0 or not (
            -1.0 <= initial_latest_iou <= 1.0
        ):
            raise ContractError("initial validation IoUs must lie in [-1,1]")
        self.best_iou = float(initial_best_iou)
        self.latest_iou = float(initial_latest_iou)
        self.store = CheckpointStore()

    def reset_for_new_scale(self) -> None:
        """Start checkpoint selection afresh after a resolution transition."""

        self.best_iou = -1.0
        self.latest_iou = -1.0

    def maybe_validate(
        self,
        trainer: SingleScaleTrainer,
        *,
        global_iteration: int,
    ) -> ValidationEvent | None:
        if trainer.iteration == 0 or trainer.iteration % VALIDATION_INTERVAL != 0:
            return None
        if (
            not isinstance(global_iteration, int)
            or isinstance(global_iteration, bool)
            or global_iteration < trainer.iteration
        ):
            raise ContractError("global_iteration must be >= the stage iteration")
        metrics = evaluate_fixed_validation(
            trainer.renderer,
            trainer.phi,
            trainer.bounds,
            self.validation_batch,
        )
        self.latest_iou = metrics.silhouette_iou
        is_best = metrics.silhouette_iou > self.best_iou
        checkpoint = None
        record = CheckpointRecord(
            grid_resolution=int(trainer.phi.shape[2]),
            stage_iteration=trainer.iteration,
            global_iteration=global_iteration,
            validation_iou=metrics.silhouette_iou,
            seed=self.seed,
            config_sha256=self.config_sha256,
            dataset_manifest_sha256=self.dataset_manifest_sha256,
        )
        payload = checkpoint_payload_from_trainer(trainer)
        latest_checkpoint = None
        if self.latest_tensor_path is not None:
            latest_checkpoint = self.store.save(
                self.latest_tensor_path,
                payload,
                record,
            )
        if is_best:
            checkpoint = self.store.save(
                self.tensor_path,
                payload,
                record,
            )
            self.best_iou = metrics.silhouette_iou
        return ValidationEvent(
            metrics=metrics,
            is_best=is_best,
            checkpoint=checkpoint,
            latest_checkpoint=latest_checkpoint,
        )


def restore_single_scale_trainer(
    loaded: LoadedCheckpoint,
    bounds: Tensor,
    *,
    schedule: ScaleSchedule = SCALE_SCHEDULE,
    boundary_policy: BoundaryPolicy = "legacy_distance_v1",
    loss_weights: LossWeights | None = None,
) -> SingleScaleTrainer:
    """Rebuild the sole parameter and AdamW state for the same grid scale."""

    metadata = loaded.metadata
    spec = scale_spec(metadata.grid_resolution, schedule=schedule)
    if metadata.stage_iteration > spec.iterations:
        raise CheckpointMismatchError("checkpoint stage iteration exceeds its budget")
    device = bounds.device
    phi = nn.Parameter(
        loaded.payload.phi.detach().to(device).contiguous(),
        requires_grad=True,
    )
    trainer = SingleScaleTrainer(
        phi,
        bounds,
        NeuSSilhouetteRenderer(
            inverse_scale=spec.inverse_scale,
            coarse_samples=spec.coarse_samples,
            importance_samples=spec.importance_samples,
        ).to(device),
        VariationalEnergy(
            loss_weights,
            boundary_policy=boundary_policy,
        ).to(device),
        learning_rate=spec.learning_rate,
    )
    state: dict[str, Tensor] = trainer.optimizer.state[phi]
    state["step"] = loaded.payload.optimizer_step.detach().cpu().clone()
    state["exp_avg"] = loaded.payload.optimizer_exp_avg.detach().to(device).clone()
    state["exp_avg_sq"] = (
        loaded.payload.optimizer_exp_avg_sq.detach().to(device).clone()
    )
    trainer.enforce_scene_boundary_constraint()
    trainer.iteration = metadata.stage_iteration
    return trainer
