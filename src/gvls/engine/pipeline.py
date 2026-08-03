"""Deterministic resumable execution of the fixed three-scale schedule."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from gvls.data.contracts import SceneSplit
from gvls.data.training import (
    NATURAL_SAMPLING_POLICY,
    NaturalStratifiedRaySampler,
    SamplingPolicy,
)
from gvls.data.validation import FixedValidationBatch
from gvls.engine.reconstruct import BestCheckpointTracker, ValidationEvent
from gvls.engine.schedule import (
    SCALE_SCHEDULE,
    ScaleSchedule,
    advance_scale,
    scale_spec,
)
from gvls.engine.trainer import SingleScaleTrainer, StepMetrics
from gvls.errors import ContractError
from gvls.io.atomic import canonical_json_bytes
from gvls.io.checkpoint import IMPLEMENTATION_VERSION
from gvls.render.contracts import TorchRayBundle


@dataclass(frozen=True, slots=True)
class RunSummary:
    completed: bool
    executed_steps: int
    global_iteration: int
    resolution: int
    stage_iteration: int
    best_validation_iou: float
    latest_validation_iou: float
    training_foreground_fraction: float
    validation_events: int
    last_step: StepMetrics | None


ProgressCallback = Callable[[StepMetrics, ValidationEvent | None, int, int], None]


def _expected_global_iteration(
    resolution: int,
    stage_iteration: int,
    *,
    schedule: ScaleSchedule = SCALE_SCHEDULE,
) -> int:
    offset = 0
    for spec in schedule:
        if spec.resolution == resolution:
            return offset + stage_iteration
        offset += spec.iterations
    raise ContractError("trainer resolution is outside the fixed schedule")


class ReconstructionLoop:
    """Run fixed batches, validation cadence, checkpoints, and scale transitions."""

    def __init__(
        self,
        trainer: SingleScaleTrainer,
        train_scene: SceneSplit,
        validation_batch: FixedValidationBatch,
        output_dir: Path | str,
        *,
        config_sha256: str,
        dataset_manifest_sha256: str,
        global_iteration: int,
        initial_best_iou: float = -1.0,
        initial_latest_iou: float = -1.0,
        seed: int = 3407,
        scale_schedule: ScaleSchedule = SCALE_SCHEDULE,
        sampling_policy: SamplingPolicy = NATURAL_SAMPLING_POLICY,
    ) -> None:
        if train_scene.split != "train":
            raise ContractError("reconstruction loop requires a training split")
        if not isinstance(global_iteration, int) or isinstance(global_iteration, bool):
            raise ContractError("global_iteration must be an integer")
        expected = _expected_global_iteration(
            int(trainer.phi.shape[2]),
            trainer.iteration,
            schedule=scale_schedule,
        )
        if global_iteration != expected:
            raise ContractError(
                f"global iteration {global_iteration} does not match schedule state {expected}"
            )
        self.trainer = trainer
        self.sampler = NaturalStratifiedRaySampler(
            train_scene,
            seed=seed,
            policy=sampling_policy,
        )
        self.global_iteration = global_iteration
        self.seed = seed
        self.scale_schedule = scale_schedule
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "training_metrics.jsonl"
        self.validation_metrics_path = (
            self.output_dir / "validation_metrics.jsonl"
        )
        self.tracker = BestCheckpointTracker(
            validation_batch,
            self.output_dir / "best.safetensors",
            latest_tensor_path=self.output_dir / "latest.safetensors",
            config_sha256=config_sha256,
            dataset_manifest_sha256=dataset_manifest_sha256,
            seed=seed,
            initial_best_iou=initial_best_iou,
            initial_latest_iou=initial_latest_iou,
        )

    def _append_metrics(self, metrics: StepMetrics) -> None:
        payload = {
            **asdict(metrics),
            "global_iteration": self.global_iteration,
            "implementation_version": IMPLEMENTATION_VERSION,
            "resolution": int(self.trainer.phi.shape[2]),
            "sampling_foreground_fraction": self.sampler.foreground_fraction,
            "sampling_policy": self.sampler.policy_name,
        }
        with self.metrics_path.open("ab") as stream:
            stream.write(canonical_json_bytes(payload))

    def _append_validation(self, event: ValidationEvent) -> None:
        payload = {
            **asdict(event.metrics),
            "best_tensor_sha256": (
                event.checkpoint.tensor_sha256
                if event.checkpoint is not None
                else None
            ),
            "global_iteration": self.global_iteration,
            "implementation_version": IMPLEMENTATION_VERSION,
            "is_best": event.is_best,
            "latest_tensor_sha256": (
                event.latest_checkpoint.tensor_sha256
                if event.latest_checkpoint is not None
                else None
            ),
            "resolution": int(self.trainer.phi.shape[2]),
            "sampling_foreground_fraction": self.sampler.foreground_fraction,
            "sampling_policy": self.sampler.policy_name,
            "stage_iteration": self.trainer.iteration,
        }
        with self.validation_metrics_path.open("ab") as stream:
            stream.write(canonical_json_bytes(payload))

    def _torch_generator(self, global_iteration: int) -> torch.Generator:
        generator = torch.Generator(device=self.trainer.phi.device)
        generator.manual_seed(self.seed * 1_000_003 + global_iteration)
        return generator

    def _training_tensors(
        self,
        global_iteration: int,
    ) -> tuple[
        TorchRayBundle,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        batch = self.sampler.sample_for_iteration(global_iteration, 8192)
        device = self.trainer.phi.device
        rays = TorchRayBundle.from_numpy(batch.rays, device)
        target = torch.from_numpy(np.array(batch.target, copy=True)).to(device)
        distance = torch.from_numpy(
            np.array(batch.boundary_distance, copy=True)
        ).to(device)
        sample_weight = (
            None
            if self.sampler.policy_name == NATURAL_SAMPLING_POLICY
            else torch.from_numpy(
                np.array(batch.sample_weight, copy=True)
            ).to(device)
        )
        return rays, target, distance, sample_weight

    def run(
        self,
        *,
        max_steps: int | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> RunSummary:
        if max_steps is not None and (
            not isinstance(max_steps, int)
            or isinstance(max_steps, bool)
            or max_steps <= 0
        ):
            raise ContractError("max_steps must be a positive integer when provided")
        if progress_callback is not None and not callable(progress_callback):
            raise ContractError("progress_callback must be callable when provided")
        executed = 0
        validation_events = 0
        last_step: StepMetrics | None = None
        completed = False
        while max_steps is None or executed < max_steps:
            current = scale_spec(
                int(self.trainer.phi.shape[2]),
                schedule=self.scale_schedule,
            )
            if self.trainer.iteration == current.iterations:
                if current.resolution == self.scale_schedule[-1].resolution:
                    completed = True
                    break
                self.trainer = advance_scale(
                    self.trainer,
                    schedule=self.scale_schedule,
                )
                self.tracker.reset_for_new_scale()
                current = scale_spec(
                    int(self.trainer.phi.shape[2]),
                    schedule=self.scale_schedule,
                )
            next_global_iteration = self.global_iteration + 1
            rays, target, distance, sample_weight = self._training_tensors(
                next_global_iteration
            )
            last_step = self.trainer.step(
                rays,
                target,
                distance,
                sample_weight=sample_weight,
                generator=self._torch_generator(next_global_iteration),
            )
            self.global_iteration = next_global_iteration
            executed += 1
            self._append_metrics(last_step)
            event: ValidationEvent | None = self.tracker.maybe_validate(
                self.trainer,
                global_iteration=self.global_iteration,
            )
            if event is not None:
                validation_events += 1
                self._append_validation(event)
            if progress_callback is not None:
                progress_callback(
                    last_step,
                    event,
                    self.global_iteration,
                    int(self.trainer.phi.shape[2]),
                )
        if (
            int(self.trainer.phi.shape[2])
            == self.scale_schedule[-1].resolution
            and self.trainer.iteration == self.scale_schedule[-1].iterations
        ):
            completed = True
        best_iou = self.tracker.best_iou
        latest_iou = self.tracker.latest_iou
        if not math.isfinite(best_iou) or not math.isfinite(latest_iou):
            raise ContractError("validation IoU became non-finite")
        return RunSummary(
            completed=completed,
            executed_steps=executed,
            global_iteration=self.global_iteration,
            resolution=int(self.trainer.phi.shape[2]),
            stage_iteration=self.trainer.iteration,
            best_validation_iou=best_iou,
            latest_validation_iou=latest_iou,
            training_foreground_fraction=self.sampler.foreground_fraction,
            validation_events=validation_events,
            last_step=last_step,
        )
