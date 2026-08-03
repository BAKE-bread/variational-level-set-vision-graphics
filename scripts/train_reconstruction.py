"""Run or resume the complete fixed GVLS reconstruction schedule."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import cast

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required for reconstruction") from exc
try:
    from tqdm import tqdm
except ImportError as exc:
    raise SystemExit("tqdm is required for reconstruction progress") from exc
try:
    import yaml  # type: ignore[import-untyped]
except ImportError as exc:
    raise SystemExit("PyYAML is required for reconstruction configuration") from exc

from gvls.data.nerf_synthetic import EXPECTED_SCENES, load_scene_split
from gvls.data.contracts import SceneSplit
from gvls.data.training import (
    NATURAL_SAMPLING_POLICY,
    SAMPLING_POLICIES,
    SamplingPolicy,
)
from gvls.data.validation import build_fixed_validation_batch
from gvls.engine.initialize import initialize_visual_hull
from gvls.engine.pipeline import ReconstructionLoop
from gvls.engine.reconstruct import ValidationEvent, restore_single_scale_trainer
from gvls.engine.schedule import (
    ScaleSchedule,
    scale_spec,
    schedule_with_iterations,
)
from gvls.engine.trainer import SingleScaleTrainer, StepMetrics
from gvls.errors import ContractError
from gvls.io.atomic import sha256_file
from gvls.io.checkpoint import (
    CheckpointRecord,
    CheckpointStore,
    IMPLEMENTATION_VERSION,
    LoadedCheckpoint,
)
from gvls.io.configuration_transfer import write_configuration_transfer
from gvls.loss.variational import (
    BOUNDARY_POLICIES,
    BoundaryPolicy,
    LossWeights,
    VariationalEnergy,
)
from gvls.render.neus import NeuSSilhouetteRenderer


def _new_trainer(
    scene_name: str,
    scene: SceneSplit,
    device: torch.device,
    *,
    initialization_subvoxel_factor: int,
    scale_schedule: ScaleSchedule,
    boundary_policy: BoundaryPolicy,
    loss_weights: LossWeights,
) -> SingleScaleTrainer:
    artifact = (
        PROJECT_ROOT
        / "artifacts"
        / "stage_bc"
        / f"{scene_name}_initial_sdf_64.npz"
    )
    if initialization_subvoxel_factor == 1 and artifact.is_file():
        with np.load(artifact, allow_pickle=False) as archive:
            phi_numpy = np.ascontiguousarray(archive["phi"], dtype=np.float32)
            bounds_numpy = np.ascontiguousarray(archive["bounds"], dtype=np.float32)
    else:
        initialized = initialize_visual_hull(
            scene,
            subvoxel_factor=initialization_subvoxel_factor,
        )
        phi_numpy = initialized.phi.copy()
        bounds_numpy = initialized.spec.bounds.copy()
    phi = torch.nn.Parameter(
        torch.from_numpy(np.array(phi_numpy, copy=True)).to(device)
    )
    bounds = torch.from_numpy(np.array(bounds_numpy, copy=True)).to(device)
    first = scale_spec(64, schedule=scale_schedule)
    return SingleScaleTrainer(
        phi,
        bounds,
        NeuSSilhouetteRenderer(
            inverse_scale=first.inverse_scale,
            coarse_samples=first.coarse_samples,
            importance_samples=first.importance_samples,
        )
        .to(device)
        .train(),
        VariationalEnergy(
            loss_weights,
            boundary_policy=boundary_policy,
        ).to(device),
        learning_rate=first.learning_rate,
    )


def _training_configuration(
    config_path: Path,
) -> tuple[
    int,
    ScaleSchedule,
    BoundaryPolicy,
    LossWeights,
    SamplingPolicy,
]:
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise SystemExit(f"cannot read reconstruction config: {config_path}") from exc
    if not isinstance(payload, dict):
        raise SystemExit("reconstruction config root must be a mapping")
    geometry = payload.get("geometry")
    if not isinstance(geometry, dict):
        raise SystemExit("reconstruction config geometry must be a mapping")
    factor = geometry.get("initialization_subvoxel_factor", 1)
    if (
        not isinstance(factor, int)
        or isinstance(factor, bool)
        or factor not in {1, 4}
    ):
        raise SystemExit("geometry.initialization_subvoxel_factor must be 1 or 4")
    training = payload.get("training")
    if not isinstance(training, dict):
        raise SystemExit("reconstruction config training must be a mapping")
    iterations = training.get("iterations")
    if (
        not isinstance(iterations, list)
        or len(iterations) != 3
        or any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in iterations
        )
    ):
        raise SystemExit("training.iterations must contain three integers")

    def three_counts(value: object, name: str) -> tuple[int, int, int]:
        if isinstance(value, int) and not isinstance(value, bool):
            return (value, value, value)
        if (
            isinstance(value, list)
            and len(value) == 3
            and all(
                isinstance(item, int) and not isinstance(item, bool)
                for item in value
            )
        ):
            return (value[0], value[1], value[2])
        raise SystemExit(
            f"training.{name} must be one integer or three integers"
        )

    coarse_samples = three_counts(
        training.get("samples_uniform"),
        "samples_uniform",
    )
    importance_samples = three_counts(
        training.get("samples_importance"),
        "samples_importance",
    )
    sampling_policy_value = training.get(
        "sampling_policy",
        NATURAL_SAMPLING_POLICY,
    )
    if (
        not isinstance(sampling_policy_value, str)
        or sampling_policy_value not in SAMPLING_POLICIES
    ):
        raise SystemExit("training.sampling_policy is unsupported")
    sampling_policy = cast(SamplingPolicy, sampling_policy_value)
    loss = payload.get("loss")
    if not isinstance(loss, dict):
        raise SystemExit("reconstruction config loss must be a mapping")

    def loss_weight(name: str, default: float) -> float:
        value = loss.get(name, default)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or value < 0.0
        ):
            raise SystemExit(f"loss.{name} must be finite and non-negative")
        return float(value)

    loss_weights = LossWeights(
        silhouette_bce=loss_weight("silhouette_bce", 1.0),
        boundary_distance=loss_weight("boundary_distance", 0.2),
        surface_area=loss_weight("surface_area", 0.0005),
        drlse=loss_weight("drlse", 0.05),
        box_boundary=loss_weight("box_boundary", 10.0),
    )
    boundary_policy_value = loss.get(
        "boundary_policy",
        "legacy_distance_v1",
    )
    if (
        not isinstance(boundary_policy_value, str)
        or boundary_policy_value not in BOUNDARY_POLICIES
    ):
        raise SystemExit(
            "loss.boundary_policy must be legacy_distance_v1 or "
            "boundary_exponential_v2"
        )
    boundary_policy = cast(BoundaryPolicy, boundary_policy_value)
    try:
        schedule = schedule_with_iterations(
            (iterations[0], iterations[1], iterations[2]),
            coarse_samples=coarse_samples,
            importance_samples=importance_samples,
        )
    except ContractError as exc:
        raise SystemExit(str(exc)) from exc
    return factor, schedule, boundary_policy, loss_weights, sampling_policy


def _remaining_schedule_steps(
    trainer: SingleScaleTrainer,
    schedule: ScaleSchedule,
) -> int:
    resolution = int(trainer.phi.shape[2])
    remaining = 0
    current_found = False
    for spec in schedule:
        if spec.resolution == resolution:
            current_found = True
            remaining += spec.iterations - trainer.iteration
        elif current_found:
            remaining += spec.iterations
    if not current_found:
        raise SystemExit(f"unsupported trainer resolution: {resolution}")
    return remaining


def _archive_completed_scale(
    loaded: LoadedCheckpoint,
    output_dir: Path,
    *,
    config_sha256: str,
    dataset_manifest_sha256: str,
    schedule: ScaleSchedule,
) -> Path | None:
    metadata = loaded.metadata
    if metadata.stage_iteration != scale_spec(
        metadata.grid_resolution,
        schedule=schedule,
    ).iterations:
        return None
    path = output_dir / (
        f"scale_{metadata.grid_resolution}_final.safetensors"
    )
    metadata_path = path.with_suffix(".json")
    if path.is_file() != metadata_path.is_file():
        raise SystemExit(f"incomplete scale archive pair: {path}")
    store = CheckpointStore()
    if path.is_file():
        archived = store.load(
            path,
            device="cpu",
            expected_config_sha256=config_sha256,
            expected_dataset_manifest_sha256=dataset_manifest_sha256,
        )
        if (
            archived.metadata.tensor_sha256 != metadata.tensor_sha256
            or archived.metadata.global_iteration
            != metadata.global_iteration
        ):
            raise SystemExit("existing scale archive does not match resume checkpoint")
    else:
        archived_metadata = store.save(
            path,
            loaded.payload,
            CheckpointRecord(
                grid_resolution=metadata.grid_resolution,
                stage_iteration=metadata.stage_iteration,
                global_iteration=metadata.global_iteration,
                validation_iou=metadata.validation_iou,
                seed=metadata.seed,
                config_sha256=config_sha256,
                dataset_manifest_sha256=dataset_manifest_sha256,
            ),
        )
        if archived_metadata.tensor_sha256 != metadata.tensor_sha256:
            raise SystemExit("scale archive tensor hash changed during serialization")
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=EXPECTED_SCENES, default="lego")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "training",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "base.yaml",
    )
    parser.add_argument(
        "--source-config",
        type=Path,
        help="config that owns --resume during an intentional state transfer",
    )
    args = parser.parse_args()
    if torch.__version__.split("+", maxsplit=1)[0] != "2.5.1":
        raise SystemExit(f"expected torch 2.5.1, got {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device("cuda:0")
    config_path = args.config.resolve(strict=True)
    config_hash = sha256_file(config_path)
    (
        initialization_subvoxel_factor,
        scale_schedule,
        boundary_policy,
        loss_weights,
        sampling_policy,
    ) = _training_configuration(config_path)
    source_config_path = (
        args.source_config.resolve(strict=True)
        if args.source_config is not None
        else config_path
    )
    source_config_hash = sha256_file(source_config_path)
    if args.resume is None and args.source_config is not None:
        parser.error("--source-config requires --resume")
    configuration_transfer = source_config_hash != config_hash
    manifest_path = (
        PROJECT_ROOT / "data" / "manifests" / "nerf_synthetic.sha256.json"
    )
    if not manifest_path.is_file():
        raise SystemExit("dataset manifest is missing; run scripts/build_manifest.py")
    manifest_hash = sha256_file(manifest_path)
    train_scene = load_scene_split(args.dataset_root / args.scene, "train")
    validation_scene = load_scene_split(args.dataset_root / args.scene, "val")
    validation_batch = build_fixed_validation_batch(validation_scene)
    output_dir = args.output_dir / args.scene
    scale_archive_path: Path | None = None
    resume_boundary_projection: dict[str, float | int] | None = None
    selection_reset_for_implementation = False
    selection_reset_for_configuration = False
    source_implementation_version: str | None = None
    configuration_transfer_path: Path | None = None

    if args.resume is None:
        trainer = _new_trainer(
            args.scene,
            train_scene,
            device,
            initialization_subvoxel_factor=initialization_subvoxel_factor,
            scale_schedule=scale_schedule,
            boundary_policy=boundary_policy,
            loss_weights=loss_weights,
        )
        global_iteration = 0
        initial_best_iou = -1.0
        initial_latest_iou = -1.0
    else:
        loaded = CheckpointStore().load(
            args.resume,
            device=device,
            expected_config_sha256=source_config_hash,
            expected_dataset_manifest_sha256=manifest_hash,
        )
        bounds = torch.tensor(
            [[-1.2, -1.2, -1.2], [1.2, 1.2, 1.2]],
            dtype=torch.float32,
            device=device,
        )
        trainer = restore_single_scale_trainer(
            loaded,
            bounds,
            schedule=scale_schedule,
            boundary_policy=boundary_policy,
            loss_weights=loss_weights,
        )
        trainer.renderer.train()
        resume_boundary_projection = asdict(
            trainer.initial_boundary_projection
        )
        source_implementation_version = (
            loaded.metadata.implementation_version
        )
        if not configuration_transfer:
            scale_archive_path = _archive_completed_scale(
                loaded,
                output_dir,
                config_sha256=config_hash,
                dataset_manifest_sha256=manifest_hash,
                schedule=scale_schedule,
            )
        global_iteration = loaded.metadata.global_iteration
        selection_reset_for_implementation = (
            loaded.metadata.implementation_version
            != IMPLEMENTATION_VERSION
        )
        selection_reset_for_configuration = configuration_transfer
        initial_best_iou = (
            -1.0
            if selection_reset_for_implementation
            or selection_reset_for_configuration
            else loaded.metadata.validation_iou
        )
        initial_latest_iou = initial_best_iou
        existing_best_path = output_dir / "best.safetensors"
        if existing_best_path.is_file() and not (
            selection_reset_for_implementation
            or selection_reset_for_configuration
        ):
            existing_best = CheckpointStore().load(
                existing_best_path,
                device="cpu",
                expected_config_sha256=config_hash,
                expected_dataset_manifest_sha256=manifest_hash,
            )
            if (
                existing_best.metadata.grid_resolution
                == loaded.metadata.grid_resolution
                and existing_best.metadata.implementation_version
                == IMPLEMENTATION_VERSION
            ):
                initial_best_iou = max(
                    initial_best_iou,
                    existing_best.metadata.validation_iou,
                )

        if configuration_transfer:
            configuration_transfer_path = write_configuration_transfer(
                output_dir / "configuration_transfer.json",
                scene=args.scene,
                source_checkpoint_path=args.resume.resolve(strict=True),
                source_checkpoint_metadata=loaded.metadata,
                source_config_path=source_config_path,
                target_config_path=config_path,
                dataset_manifest_path=manifest_path,
                target_schedule=scale_schedule,
                boundary_policy=boundary_policy,
                loss_weights=loss_weights,
                sampling_policy=sampling_policy,
            )

    loop = ReconstructionLoop(
        trainer,
        train_scene,
        validation_batch,
        output_dir,
        config_sha256=config_hash,
        dataset_manifest_sha256=manifest_hash,
        global_iteration=global_iteration,
        initial_best_iou=initial_best_iou,
        initial_latest_iou=initial_latest_iou,
        scale_schedule=scale_schedule,
        sampling_policy=sampling_policy,
    )
    requested_steps = (
        args.max_steps
        if args.max_steps is not None
        else _remaining_schedule_steps(trainer, scale_schedule)
    )
    progress = tqdm(
        total=requested_steps,
        desc="GVLS reconstruction",
        unit="step",
        dynamic_ncols=True,
        file=sys.stderr,
    )

    def update_progress(
        metrics: StepMetrics,
        event: ValidationEvent | None,
        iteration: int,
        resolution: int,
    ) -> None:
        postfix: dict[str, str | int] = {
            "res": f"{resolution}^3",
            "global": iteration,
            "loss": f"{metrics.total:.5f}",
            "bce": f"{metrics.silhouette_bce:.5f}",
            "eik": f"{metrics.eikonal:.5f}",
            "fg": f"{loop.sampler.foreground_fraction:.3f}",
        }
        if event is not None:
            postfix["val_iou"] = f"{event.metrics.silhouette_iou:.5f}"
            postfix["best"] = int(event.is_best)
        if metrics.boundary_projected_voxels:
            postfix["projected"] = metrics.boundary_projected_voxels
        progress.set_postfix(postfix, refresh=event is not None)
        progress.update(1)

    try:
        summary = loop.run(
            max_steps=args.max_steps,
            progress_callback=update_progress,
        )
    finally:
        progress.close()
    payload = {
        "best_validation_iou": summary.best_validation_iou,
        "completed": summary.completed,
        "executed_steps": summary.executed_steps,
        "global_iteration": summary.global_iteration,
        "config_path": str(config_path),
        "config_sha256": config_hash,
        "configuration_transfer": configuration_transfer,
        "configuration_transfer_path": (
            str(configuration_transfer_path)
            if configuration_transfer_path is not None
            else None
        ),
        "initialization_subvoxel_factor": initialization_subvoxel_factor,
        "training_iterations": [
            spec.iterations for spec in scale_schedule
        ],
        "training_boundary_policy": boundary_policy,
        "training_loss_weights": asdict(loss_weights),
        "training_samples_importance": [
            spec.importance_samples for spec in scale_schedule
        ],
        "training_samples_uniform": [
            spec.coarse_samples for spec in scale_schedule
        ],
        "latest_validation_iou": summary.latest_validation_iou,
        "output_dir": str(output_dir.resolve()),
        "resolution": summary.resolution,
        "resume_boundary_projection": resume_boundary_projection,
        "scale_archive_path": (
            str(scale_archive_path.resolve())
            if scale_archive_path is not None
            else None
        ),
        "selection_reset_for_implementation": (
            selection_reset_for_implementation
        ),
        "selection_reset_for_configuration": (
            selection_reset_for_configuration
        ),
        "source_config_path": str(source_config_path),
        "source_config_sha256": source_config_hash,
        "source_implementation_version": source_implementation_version,
        "stage_iteration": summary.stage_iteration,
        "training_foreground_fraction": (
            summary.training_foreground_fraction
        ),
        "training_sampling_policy": loop.sampler.policy_name,
        "validation_events": summary.validation_events,
    }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
