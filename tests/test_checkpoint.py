from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from gvls.data.contracts import RayBundle
from gvls.data.validation import FixedValidationBatch
from gvls.engine.reconstruct import (
    BestCheckpointTracker,
    checkpoint_payload_from_trainer,
    restore_single_scale_trainer,
)
from gvls.engine.trainer import SingleScaleTrainer
from gvls.errors import CheckpointMismatchError, NumericalError
from gvls.io.checkpoint import (
    CheckpointPayload,
    CheckpointRecord,
    CheckpointStore,
)
from gvls.loss.variational import LossWeights, VariationalEnergy
from gvls.render.neus import NeuSSilhouetteRenderer


def _sphere(resolution: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    axis = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    phi = (torch.sqrt(x * x + y * y + z * z) - 0.6)[None, None]
    bounds = torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float32)
    return phi, bounds


def _payload(phi: torch.Tensor) -> CheckpointPayload:
    return CheckpointPayload(
        phi=phi,
        optimizer_exp_avg=torch.zeros_like(phi),
        optimizer_exp_avg_sq=torch.zeros_like(phi),
        optimizer_step=torch.tensor(1.0, dtype=torch.float32),
    )


def _record() -> CheckpointRecord:
    return CheckpointRecord(
        grid_resolution=64,
        stage_iteration=100,
        global_iteration=100,
        validation_iou=0.9,
        seed=3407,
        config_sha256="a" * 64,
        dataset_manifest_sha256="b" * 64,
    )


def _scene_boundary_mask(phi: torch.Tensor) -> torch.Tensor:
    boundary = torch.zeros_like(phi, dtype=torch.bool)
    boundary[:, :, [0, -1], :, :] = True
    boundary[:, :, :, [0, -1], :] = True
    boundary[:, :, :, :, [0, -1]] = True
    return boundary


def test_checkpoint_round_trip_and_hash_mismatch(tmp_path) -> None:
    phi, bounds = _sphere()
    path = tmp_path / "best.safetensors"
    store = CheckpointStore()
    metadata = store.save(path, _payload(phi), _record())
    assert path.is_file() and path.with_suffix(".json").is_file()
    loaded = store.load(
        path,
        device="cpu",
        expected_config_sha256="a" * 64,
        expected_dataset_manifest_sha256="b" * 64,
    )
    assert metadata.tensor_sha256 == loaded.metadata.tensor_sha256
    assert torch.equal(loaded.payload.phi, phi)
    restored = restore_single_scale_trainer(loaded, bounds)
    assert restored.iteration == 100
    assert torch.equal(restored.phi.detach(), phi)
    assert torch.equal(
        restored.optimizer.state[restored.phi]["exp_avg"],
        torch.zeros_like(phi),
    )
    restored_narrow = restore_single_scale_trainer(
        loaded,
        bounds,
        boundary_policy="boundary_exponential_v2",
        loss_weights=LossWeights(boundary_distance=0.02),
    )
    assert restored_narrow.energy.boundary_policy == "boundary_exponential_v2"
    assert restored_narrow.energy.weights.boundary_distance == pytest.approx(0.02)
    with pytest.raises(CheckpointMismatchError, match="config hash"):
        store.load(
            path,
            device="cpu",
            expected_config_sha256="c" * 64,
            expected_dataset_manifest_sha256="b" * 64,
        )


@pytest.mark.parametrize(
    "implementation_version",
    (
        "gvls-engine-v1",
        "gvls-engine-v3",
        "gvls-engine-v4",
        "gvls-engine-v5",
    ),
)
def test_checkpoint_reader_accepts_legacy_engine_metadata(
    tmp_path,
    implementation_version: str,
) -> None:
    phi, _ = _sphere()
    path = tmp_path / "legacy.safetensors"
    store = CheckpointStore()
    store.save(path, _payload(phi), _record())
    metadata_path = path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text("utf-8"))
    metadata["implementation_version"] = implementation_version
    metadata_path.write_text(
        json.dumps(metadata, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    loaded = store.load(
        path,
        device="cpu",
        expected_config_sha256="a" * 64,
        expected_dataset_manifest_sha256="b" * 64,
    )
    assert loaded.metadata.implementation_version == implementation_version
    assert torch.equal(loaded.payload.phi, phi)


def test_restore_projects_legacy_boundary_and_clears_moments(
    tmp_path,
) -> None:
    phi, bounds = _sphere()
    phi[:, :, :, -1, :] = -0.01
    payload = CheckpointPayload(
        phi=phi,
        optimizer_exp_avg=torch.ones_like(phi),
        optimizer_exp_avg_sq=torch.ones_like(phi),
        optimizer_step=torch.tensor(100.0, dtype=torch.float32),
    )
    path = tmp_path / "legacy_boundary.safetensors"
    store = CheckpointStore()
    store.save(path, payload, _record())
    metadata_path = path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text("utf-8"))
    metadata["implementation_version"] = "gvls-engine-v2"
    metadata_path.write_text(
        json.dumps(metadata, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    loaded = store.load(
        path,
        device="cpu",
        expected_config_sha256="a" * 64,
        expected_dataset_manifest_sha256="b" * 64,
    )
    restored = restore_single_scale_trainer(loaded, bounds)
    boundary = _scene_boundary_mask(restored.phi)
    constrained = boundary & (
        restored.phi <= restored.scene_boundary_margin
    )
    state = restored.optimizer.state[restored.phi]
    assert restored.initial_boundary_projection.projected_voxels > 0
    assert torch.min(restored.phi[boundary]).item() == pytest.approx(
        restored.scene_boundary_margin
    )
    assert torch.count_nonzero(state["exp_avg"][constrained]) == 0
    assert torch.count_nonzero(state["exp_avg_sq"][constrained]) == 0
    assert torch.count_nonzero(state["exp_avg"][~constrained]) > 0


def test_checkpoint_payload_rejects_a_broken_scene_boundary() -> None:
    phi_value, bounds = _sphere()
    phi = torch.nn.Parameter(phi_value)
    trainer = SingleScaleTrainer(
        phi,
        bounds,
        NeuSSilhouetteRenderer(inverse_scale=16.0).eval(),
        VariationalEnergy(),
        learning_rate=0.002,
    )
    trainer.optimizer.zero_grad(set_to_none=True)
    phi.sum().backward()
    trainer.optimizer.step()
    with torch.no_grad():
        phi[:, :, :, -1, :] = -0.01
    with pytest.raises(NumericalError, match="scene-boundary"):
        checkpoint_payload_from_trainer(trainer)


def test_best_tracker_saves_only_on_validation_cadence(tmp_path) -> None:
    phi_value, bounds = _sphere()
    phi = torch.nn.Parameter(phi_value)
    trainer = SingleScaleTrainer(
        phi,
        bounds,
        NeuSSilhouetteRenderer(inverse_scale=16.0).eval(),
        VariationalEnergy(),
        learning_rate=0.002,
    )
    trainer.optimizer.zero_grad(set_to_none=True)
    phi.sum().backward()
    trainer.optimizer.step()
    trainer.optimizer.zero_grad(set_to_none=True)
    rays = RayBundle(
        origin=torch.tensor([[0.0, 0.0, 2.0]]).numpy().astype("float32"),
        direction=torch.tensor([[0.0, 0.0, -1.0]]).numpy().astype("float32"),
        pixels=torch.zeros((1, 2), dtype=torch.int64).numpy(),
        view_id=torch.zeros(1, dtype=torch.int64).numpy(),
    )
    validation = FixedValidationBatch(
        rays=rays,
        target=torch.ones((1, 1), dtype=torch.float32).numpy(),
    )
    tracker = BestCheckpointTracker(
        validation,
        tmp_path / "best.safetensors",
        latest_tensor_path=tmp_path / "latest.safetensors",
        config_sha256="a" * 64,
        dataset_manifest_sha256="b" * 64,
    )
    trainer.iteration = 99
    assert tracker.maybe_validate(trainer, global_iteration=99) is None
    trainer.iteration = 100
    event = tracker.maybe_validate(trainer, global_iteration=100)
    assert event is not None and event.is_best
    assert event.checkpoint is not None
    assert event.latest_checkpoint is not None
    assert (tmp_path / "latest.safetensors").is_file()
    assert event.metrics.silhouette_iou == pytest.approx(1.0)
    repeated = tracker.maybe_validate(trainer, global_iteration=100)
    assert repeated is not None and not repeated.is_best
    assert repeated.checkpoint is None
    assert repeated.latest_checkpoint is not None
    assert tracker.latest_iou == pytest.approx(1.0)
    tracker.reset_for_new_scale()
    assert tracker.best_iou == -1.0
    assert tracker.latest_iou == -1.0
    new_scale_first = tracker.maybe_validate(trainer, global_iteration=100)
    assert new_scale_first is not None and new_scale_first.is_best
