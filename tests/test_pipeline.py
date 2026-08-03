from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from gvls.engine.evaluate import ValidationMetrics
from gvls.engine.pipeline import ReconstructionLoop, _expected_global_iteration
from gvls.engine.reconstruct import ValidationEvent
from gvls.engine.schedule import schedule_with_iterations
from gvls.errors import ContractError
from gvls.io.checkpoint import CheckpointMetadata


def test_global_iteration_offsets_are_fixed_by_scale() -> None:
    assert _expected_global_iteration(64, 123) == 123
    assert _expected_global_iteration(128, 123) == 2_123
    assert _expected_global_iteration(192, 123) == 6_123
    with pytest.raises(ContractError, match="outside"):
        _expected_global_iteration(96, 0)

    shortened = schedule_with_iterations((100, 4_000, 8_000))
    assert _expected_global_iteration(128, 123, schedule=shortened) == 223
    assert _expected_global_iteration(192, 123, schedule=shortened) == 4_223


def test_schedule_iteration_override_is_strict() -> None:
    shortened = schedule_with_iterations(
        (100, 4_000, 8_000),
        coarse_samples=(96, 192, 384),
        importance_samples=(32, 48, 64),
    )
    assert [spec.iterations for spec in shortened] == [100, 4_000, 8_000]
    assert [spec.coarse_samples for spec in shortened] == [96, 192, 384]
    assert [spec.importance_samples for spec in shortened] == [32, 48, 64]
    with pytest.raises(ContractError, match="multiples of 100"):
        schedule_with_iterations((99, 4_000, 8_000))
    with pytest.raises(ContractError, match="coarse sample"):
        schedule_with_iterations(
            (100, 4_000, 8_000),
            coarse_samples=(96, 192, 7),
        )


def test_validation_history_contains_selection_provenance(tmp_path) -> None:
    loop = object.__new__(ReconstructionLoop)
    loop.output_dir = tmp_path
    loop.validation_metrics_path = tmp_path / "validation_metrics.jsonl"
    loop.global_iteration = 200
    loop.trainer = type(
        "TrainerStub",
        (),
        {
            "phi": torch.zeros((1, 1, 64, 64, 64), dtype=torch.float32),
            "iteration": 200,
        },
    )()
    loop.sampler = type(
        "SamplerStub",
        (),
        {
            "foreground_fraction": 0.303664875,
            "policy_name": "view_natural_stratified_v2",
        },
    )()
    metadata = CheckpointMetadata(
        schema_version=1,
        implementation_version="gvls-engine-v6",
        sign_convention="negative_inside",
        grid_resolution=64,
        stage_iteration=200,
        global_iteration=200,
        validation_iou=0.9,
        seed=3407,
        config_sha256="a" * 64,
        dataset_manifest_sha256="b" * 64,
        tensor_file="latest.safetensors",
        tensor_sha256="c" * 64,
    )
    event = ValidationEvent(
        metrics=ValidationMetrics(
            silhouette_iou=0.9,
            silhouette_bce=0.1,
            valid_fraction=0.95,
            foreground_fraction=0.3,
            ray_count=8192,
        ),
        is_best=False,
        checkpoint=None,
        latest_checkpoint=metadata,
    )
    loop._append_validation(event)
    record = json.loads(loop.validation_metrics_path.read_text("utf-8"))
    assert record["global_iteration"] == 200
    assert record["stage_iteration"] == 200
    assert record["resolution"] == 64
    assert record["implementation_version"] == "gvls-engine-v6"
    assert record["is_best"] is False
    assert record["latest_tensor_sha256"] == "c" * 64
    assert record["best_tensor_sha256"] is None
    assert record["silhouette_iou"] == pytest.approx(0.9)


def test_progress_callback_must_be_callable() -> None:
    loop = object.__new__(ReconstructionLoop)
    with pytest.raises(ContractError, match="progress_callback"):
        loop.run(max_steps=1, progress_callback=object())  # type: ignore[arg-type]
