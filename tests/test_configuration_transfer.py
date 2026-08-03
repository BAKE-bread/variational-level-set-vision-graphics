from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from gvls.engine.schedule import SCALE_SCHEDULE
from gvls.errors import ContractError
from gvls.io.atomic import sha256_file
from gvls.io.checkpoint import CheckpointPayload, CheckpointRecord, CheckpointStore
from gvls.io.configuration_transfer import (
    audit_configuration_transfer,
    write_configuration_transfer,
)
from gvls.loss.variational import LossWeights


def test_configuration_transfer_is_canonical_hash_linked_and_immutable(
    tmp_path,
) -> None:
    source_config = tmp_path / "source.yaml"
    target_config = tmp_path / "target.yaml"
    manifest = tmp_path / "dataset.json"
    source_config.write_text("source: true\n", encoding="utf-8")
    target_config.write_text("target: true\n", encoding="utf-8")
    manifest.write_text("{}\n", encoding="utf-8")
    phi = torch.zeros((1, 1, 64, 64, 64), dtype=torch.float32)
    phi[0, 0, 0, 0, 0] = -1.0
    phi[0, 0, -1, -1, -1] = 1.0
    checkpoint = tmp_path / "latest.safetensors"
    metadata = CheckpointStore().save(
        checkpoint,
        CheckpointPayload(
            phi=phi,
            optimizer_exp_avg=torch.zeros_like(phi),
            optimizer_exp_avg_sq=torch.zeros_like(phi),
            optimizer_step=torch.tensor(1.0, dtype=torch.float32),
        ),
        CheckpointRecord(
            grid_resolution=64,
            stage_iteration=100,
            global_iteration=100,
            validation_iou=0.5,
            seed=3407,
            config_sha256=sha256_file(source_config),
            dataset_manifest_sha256=sha256_file(manifest),
        ),
    )
    record_path = tmp_path / "configuration_transfer.json"
    written = write_configuration_transfer(
        record_path,
        scene="materials",
        source_checkpoint_path=checkpoint,
        source_checkpoint_metadata=metadata,
        source_config_path=source_config,
        target_config_path=target_config,
        dataset_manifest_path=manifest,
        target_schedule=SCALE_SCHEDULE,
        boundary_policy="legacy_distance_v1",
        loss_weights=LossWeights(drlse=0.1),
    )
    audited = audit_configuration_transfer(written)
    assert audited["scene"] == "materials"
    assert audited["source"]["checkpoint_sha256"] == metadata.tensor_sha256
    assert audited["target"]["loss_weights"]["drlse"] == pytest.approx(0.1)
    assert audited["target"]["sampling_policy"] == "view_natural_stratified_v2"
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_configuration_transfer(
            record_path,
            scene="materials",
            source_checkpoint_path=checkpoint,
            source_checkpoint_metadata=metadata,
            source_config_path=source_config,
            target_config_path=target_config,
            dataset_manifest_path=manifest,
            target_schedule=SCALE_SCHEDULE,
            boundary_policy="legacy_distance_v1",
            loss_weights=LossWeights(drlse=0.1),
        )
    target_config.write_text("target: changed\n", encoding="utf-8")
    with pytest.raises(ContractError, match="input hash changed"):
        audit_configuration_transfer(record_path)
