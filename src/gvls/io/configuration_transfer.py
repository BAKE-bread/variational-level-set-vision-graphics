"""Immutable provenance for an intentional reconstruction configuration transfer."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gvls.data.training import (
    NATURAL_SAMPLING_POLICY,
    SAMPLING_POLICIES,
    SamplingPolicy,
)
from gvls.engine.schedule import ScaleSchedule
from gvls.errors import ContractError
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync
from gvls.io.checkpoint import CheckpointMetadata, CheckpointStore
from gvls.loss.variational import BOUNDARY_POLICIES, BoundaryPolicy, LossWeights

SCHEMA_VERSION = 2
ROOT_KEYS = frozenset(
    {
        "dataset_manifest_path",
        "dataset_manifest_sha256",
        "scene",
        "schema_version",
        "source",
        "target",
    }
)
SOURCE_KEYS = frozenset(
    {
        "checkpoint_metadata",
        "checkpoint_path",
        "checkpoint_sha256",
        "config_path",
        "config_sha256",
    }
)
TARGET_KEYS_V1 = frozenset(
    {
        "boundary_policy",
        "config_path",
        "config_sha256",
        "loss_weights",
        "scale_schedule",
    }
)
TARGET_KEYS_V2 = TARGET_KEYS_V1 | {"sampling_policy"}


def _object(value: object, name: str, keys: frozenset[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or frozenset(value) != keys:
        raise ContractError(f"{name} fields do not match schema")
    return value


def write_configuration_transfer(
    path: Path | str,
    *,
    scene: str,
    source_checkpoint_path: Path,
    source_checkpoint_metadata: CheckpointMetadata,
    source_config_path: Path,
    target_config_path: Path,
    dataset_manifest_path: Path,
    target_schedule: ScaleSchedule,
    boundary_policy: BoundaryPolicy,
    loss_weights: LossWeights,
    sampling_policy: SamplingPolicy = NATURAL_SAMPLING_POLICY,
) -> Path:
    """Write one canonical transfer record and refuse any overwrite."""

    output = Path(path).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    source_checkpoint = source_checkpoint_path.resolve(strict=True)
    source_config = source_config_path.resolve(strict=True)
    target_config = target_config_path.resolve(strict=True)
    manifest = dataset_manifest_path.resolve(strict=True)
    if (
        not scene
        or boundary_policy not in BOUNDARY_POLICIES
        or sampling_policy not in SAMPLING_POLICIES
    ):
        raise ContractError("configuration transfer scene or boundary policy is invalid")
    payload = {
        "dataset_manifest_path": str(manifest),
        "dataset_manifest_sha256": sha256_file(manifest),
        "scene": scene,
        "schema_version": SCHEMA_VERSION,
        "source": {
            "checkpoint_metadata": asdict(source_checkpoint_metadata),
            "checkpoint_path": str(source_checkpoint),
            "checkpoint_sha256": sha256_file(source_checkpoint),
            "config_path": str(source_config),
            "config_sha256": sha256_file(source_config),
        },
        "target": {
            "boundary_policy": boundary_policy,
            "config_path": str(target_config),
            "config_sha256": sha256_file(target_config),
            "loss_weights": asdict(loss_weights),
            "sampling_policy": sampling_policy,
            "scale_schedule": [asdict(spec) for spec in target_schedule],
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_fsync(output, canonical_json_bytes(payload))
    return output


def audit_configuration_transfer(path: Path | str) -> dict[str, Any]:
    """Rehash every referenced input and reproduce the source checkpoint metadata."""

    try:
        resolved = Path(path).resolve(strict=True)
        raw = resolved.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("cannot read configuration transfer record") from exc
    record = _object(value, "configuration transfer", ROOT_KEYS)
    schema_version = record.get("schema_version")
    if (
        raw != canonical_json_bytes(record)
        or schema_version not in {1, SCHEMA_VERSION}
    ):
        raise ContractError("configuration transfer schema is unsupported")
    scene = record.get("scene")
    if not isinstance(scene, str) or not scene:
        raise ContractError("configuration transfer scene is invalid")
    source = _object(record.get("source"), "transfer source", SOURCE_KEYS)
    target = _object(
        record.get("target"),
        "transfer target",
        TARGET_KEYS_V1 if schema_version == 1 else TARGET_KEYS_V2,
    )
    manifest = Path(str(record.get("dataset_manifest_path"))).resolve(strict=True)
    source_checkpoint = Path(str(source.get("checkpoint_path"))).resolve(strict=True)
    source_config = Path(str(source.get("config_path"))).resolve(strict=True)
    target_config = Path(str(target.get("config_path"))).resolve(strict=True)
    if (
        sha256_file(manifest) != record.get("dataset_manifest_sha256")
        or sha256_file(source_checkpoint) != source.get("checkpoint_sha256")
        or sha256_file(source_config) != source.get("config_sha256")
        or sha256_file(target_config) != target.get("config_sha256")
    ):
        raise ContractError("configuration transfer input hash changed")
    metadata_value = source.get("checkpoint_metadata")
    if not isinstance(metadata_value, dict):
        raise ContractError("configuration transfer checkpoint metadata is invalid")
    try:
        expected_metadata = CheckpointMetadata(**metadata_value)
    except TypeError as exc:
        raise ContractError("configuration transfer checkpoint metadata changed") from exc
    loaded = CheckpointStore().load(
        source_checkpoint,
        device="cpu",
        expected_config_sha256=str(source["config_sha256"]),
        expected_dataset_manifest_sha256=str(record["dataset_manifest_sha256"]),
    )
    if loaded.metadata != expected_metadata:
        raise ContractError("configuration transfer source checkpoint changed")
    policy = target.get("boundary_policy")
    if not isinstance(policy, str) or policy not in BOUNDARY_POLICIES:
        raise ContractError("configuration transfer boundary policy is invalid")
    weights = target.get("loss_weights")
    if not isinstance(weights, dict):
        raise ContractError("configuration transfer loss weights are invalid")
    try:
        normalized_weights = asdict(LossWeights(**weights))
    except (TypeError, ContractError) as exc:
        raise ContractError("configuration transfer loss weights changed") from exc
    if weights != normalized_weights:
        raise ContractError("configuration transfer loss weights are not normalized")
    sampling_policy = target.get(
        "sampling_policy",
        NATURAL_SAMPLING_POLICY,
    )
    if sampling_policy not in SAMPLING_POLICIES:
        raise ContractError("configuration transfer sampling policy is invalid")
    schedule = target.get("scale_schedule")
    if not isinstance(schedule, list) or len(schedule) != 3:
        raise ContractError("configuration transfer scale schedule is invalid")
    return record
