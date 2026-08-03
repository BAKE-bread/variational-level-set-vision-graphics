"""Safetensors plus canonical JSON checkpoints with strict hash validation."""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from gvls.errors import CheckpointMismatchError, ContractError, NumericalError
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync

SCHEMA_VERSION = 1
IMPLEMENTATION_VERSION = "gvls-engine-v6"
COMPATIBLE_IMPLEMENTATION_VERSIONS = frozenset(
    {
        "gvls-engine-v1",
        "gvls-engine-v2",
        "gvls-engine-v3",
        "gvls-engine-v4",
        "gvls-engine-v5",
        IMPLEMENTATION_VERSION,
    }
)
TENSOR_KEYS = frozenset(
    {
        "phi",
        "optimizer.exp_avg",
        "optimizer.exp_avg_sq",
        "optimizer.step",
    }
)
METADATA_KEYS = frozenset(
    {
        "schema_version",
        "implementation_version",
        "sign_convention",
        "grid_resolution",
        "stage_iteration",
        "global_iteration",
        "validation_iou",
        "seed",
        "config_sha256",
        "dataset_manifest_sha256",
        "tensor_file",
        "tensor_sha256",
    }
)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class CheckpointPayload:
    phi: Tensor
    optimizer_exp_avg: Tensor
    optimizer_exp_avg_sq: Tensor
    optimizer_step: Tensor


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    grid_resolution: int
    stage_iteration: int
    global_iteration: int
    validation_iou: float
    seed: int
    config_sha256: str
    dataset_manifest_sha256: str


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    schema_version: int
    implementation_version: str
    sign_convention: str
    grid_resolution: int
    stage_iteration: int
    global_iteration: int
    validation_iou: float
    seed: int
    config_sha256: str
    dataset_manifest_sha256: str
    tensor_file: str
    tensor_sha256: str


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    payload: CheckpointPayload
    metadata: CheckpointMetadata


def _validate_sha256(value: str, name: str) -> None:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ContractError(f"{name} must be a lowercase SHA-256 hex digest")


def _validate_record(record: CheckpointRecord) -> None:
    if (
        not isinstance(record.grid_resolution, int)
        or isinstance(record.grid_resolution, bool)
        or record.grid_resolution not in {64, 128, 192}
    ):
        raise ContractError("checkpoint grid_resolution is unsupported")
    if (
        not isinstance(record.stage_iteration, int)
        or isinstance(record.stage_iteration, bool)
        or record.stage_iteration < 0
    ):
        raise ContractError("stage_iteration must be a non-negative integer")
    if (
        not isinstance(record.global_iteration, int)
        or isinstance(record.global_iteration, bool)
        or record.global_iteration < record.stage_iteration
    ):
        raise ContractError("global_iteration must be >= stage_iteration")
    if (
        not isinstance(record.validation_iou, (int, float))
        or isinstance(record.validation_iou, bool)
        or not math.isfinite(float(record.validation_iou))
        or not 0.0 <= float(record.validation_iou) <= 1.0
    ):
        raise ContractError("validation_iou must lie in [0,1]")
    if not isinstance(record.seed, int) or isinstance(record.seed, bool) or record.seed < 0:
        raise ContractError("seed must be a non-negative integer")
    _validate_sha256(record.config_sha256, "config_sha256")
    _validate_sha256(record.dataset_manifest_sha256, "dataset_manifest_sha256")


def _normalized_tensors(
    payload: CheckpointPayload,
    resolution: int,
) -> dict[str, Tensor]:
    expected_shape = (1, 1, resolution, resolution, resolution)
    values = {
        "phi": payload.phi,
        "optimizer.exp_avg": payload.optimizer_exp_avg,
        "optimizer.exp_avg_sq": payload.optimizer_exp_avg_sq,
        "optimizer.step": payload.optimizer_step,
    }
    if any(not isinstance(value, Tensor) for value in values.values()):
        raise ContractError("all checkpoint payload values must be torch.Tensor")
    if values["phi"].shape != expected_shape:
        raise CheckpointMismatchError("phi shape does not match grid_resolution")
    if values["optimizer.exp_avg"].shape != expected_shape or values[
        "optimizer.exp_avg_sq"
    ].shape != expected_shape:
        raise CheckpointMismatchError("AdamW moment shape does not match phi")
    if values["optimizer.step"].ndim != 0:
        raise CheckpointMismatchError("optimizer.step must be a scalar tensor")
    if any(value.dtype != torch.float32 for value in values.values()):
        raise CheckpointMismatchError("checkpoint tensors must all be float32")
    if any(not bool(torch.isfinite(value).all()) for value in values.values()):
        raise NumericalError("checkpoint tensor contains NaN or Inf")
    if not bool(torch.any(values["phi"] < 0.0)) or not bool(
        torch.any(values["phi"] > 0.0)
    ):
        raise CheckpointMismatchError("checkpoint phi must contain both signs")
    if bool(values["optimizer.step"] < 0.0):
        raise CheckpointMismatchError("optimizer.step must be non-negative")
    return {
        key: value.detach().contiguous().cpu()
        for key, value in values.items()
    }


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointMismatchError(f"duplicate checkpoint metadata key: {key}")
        result[key] = value
    return result


def _metadata_from_dict(value: dict[str, Any]) -> CheckpointMetadata:
    if frozenset(value) != METADATA_KEYS:
        raise CheckpointMismatchError("checkpoint metadata fields do not match schema")
    try:
        metadata = CheckpointMetadata(**value)
    except TypeError as exc:
        raise CheckpointMismatchError("checkpoint metadata types are invalid") from exc
    record = CheckpointRecord(
        grid_resolution=metadata.grid_resolution,
        stage_iteration=metadata.stage_iteration,
        global_iteration=metadata.global_iteration,
        validation_iou=metadata.validation_iou,
        seed=metadata.seed,
        config_sha256=metadata.config_sha256,
        dataset_manifest_sha256=metadata.dataset_manifest_sha256,
    )
    try:
        _validate_record(record)
        _validate_sha256(metadata.tensor_sha256, "tensor_sha256")
    except ContractError as exc:
        raise CheckpointMismatchError(str(exc)) from exc
    if metadata.schema_version != SCHEMA_VERSION:
        raise CheckpointMismatchError("checkpoint schema_version is incompatible")
    if metadata.implementation_version not in COMPATIBLE_IMPLEMENTATION_VERSIONS:
        raise CheckpointMismatchError("checkpoint implementation_version is incompatible")
    if metadata.sign_convention != "negative_inside":
        raise CheckpointMismatchError("checkpoint SDF sign convention is incompatible")
    if (
        not isinstance(metadata.tensor_file, str)
        or Path(metadata.tensor_file).name != metadata.tensor_file
        or not metadata.tensor_file.endswith(".safetensors")
    ):
        raise CheckpointMismatchError("checkpoint tensor_file is unsafe")
    return metadata


class CheckpointStore:
    """Write and read one hash-linked Safetensors/JSON file pair."""

    def save(
        self,
        tensor_path: Path | str,
        payload: CheckpointPayload,
        record: CheckpointRecord,
    ) -> CheckpointMetadata:
        path = Path(tensor_path)
        if path.suffix != ".safetensors":
            raise ContractError("checkpoint tensor path must end with .safetensors")
        _validate_record(record)
        tensors = _normalized_tensors(payload, record.grid_resolution)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path = path.with_suffix(".json")
        token = f"{os.getpid()}.{uuid.uuid4().hex}"
        temporary_tensor = path.with_name(f".{path.name}.{token}.tmp")
        temporary_metadata = metadata_path.with_name(
            f".{metadata_path.name}.{token}.tmp"
        )
        try:
            save_file(tensors, str(temporary_tensor))
            tensor_hash = sha256_file(temporary_tensor)
            metadata = CheckpointMetadata(
                schema_version=SCHEMA_VERSION,
                implementation_version=IMPLEMENTATION_VERSION,
                sign_convention="negative_inside",
                grid_resolution=record.grid_resolution,
                stage_iteration=record.stage_iteration,
                global_iteration=record.global_iteration,
                validation_iou=float(record.validation_iou),
                seed=record.seed,
                config_sha256=record.config_sha256,
                dataset_manifest_sha256=record.dataset_manifest_sha256,
                tensor_file=path.name,
                tensor_sha256=tensor_hash,
            )
            write_bytes_fsync(
                temporary_metadata,
                canonical_json_bytes(asdict(metadata)),
            )
            os.replace(temporary_tensor, path)
            os.replace(temporary_metadata, metadata_path)
        except Exception:
            temporary_tensor.unlink(missing_ok=True)
            temporary_metadata.unlink(missing_ok=True)
            raise
        return metadata

    def load(
        self,
        tensor_path: Path | str,
        *,
        device: torch.device | str,
        expected_config_sha256: str,
        expected_dataset_manifest_sha256: str,
    ) -> LoadedCheckpoint:
        path = Path(tensor_path)
        metadata_path = path.with_suffix(".json")
        _validate_sha256(expected_config_sha256, "expected_config_sha256")
        _validate_sha256(
            expected_dataset_manifest_sha256,
            "expected_dataset_manifest_sha256",
        )
        try:
            if metadata_path.stat().st_size > 65_536:
                raise CheckpointMismatchError("checkpoint metadata exceeds 64 KiB")
            raw = metadata_path.read_text(encoding="utf-8")
            value = json.loads(raw, object_pairs_hook=_reject_duplicate_pairs)
        except CheckpointMismatchError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise CheckpointMismatchError("cannot read checkpoint metadata") from exc
        if not isinstance(value, dict):
            raise CheckpointMismatchError("checkpoint metadata root must be an object")
        metadata = _metadata_from_dict(value)
        if metadata.tensor_file != path.name:
            raise CheckpointMismatchError("metadata points to a different tensor file")
        if metadata.config_sha256 != expected_config_sha256:
            raise CheckpointMismatchError("checkpoint config hash does not match")
        if metadata.dataset_manifest_sha256 != expected_dataset_manifest_sha256:
            raise CheckpointMismatchError("checkpoint dataset hash does not match")
        try:
            actual_hash = sha256_file(path)
        except OSError as exc:
            raise CheckpointMismatchError("cannot read checkpoint tensor file") from exc
        if actual_hash != metadata.tensor_sha256:
            raise CheckpointMismatchError("checkpoint tensor hash does not match")
        try:
            tensors = load_file(str(path), device=str(device))
        except Exception as exc:
            raise CheckpointMismatchError("cannot decode Safetensors checkpoint") from exc
        if frozenset(tensors) != TENSOR_KEYS:
            raise CheckpointMismatchError("checkpoint tensor keys do not match schema")
        payload = CheckpointPayload(
            phi=tensors["phi"],
            optimizer_exp_avg=tensors["optimizer.exp_avg"],
            optimizer_exp_avg_sq=tensors["optimizer.exp_avg_sq"],
            optimizer_step=tensors["optimizer.step"],
        )
        _normalized_tensors(payload, metadata.grid_resolution)
        return LoadedCheckpoint(payload=payload, metadata=metadata)
