"""Strict, non-pickle NPZ persistence for immutable dense SDF volumes."""

from __future__ import annotations

import io
import os
import uuid
from pathlib import Path

import numpy as np

from gvls.errors import ContractError
from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.io.atomic import write_bytes_fsync

_SDF_FIELDS = frozenset({"phi", "bounds", "sign_convention", "schema_version"})


def load_dense_sdf(path: Path | str) -> DenseSDF:
    """Load the sole versioned dense-SDF archive schema without Pickle."""

    source = Path(path)
    try:
        with np.load(source, allow_pickle=False) as archive:
            if frozenset(archive.files) != _SDF_FIELDS:
                raise ContractError("dense SDF fields do not match the fixed schema")
            schema_version = archive["schema_version"]
            sign_convention = archive["sign_convention"]
            if (
                schema_version.shape != ()
                or schema_version.dtype != np.int64
                or int(schema_version) != 1
                or sign_convention.shape != ()
                or str(sign_convention) != "negative_inside"
            ):
                raise ContractError(
                    "dense SDF schema or sign convention is incompatible"
                )
            phi = np.ascontiguousarray(archive["phi"], dtype=np.float32)
            bounds = np.ascontiguousarray(archive["bounds"], dtype=np.float32)
    except ContractError:
        raise
    except (OSError, ValueError) as exc:
        raise ContractError("cannot decode dense SDF NPZ") from exc
    if phi.ndim != 5 or phi.shape[:2] != (1, 1) or len(set(phi.shape[2:])) != 1:
        raise ContractError("dense phi must be cubic float32[1,1,D,H,W]")
    resolution = int(phi.shape[2])
    return DenseSDF(
        phi=phi,
        spec=GridSpec(resolution=resolution, bounds=bounds),
    )


def save_dense_sdf(path: Path | str, sdf: DenseSDF) -> None:
    """Atomically save one immutable dense SDF in the fixed NPZ schema."""

    destination = Path(path)
    if destination.suffix.lower() != ".npz":
        raise ContractError("dense SDF path must end with .npz")
    if not isinstance(sdf, DenseSDF):
        raise ContractError("sdf must be DenseSDF")
    destination.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}.{uuid.uuid4().hex}"
    temporary = destination.with_name(f".{destination.name}.{token}.tmp")
    try:
        stream = io.BytesIO()
        np.savez_compressed(
            stream,
            phi=sdf.phi,
            bounds=sdf.spec.bounds,
            sign_convention=np.array("negative_inside"),
            schema_version=np.array(1, dtype=np.int64),
        )
        write_bytes_fsync(temporary, stream.getvalue())
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
