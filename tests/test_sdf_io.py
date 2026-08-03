from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gvls.errors import ContractError
from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.io.sdf import load_dense_sdf, save_dense_sdf


def _sphere() -> DenseSDF:
    resolution = 16
    bounds = np.array([[-1.0] * 3, [1.0] * 3], dtype=np.float32)
    axis = np.linspace(-1.0, 1.0, resolution, dtype=np.float32)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    phi = (np.sqrt(x * x + y * y + z * z) - 0.5).astype(np.float32)[None, None]
    return DenseSDF(
        phi=np.ascontiguousarray(phi),
        spec=GridSpec(resolution=resolution, bounds=bounds),
    )


def test_dense_sdf_npz_round_trip_is_exact_and_immutable(tmp_path: Path) -> None:
    source = _sphere()
    path = tmp_path / "sphere.npz"
    save_dense_sdf(path, source)
    restored = load_dense_sdf(path)
    assert np.array_equal(restored.phi, source.phi)
    assert np.array_equal(restored.spec.bounds, source.spec.bounds)
    assert not restored.phi.flags.writeable
    assert not restored.spec.bounds.flags.writeable


def test_dense_sdf_loader_rejects_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "invalid.npz"
    np.savez_compressed(path, phi=np.ones(1, dtype=np.float32))
    with pytest.raises(ContractError, match="fields"):
        load_dense_sdf(path)


def test_dense_sdf_writer_rejects_non_npz_suffix(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="npz"):
        save_dense_sdf(tmp_path / "sphere.bin", _sphere())
