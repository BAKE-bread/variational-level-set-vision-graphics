from __future__ import annotations

import numpy as np
import pytest

from gvls.data.contracts import CameraBatch, SilhouetteBatch
from gvls.errors import ContractError
from gvls.geometry.grid import DenseSDF, GridSpec


def _valid_camera() -> CameraBatch:
    c2w = np.eye(4, dtype=np.float32)[None, :, :]
    intrinsics = np.array(
        [[[4.0, 0.0, 2.5], [0.0, 4.0, 2.5], [0.0, 0.0, 1.0]]],
        dtype=np.float32,
    )
    return CameraBatch(c2w=c2w, intrinsics=intrinsics, height=5, width=5)


def test_camera_batch_accepts_rigid_transform_and_freezes_arrays() -> None:
    cameras = _valid_camera()
    assert cameras.view_count == 1
    assert not cameras.c2w.flags.writeable
    assert not cameras.intrinsics.flags.writeable


def test_camera_batch_rejects_reflection() -> None:
    c2w = np.eye(4, dtype=np.float32)[None, :, :]
    c2w[0, 0, 0] = -1.0
    intrinsics = np.eye(3, dtype=np.float32)[None, :, :]
    with pytest.raises(ContractError, match="determinant"):
        CameraBatch(c2w=c2w, intrinsics=intrinsics, height=5, width=5)


@pytest.mark.parametrize("ratio", [0.0, 1.0])
def test_silhouette_batch_rejects_empty_or_full_masks(ratio: float) -> None:
    mask = np.full((1, 10, 10), ratio > 0.5, dtype=np.bool_)
    with pytest.raises(ContractError, match="foreground ratio"):
        SilhouetteBatch(mask=mask, view_id=np.array([0], dtype=np.int64))


def test_dense_sdf_requires_both_signs() -> None:
    spec = GridSpec(
        resolution=16,
        bounds=np.array([[-1.0] * 3, [1.0] * 3], dtype=np.float32),
    )
    phi = np.ones((1, 1, 16, 16, 16), dtype=np.float32)
    with pytest.raises(ContractError, match="both negative and positive"):
        DenseSDF(phi=phi, spec=spec)

