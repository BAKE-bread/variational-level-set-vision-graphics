"""Immutable NumPy contracts at the data/geometry boundary."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from gvls.errors import ContractError

Float32Array = NDArray[np.float32]
Int64Array = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


def _require_array(
    value: np.ndarray,
    *,
    name: str,
    dtype: np.dtype,
    ndim: int,
) -> None:
    if not isinstance(value, np.ndarray):
        raise ContractError(f"{name} must be a numpy.ndarray")
    if value.dtype != dtype:
        raise ContractError(f"{name} must have dtype {dtype}, got {value.dtype}")
    if value.ndim != ndim:
        raise ContractError(f"{name} must have {ndim} dimensions, got {value.ndim}")


def _freeze(*arrays: np.ndarray) -> None:
    for array in arrays:
        array.flags.writeable = False


@dataclass(frozen=True, slots=True)
class CameraBatch:
    """Calibrated OpenGL cameras with one intrinsics matrix per view."""

    c2w: Float32Array
    intrinsics: Float32Array
    height: int
    width: int

    def __post_init__(self) -> None:
        _require_array(self.c2w, name="c2w", dtype=np.dtype(np.float32), ndim=3)
        _require_array(
            self.intrinsics,
            name="intrinsics",
            dtype=np.dtype(np.float32),
            ndim=3,
        )
        if self.c2w.shape[1:] != (4, 4) or self.c2w.shape[0] == 0:
            raise ContractError(f"c2w must have shape [V,4,4] with V>0, got {self.c2w.shape}")
        if self.intrinsics.shape != (self.c2w.shape[0], 3, 3):
            raise ContractError(
                "intrinsics must have shape [V,3,3] and match the c2w view count"
            )
        if not isinstance(self.height, int) or not isinstance(self.width, int):
            raise ContractError("height and width must be integers")
        if self.height <= 0 or self.width <= 0:
            raise ContractError("height and width must be positive")
        if not np.isfinite(self.c2w).all() or not np.isfinite(self.intrinsics).all():
            raise ContractError("camera matrices must be finite")

        expected_bottom = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        if not np.allclose(self.c2w[:, 3, :], expected_bottom, atol=1e-6, rtol=0.0):
            raise ContractError("every c2w bottom row must be [0,0,0,1]")

        rotations = self.c2w[:, :3, :3]
        gram = np.swapaxes(rotations, 1, 2) @ rotations
        identity = np.eye(3, dtype=np.float32)[None, :, :]
        if float(np.max(np.abs(gram - identity))) >= 1e-4:
            raise ContractError("c2w rotation blocks must be orthonormal within 1e-4")
        determinants = np.linalg.det(rotations)
        if not np.allclose(determinants, 1.0, atol=1e-4, rtol=0.0):
            raise ContractError("c2w rotation blocks must have determinant +1")

        expected_k_bottom = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if not np.allclose(
            self.intrinsics[:, 2, :],
            expected_k_bottom,
            atol=1e-6,
            rtol=0.0,
        ):
            raise ContractError("every intrinsics bottom row must be [0,0,1]")
        if np.any(self.intrinsics[:, 0, 0] <= 0.0) or np.any(
            self.intrinsics[:, 1, 1] <= 0.0
        ):
            raise ContractError("camera focal lengths must be positive")
        cx = self.intrinsics[:, 0, 2]
        cy = self.intrinsics[:, 1, 2]
        if np.any((cx < 0.0) | (cx > self.width)) or np.any(
            (cy < 0.0) | (cy > self.height)
        ):
            raise ContractError("principal points must lie inside the image extent")
        _freeze(self.c2w, self.intrinsics)

    @property
    def view_count(self) -> int:
        return int(self.c2w.shape[0])


@dataclass(frozen=True, slots=True)
class SilhouetteBatch:
    """Binary object masks paired with stable integer view identifiers."""

    mask: BoolArray
    view_id: Int64Array

    def __post_init__(self) -> None:
        _require_array(self.mask, name="mask", dtype=np.dtype(np.bool_), ndim=3)
        _require_array(self.view_id, name="view_id", dtype=np.dtype(np.int64), ndim=1)
        if self.mask.shape[0] == 0:
            raise ContractError("mask must contain at least one view")
        if self.view_id.shape != (self.mask.shape[0],):
            raise ContractError("view_id must have shape [V] and match mask")
        if np.unique(self.view_id).size != self.view_id.size:
            raise ContractError("view_id values must be unique")
        ratios = self.mask.reshape(self.mask.shape[0], -1).mean(axis=1)
        invalid = (ratios < 0.01) | (ratios > 0.90)
        if np.any(invalid):
            bad_id = int(self.view_id[int(np.flatnonzero(invalid)[0])])
            raise ContractError(
                f"view {bad_id} foreground ratio must be in [0.01,0.90]"
            )
        _freeze(self.mask, self.view_id)

    @property
    def view_count(self) -> int:
        return int(self.mask.shape[0])

    @property
    def height(self) -> int:
        return int(self.mask.shape[1])

    @property
    def width(self) -> int:
        return int(self.mask.shape[2])


@dataclass(frozen=True, slots=True)
class RayBundle:
    """World-space rays and their source image coordinates."""

    origin: Float32Array
    direction: Float32Array
    pixels: Int64Array
    view_id: Int64Array

    def __post_init__(self) -> None:
        _require_array(self.origin, name="origin", dtype=np.dtype(np.float32), ndim=2)
        _require_array(
            self.direction,
            name="direction",
            dtype=np.dtype(np.float32),
            ndim=2,
        )
        _require_array(self.pixels, name="pixels", dtype=np.dtype(np.int64), ndim=2)
        _require_array(self.view_id, name="view_id", dtype=np.dtype(np.int64), ndim=1)
        count = self.origin.shape[0]
        if count == 0:
            raise ContractError("ray bundle must be non-empty")
        if self.origin.shape != (count, 3) or self.direction.shape != (count, 3):
            raise ContractError("origin and direction must have shape [N,3]")
        if self.pixels.shape != (count, 2) or self.view_id.shape != (count,):
            raise ContractError("pixels must be [N,2] and view_id must be [N]")
        if not np.isfinite(self.origin).all() or not np.isfinite(self.direction).all():
            raise ContractError("ray origin and direction must be finite")
        lengths = np.linalg.norm(self.direction, axis=1)
        if not np.allclose(lengths, 1.0, atol=1e-5, rtol=0.0):
            raise ContractError("ray directions must be unit length within 1e-5")
        _freeze(self.origin, self.direction, self.pixels, self.view_id)


@dataclass(frozen=True, slots=True)
class SceneSplit:
    """One validated scene split with exact source image paths."""

    scene_name: str
    split: str
    cameras: CameraBatch
    silhouettes: SilhouetteBatch
    image_paths: tuple[Path, ...]

    def __post_init__(self) -> None:
        if not self.scene_name or self.split not in {"train", "val", "test"}:
            raise ContractError("scene_name must be non-empty and split must be train/val/test")
        count = self.cameras.view_count
        if self.silhouettes.view_count != count or len(self.image_paths) != count:
            raise ContractError("camera, silhouette, and image path counts must match")
        if (self.silhouettes.height, self.silhouettes.width) != (
            self.cameras.height,
            self.cameras.width,
        ):
            raise ContractError("silhouette and camera image dimensions must match")
        if len(set(self.image_paths)) != len(self.image_paths):
            raise ContractError("source image paths must be unique within a split")

