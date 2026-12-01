"""Deterministic natural-distribution rays for held-out validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gvls.data.contracts import RayBundle, SceneSplit
from gvls.data.rays import make_rays
from gvls.errors import ContractError, NumericalError


@dataclass(frozen=True, slots=True)
class FixedValidationBatch:
    rays: RayBundle
    target: NDArray[np.float32]

    def __post_init__(self) -> None:
        count = self.rays.origin.shape[0]
        if (
            not isinstance(self.target, np.ndarray)
            or self.target.dtype != np.float32
            or self.target.shape != (count, 1)
        ):
            raise ContractError("validation target must be float32[N,1]")
        if not np.isfinite(self.target).all():
            raise NumericalError("validation target contains NaN or Inf")
        if np.any((self.target < 0.0) | (self.target > 1.0)):
            raise ContractError("validation target must lie in [0,1]")
        self.target.flags.writeable = False


def build_fixed_validation_batch(
    scene: SceneSplit,
    *,
    ray_count: int = 8192,
    seed: int = 3407,
) -> FixedValidationBatch:
    """Uniformly sample every validation view once and then freeze the result."""

    if scene.split != "val":
        raise ContractError("fixed validation rays require the validation split")
    if (
        not isinstance(ray_count, int)
        or isinstance(ray_count, bool)
        or ray_count < scene.cameras.view_count
        or ray_count > 8192
    ):
        raise ContractError("ray_count must be in [view_count,8192]")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ContractError("seed must be a non-negative integer")
    rng = np.random.default_rng(seed)
    view_count = scene.cameras.view_count
    per_view = np.full(view_count, ray_count // view_count, dtype=np.int64)
    per_view[: ray_count % view_count] += 1
    image_area = scene.cameras.height * scene.cameras.width

    view_parts: list[NDArray[np.int64]] = []
    flat_parts: list[NDArray[np.int64]] = []
    for view_index, count in enumerate(per_view):
        flat = rng.choice(image_area, size=int(count), replace=False)
        view_parts.append(np.full(int(count), view_index, dtype=np.int64))
        flat_parts.append(flat.astype(np.int64, copy=False))
    view_indices = np.ascontiguousarray(np.concatenate(view_parts), dtype=np.int64)
    flat_pixels = np.concatenate(flat_parts)
    width = scene.cameras.width
    pixels = np.ascontiguousarray(
        np.stack((flat_pixels % width, flat_pixels // width), axis=1),
        dtype=np.int64,
    )
    rays = make_rays(scene.cameras, view_indices, pixels)
    target = scene.silhouettes.mask[
        view_indices,
        pixels[:, 1],
        pixels[:, 0],
    ]
    return FixedValidationBatch(
        rays=rays,
        target=np.ascontiguousarray(target[:, None], dtype=np.float32),
    )

