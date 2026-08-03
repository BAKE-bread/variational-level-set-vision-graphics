"""Dense SDF grid contracts and world-coordinate enumeration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gvls.errors import ContractError, NumericalError


@dataclass(frozen=True, slots=True)
class GridSpec:
    resolution: int
    bounds: NDArray[np.float32]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.resolution, int)
            or isinstance(self.resolution, bool)
            or self.resolution < 16
        ):
            raise ContractError("resolution must be an integer >=16")
        if (
            not isinstance(self.bounds, np.ndarray)
            or self.bounds.dtype != np.float32
            or self.bounds.shape != (2, 3)
        ):
            raise ContractError("bounds must be float32[2,3]")
        if not np.isfinite(self.bounds).all() or np.any(self.bounds[0] >= self.bounds[1]):
            raise ContractError("bounds must be finite with min strictly below max")
        self.bounds.flags.writeable = False

    @property
    def spacing(self) -> NDArray[np.float32]:
        return np.ascontiguousarray(
            (self.bounds[1] - self.bounds[0]) / np.float32(self.resolution - 1),
            dtype=np.float32,
        )

    @property
    def point_count(self) -> int:
        return self.resolution**3

    def world_points(self, start: int, stop: int) -> NDArray[np.float32]:
        if not 0 <= start <= stop <= self.point_count:
            raise ContractError("world-point slice is outside the grid")
        indices = np.arange(start, stop, dtype=np.int64)
        plane = self.resolution * self.resolution
        z_index = indices // plane
        remainder = indices % plane
        y_index = remainder // self.resolution
        x_index = remainder % self.resolution
        xyz_index = np.stack((x_index, y_index, z_index), axis=1).astype(np.float32)
        points = self.bounds[0] + xyz_index * self.spacing
        return np.ascontiguousarray(points, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class DenseSDF:
    """A finite cubic SDF tensor using the project sign convention."""

    phi: NDArray[np.float32]
    spec: GridSpec

    def __post_init__(self) -> None:
        expected = (1, 1, self.spec.resolution, self.spec.resolution, self.spec.resolution)
        if (
            not isinstance(self.phi, np.ndarray)
            or self.phi.dtype != np.float32
            or self.phi.shape != expected
        ):
            raise ContractError(f"phi must be float32{expected}")
        if not np.isfinite(self.phi).all():
            raise NumericalError("phi contains NaN or Inf")
        if not np.any(self.phi < 0.0) or not np.any(self.phi > 0.0):
            raise ContractError("phi must contain both negative and positive values")
        self.phi.flags.writeable = False

