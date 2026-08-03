"""The fixed 64^3 production initializer."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from gvls.data.contracts import SceneSplit
from gvls.errors import ContractError
from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.geometry.visual_hull import occupancy_to_sdf, visual_hull_occupancy


def initialize_visual_hull(
    scene: SceneSplit,
    *,
    resolution: int = 64,
    bounds: NDArray[np.float32] | None = None,
    chunk_size: int = 262_144,
    subvoxel_factor: int = 1,
) -> DenseSDF:
    """Construct the deterministic initial SDF from a complete training split."""

    if scene.split != "train":
        raise ContractError("visual-hull initialization requires the training split")
    if scene.cameras.view_count < 8:
        raise ContractError("visual-hull initialization requires at least 8 views")
    if resolution != 64:
        raise ContractError("production visual-hull resolution is fixed at 64")
    if bounds is None:
        bounds = np.array(
            [[-1.2, -1.2, -1.2], [1.2, 1.2, 1.2]],
            dtype=np.float32,
        )
    spec = GridSpec(resolution=resolution, bounds=bounds)
    occupancy = visual_hull_occupancy(
        scene.cameras,
        scene.silhouettes,
        spec,
        chunk_size=chunk_size,
        subvoxel_factor=subvoxel_factor,
    )
    phi_3d = occupancy_to_sdf(occupancy, spec.spacing)
    phi = np.ascontiguousarray(phi_3d[None, None, :, :, :], dtype=np.float32)
    return DenseSDF(phi=phi, spec=spec)
