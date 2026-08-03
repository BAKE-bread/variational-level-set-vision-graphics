"""Dense-grid geometry and initialization operators."""

from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.geometry.topology import (
    TopologySanitizationReport,
    seal_unresolved_cavities,
)
from gvls.geometry.visual_hull import occupancy_to_sdf, visual_hull_occupancy

__all__ = [
    "DenseSDF",
    "GridSpec",
    "TopologySanitizationReport",
    "occupancy_to_sdf",
    "seal_unresolved_cavities",
    "visual_hull_occupancy",
]
