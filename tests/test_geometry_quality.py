from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("skimage")

from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.geometry.quality import evaluate_mesh_sdf_quality
from gvls.io.export_mesh import extract_preview_mesh


def _sphere() -> DenseSDF:
    resolution = 64
    bounds = np.array([[-1.2] * 3, [1.2] * 3], dtype=np.float32)
    axis = np.linspace(-1.2, 1.2, resolution, dtype=np.float32)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    phi = (
        np.sqrt(x.astype(np.float64) ** 2 + y**2 + z**2) - 0.6
    ).astype(np.float32)[None, None]
    return DenseSDF(
        phi=np.ascontiguousarray(phi),
        spec=GridSpec(resolution=resolution, bounds=bounds),
    )


def test_sphere_mesh_quality_is_scale_aware_and_consistent() -> None:
    sdf = _sphere()
    mesh = extract_preview_mesh(sdf)
    report = evaluate_mesh_sdf_quality(
        sdf,
        mesh.vertices,
        mesh.faces,
        mesh.vertex_normals,
    )
    assert report.surface_vertex_abs_sdf_max_voxels < 1e-4
    assert report.normal_alignment_mean > 0.995
    assert report.normal_alignment_p05 > 0.99
    assert report.eikonal_abs_error_mean < 0.01
    assert report.eikonal_sample_count > 1_000
    assert report.connected_components == 1
    assert report.component_surface_fractions == pytest.approx((1.0,))
    assert report.largest_component_surface_fraction == 1.0
    assert 0.5 < report.edge_length_mean_voxels < 1.5
    # Lewiner Marching Cubes legitimately emits skinny triangles when the
    # isosurface crosses close to a voxel corner. Aspect ratio is therefore a
    # diagnostic, not a sphere-accuracy acceptance threshold.
    assert np.isfinite(report.triangle_aspect_ratio_p95)
    assert report.triangle_aspect_ratio_p95 >= 2.0 / np.sqrt(3.0)
