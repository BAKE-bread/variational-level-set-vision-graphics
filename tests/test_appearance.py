from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("skimage")

from gvls.engine.appearance import (
    VertexAppearance,
    _bilinear_sample,
    _fill_unobserved_harmonic,
    transfer_vertex_appearance,
)
from gvls.errors import ContractError
from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.io.export_mesh import MeshData, extract_preview_mesh
from gvls.render.ggx import GGXMaterial


def _sphere() -> DenseSDF:
    resolution = 64
    bounds = np.array([[-1.2] * 3, [1.2] * 3], dtype=np.float32)
    axis = np.linspace(-1.2, 1.2, resolution, dtype=np.float32)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    phi = (np.sqrt(x * x + y * y + z * z) - 0.6).astype(np.float32)[
        None, None
    ]
    return DenseSDF(phi=np.ascontiguousarray(phi), spec=GridSpec(resolution, bounds))


def _appearance(mesh: MeshData) -> VertexAppearance:
    minimum = np.min(mesh.vertices, axis=0)
    linear = np.ascontiguousarray(
        (mesh.vertices - minimum[None, :]) / np.ptp(mesh.vertices, axis=0)[None, :],
        dtype=np.float32,
    )
    count = mesh.vertices.shape[0]
    return VertexAppearance(
        linear_rgb=linear,
        observed=np.ones(count, dtype=np.bool_),
        observation_count=np.ones(count, dtype=np.uint16),
        confidence=np.ones(count, dtype=np.float32),
    )


def _material() -> GGXMaterial:
    return GGXMaterial(
        base_color=(0.72, 0.28, 0.045),
        roughness=0.62,
        metallic=0.0,
    )


def test_vertex_appearance_is_strict_and_immutable() -> None:
    mesh = extract_preview_mesh(_sphere())
    appearance = _appearance(mesh)
    assert not appearance.linear_rgb.flags.writeable
    assert not appearance.observed.flags.writeable
    bad_observed = np.zeros(appearance.vertex_count, dtype=np.bool_)
    with pytest.raises(ContractError, match="observed"):
        VertexAppearance(
            linear_rgb=np.array(appearance.linear_rgb, copy=True),
            observed=bad_observed,
            observation_count=np.ones(appearance.vertex_count, dtype=np.uint16),
            confidence=np.ones(appearance.vertex_count, dtype=np.float32),
        )


def test_bilinear_sampler_uses_continuous_pixel_centers() -> None:
    image = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    pixels = np.array([[0.5, 0.5], [0.25, 0.75]], dtype=np.float32)
    sampled = _bilinear_sample(image, pixels)
    assert sampled.tolist() == pytest.approx([1.5, 1.75])


def test_harmonic_fill_preserves_observations_and_converges() -> None:
    mesh = extract_preview_mesh(_sphere())
    colors = np.zeros_like(mesh.vertices, dtype=np.float32)
    observed = np.ascontiguousarray(mesh.vertices[:, 1] > 0.0, dtype=np.bool_)
    colors[observed] = _appearance(mesh).linear_rgb[observed]
    (
        filled,
        harmonic_count,
        fallback_components,
        fallback_vertices,
        distance_p95,
        distance_max,
        residual,
    ) = _fill_unobserved_harmonic(mesh, colors, observed)
    assert np.array_equal(filled[observed], colors[observed])
    assert np.isfinite(filled).all()
    assert np.all((filled >= 0.0) & (filled <= 1.0))
    assert harmonic_count == np.count_nonzero(~observed)
    assert fallback_components == 0
    assert fallback_vertices == 0
    assert 0.0 < distance_p95 <= distance_max
    assert residual <= 1.1e-6


def test_transfer_uses_material_color_only_for_new_csg_surface() -> None:
    sdf = _sphere()
    source_mesh = extract_preview_mesh(sdf)
    source = _appearance(source_mesh)
    unchanged, unchanged_report = transfer_vertex_appearance(
        sdf,
        source_mesh,
        source,
        source_mesh,
        _material(),
    )
    assert unchanged_report.outside_source_surface_vertex_count == 0
    assert unchanged_report.inside_source_surface_vertex_count == 0
    assert np.array_equal(unchanged.linear_rgb, source.linear_rgb)

    shifted_mesh = MeshData(
        vertices=np.ascontiguousarray(
            source_mesh.vertices + np.array([0.35, 0.0, 0.0], dtype=np.float32),
            dtype=np.float32,
        ),
        faces=np.array(source_mesh.faces, copy=True),
        vertex_normals=np.array(source_mesh.vertex_normals, copy=True),
    )
    shifted, report = transfer_vertex_appearance(
        sdf,
        source_mesh,
        source,
        shifted_mesh,
        _material(),
    )
    new_count = (
        report.outside_source_surface_vertex_count
        + report.inside_source_surface_vertex_count
    )
    assert new_count > 0
    new_mask = shifted.observation_count == 0
    assert np.count_nonzero(new_mask) == new_count
    assert np.allclose(
        shifted.linear_rgb[new_mask],
        np.asarray(_material().base_color, dtype=np.float32),
    )
