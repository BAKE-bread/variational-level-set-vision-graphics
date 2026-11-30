from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("yaml")
pytest.importorskip("skimage")
trimesh = pytest.importorskip("trimesh")

from gvls.errors import ContractError, TopologyError
from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.io.export_mesh import (
    MeshData,
    export_mesh_assets,
    extract_mesh,
    extract_preview_mesh,
    load_published_vertex_colors,
    validate_mesh,
)
from gvls.render.ggx import DirectionalLight, GGXMaterial


def _sphere(resolution: int = 64) -> DenseSDF:
    bounds = np.array([[-1.2] * 3, [1.2] * 3], dtype=np.float32)
    axis = np.linspace(-1.2, 1.2, resolution, dtype=np.float32)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    phi = (np.sqrt(x.astype(np.float64) ** 2 + y**2 + z**2) - 0.6).astype(np.float32)[
        None, None
    ]
    return DenseSDF(phi=np.ascontiguousarray(phi), spec=GridSpec(resolution, bounds))


def _material() -> GGXMaterial:
    return GGXMaterial(
        base_color=(0.18, 0.42, 0.78),
        roughness=0.35,
        metallic=0.10,
    )


def _light() -> DirectionalLight:
    return DirectionalLight(
        direction_to_light=(0.40, 0.70, 1.00),
        color=(1.00, 1.00, 1.00),
        intensity=3.0,
        ambient_intensity=0.03,
        gltf_intensity_lux=2049.0,
    )


def test_preview_sphere_is_world_aligned_watertight_and_outward() -> None:
    sdf = _sphere()
    assert not sdf.phi.flags.writeable
    mesh = extract_preview_mesh(sdf)
    report = validate_mesh(mesh, sdf.spec.bounds)
    radius = np.linalg.norm(mesh.vertices, axis=1)
    normal_alignment = np.sum(
        mesh.vertex_normals * mesh.vertices / radius[:, None],
        axis=1,
    )
    assert mesh.vertices.dtype == np.float32
    assert mesh.faces.dtype == np.int64
    assert report.watertight
    assert report.winding_consistent
    assert report.outward
    assert report.connected_components == 1
    assert report.solid_shells == 1
    assert report.cavity_shells == 0
    assert np.max(np.abs(radius - 0.6)) < 0.75 * float(sdf.spec.spacing[0])
    assert float(normal_alignment.mean()) > 0.99
    assert abs(report.signed_volume - 4.0 * np.pi * 0.6**3 / 3.0) < 0.02


def test_release_extractor_rejects_preview_resolution() -> None:
    with pytest.raises(ContractError, match="192"):
        extract_mesh(_sphere())


def test_ply_glb_round_trip_preserves_counts_and_scene_contract(
    tmp_path: Path,
) -> None:
    sdf = _sphere()
    mesh = extract_preview_mesh(sdf)
    report = export_mesh_assets(
        mesh,
        sdf.spec.bounds,
        tmp_path,
        stem="sphere_preview",
        material=_material(),
        light=_light(),
    )
    assert Path(report.ply_path).is_file()
    assert Path(report.glb_path).is_file()
    ply = trimesh.load(report.ply_path, force="mesh", process=False)
    scene = trimesh.load(report.glb_path, force="scene", process=False)
    geometry = next(iter(scene.geometry.values()))
    assert ply.vertices.shape[0] == mesh.vertices.shape[0]
    assert ply.faces.shape[0] == mesh.faces.shape[0]
    assert geometry.vertices.shape[0] == mesh.vertices.shape[0]
    assert geometry.faces.shape[0] == mesh.faces.shape[0]
    expected_rgb = np.array([118, 173, 229], dtype=np.uint8)
    assert ply.visual.kind == "vertex"
    assert np.all(ply.visual.vertex_colors[:, :3] == expected_rgb[None, :])
    assert np.all(ply.visual.vertex_colors[:, 3] == 255)
    assert report.topology.watertight
    assert report.vertex_color_mode == "fixed_material"
    assert report.glb_vertex_color_sha256 is None


def test_multi_view_vertex_colors_survive_ply_and_glb_contract(
    tmp_path: Path,
) -> None:
    sdf = _sphere()
    mesh = extract_preview_mesh(sdf)
    minimum = np.min(mesh.vertices, axis=0)
    extent = np.ptp(mesh.vertices, axis=0)
    linear = np.ascontiguousarray(
        (mesh.vertices - minimum[None, :]) / extent[None, :],
        dtype=np.float32,
    )
    report = export_mesh_assets(
        mesh,
        sdf.spec.bounds,
        tmp_path,
        stem="colored_sphere",
        material=_material(),
        light=_light(),
        vertex_colors_linear=linear,
    )
    ply = trimesh.load(report.ply_path, force="mesh", process=False)
    expected_srgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )
    expected_srgb = np.clip(
        np.rint(expected_srgb * 255.0),
        0.0,
        255.0,
    ).astype(np.uint8)
    assert np.array_equal(ply.visual.vertex_colors[:, :3], expected_srgb)
    assert np.all(ply.visual.vertex_colors[:, 3] == 255)

    payload = Path(report.glb_path).read_bytes()
    json_length = struct.unpack_from("<I", payload, 12)[0]
    tree = json.loads(payload[20 : 20 + json_length].decode("utf-8"))
    primitive = tree["meshes"][0]["primitives"][0]
    accessor = tree["accessors"][primitive["attributes"]["COLOR_0"]]
    pbr = tree["materials"][0]["pbrMetallicRoughness"]
    light = tree["extensions"]["KHR_lights_punctual"]["lights"][0]
    assert accessor["componentType"] == 5121
    assert accessor["type"] == "VEC4"
    assert accessor["normalized"] is True
    assert accessor["count"] == mesh.vertices.shape[0]
    assert pbr["baseColorFactor"] == [1.0, 1.0, 1.0, 1.0]
    assert light["type"] == "directional"
    assert light["intensity"] == 2049.0
    assert report.vertex_color_mode == "multi_view_linear"
    assert report.glb_vertex_color_sha256 is not None
    published = load_published_vertex_colors(
        report.glb_path,
        expected_vertex_count=mesh.vertices.shape[0],
        expected_rgba_sha256=report.glb_vertex_color_sha256,
    )
    expected_linear = np.ascontiguousarray(
        np.rint(linear * 255.0).astype(np.float32) / 255.0,
        dtype=np.float32,
    )
    assert np.array_equal(published, expected_linear)
    assert not published.flags.writeable
    with pytest.raises(TopologyError, match="hash"):
        load_published_vertex_colors(
            report.glb_path,
            expected_vertex_count=mesh.vertices.shape[0],
            expected_rgba_sha256="0" * 64,
        )


def test_vertex_color_contract_rejects_wrong_dtype_before_output(
    tmp_path: Path,
) -> None:
    sdf = _sphere()
    mesh = extract_preview_mesh(sdf)
    output = tmp_path / "must_not_exist"
    with pytest.raises(ContractError, match="vertex_colors_linear"):
        export_mesh_assets(
            mesh,
            sdf.spec.bounds,
            output,
            stem="wrong_colors",
            material=_material(),
            light=_light(),
            vertex_colors_linear=np.zeros(
                (mesh.vertices.shape[0], 3),
                dtype=np.float64,
            ),
        )
    assert not output.exists()


def test_open_mesh_is_rejected_before_output_creation(tmp_path: Path) -> None:
    sdf = _sphere()
    valid = extract_preview_mesh(sdf)
    broken = MeshData(
        vertices=np.array(valid.vertices, copy=True),
        faces=np.ascontiguousarray(valid.faces[1:], dtype=np.int64),
        vertex_normals=np.array(valid.vertex_normals, copy=True),
    )
    with pytest.raises(TopologyError, match="open|non-manifold"):
        export_mesh_assets(
            broken,
            sdf.spec.bounds,
            tmp_path / "must_not_exist",
            stem="broken",
            material=_material(),
            light=_light(),
        )
    assert not (tmp_path / "must_not_exist").exists()


def test_mesh_contract_rejects_non_unit_vertex_normals() -> None:
    valid = extract_preview_mesh(_sphere())
    with pytest.raises(ContractError, match="unit length"):
        MeshData(
            vertices=np.array(valid.vertices, copy=True),
            faces=np.array(valid.faces, copy=True),
            vertex_normals=np.zeros_like(valid.vertex_normals),
        )


def test_sparse_sign_change_is_handled_without_process_failure() -> None:
    resolution = 64
    bounds = np.array([[-1.0] * 3, [1.0] * 3], dtype=np.float32)
    phi = np.ones((1, 1, resolution, resolution, resolution), dtype=np.float32)
    phi[0, 0, resolution // 2, resolution // 2, resolution // 2] = -1.0
    sdf = DenseSDF(phi=phi, spec=GridSpec(resolution, bounds))
    try:
        mesh = extract_preview_mesh(sdf)
    except TopologyError:
        return
    assert validate_mesh(mesh, bounds).watertight
