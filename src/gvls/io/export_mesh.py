"""Frozen-SDF surface extraction, topology checks, and atomic PLY/GLB export."""

from __future__ import annotations

import io
import hashlib
import json
import math
import os
import re
import struct
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gvls.errors import ContractError, TopologyError
from gvls.geometry.grid import DenseSDF
from gvls.geometry.quality import sample_sdf_gradient
from gvls.io.atomic import sha256_file, write_bytes_fsync
from gvls.render.ggx import DirectionalLight, GGXMaterial

FINAL_RESOLUTION = 192
PREVIEW_RESOLUTIONS = frozenset({64, 128})
_ASSET_STEM = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class MeshData:
    """A topology-verified triangle surface in world XYZ coordinates."""

    vertices: NDArray[np.float32]
    faces: NDArray[np.int64]
    vertex_normals: NDArray[np.float32]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.vertices, np.ndarray)
            or self.vertices.dtype != np.float32
            or self.vertices.ndim != 2
            or self.vertices.shape[1:] != (3,)
            or self.vertices.shape[0] == 0
        ):
            raise ContractError("vertices must be non-empty float32[N,3]")
        if (
            not isinstance(self.faces, np.ndarray)
            or self.faces.dtype != np.int64
            or self.faces.ndim != 2
            or self.faces.shape[1:] != (3,)
            or self.faces.shape[0] == 0
        ):
            raise ContractError("faces must be non-empty int64[F,3]")
        if (
            not isinstance(self.vertex_normals, np.ndarray)
            or self.vertex_normals.dtype != np.float32
            or self.vertex_normals.shape != self.vertices.shape
        ):
            raise ContractError("vertex_normals must be float32[N,3]")
        if (
            not np.isfinite(self.vertices).all()
            or not np.isfinite(self.vertex_normals).all()
        ):
            raise ContractError("mesh vertices and normals must be finite")
        normal_length = np.linalg.norm(
            self.vertex_normals.astype(np.float64),
            axis=1,
        )
        if not np.allclose(normal_length, 1.0, atol=1e-4, rtol=0.0):
            raise ContractError("vertex_normals must be unit length within 1e-4")
        self.vertices.flags.writeable = False
        self.faces.flags.writeable = False
        self.vertex_normals.flags.writeable = False


@dataclass(frozen=True, slots=True)
class TopologyReport:
    vertex_count: int
    face_count: int
    edge_count: int
    connected_components: int
    solid_shells: int
    cavity_shells: int
    surface_area: float
    signed_volume: float
    watertight: bool
    winding_consistent: bool
    outward: bool


@dataclass(frozen=True, slots=True)
class MeshExportReport:
    ply_path: str
    glb_path: str
    ply_sha256: str
    glb_sha256: str
    vertex_color_mode: str
    ply_vertex_color_sha256: str
    glb_vertex_color_sha256: str | None
    topology: TopologyReport


def _signed_volume(vertices: NDArray[np.float32], faces: NDArray[np.int64]) -> float:
    triangle = vertices.astype(np.float64, copy=False)[faces]
    return float(
        np.einsum(
            "ij,ij->i",
            triangle[:, 0],
            np.cross(triangle[:, 1], triangle[:, 2]),
            optimize=True,
        ).sum()
        / 6.0
    )


def _component_shells(
    vertex_count: int,
    vertices: NDArray[np.float32],
    faces: NDArray[np.int64],
) -> tuple[int, int, int]:
    parent = np.arange(vertex_count, dtype=np.int64)

    def find(index: int) -> int:
        root = index
        while int(parent[root]) != root:
            root = int(parent[root])
        while int(parent[index]) != index:
            following = int(parent[index])
            parent[index] = root
            index = following
        return root

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    for first, second, third in faces:
        union(int(first), int(second))
        union(int(second), int(third))
    referenced = np.unique(faces)
    roots = {find(int(index)) for index in referenced}
    face_roots = np.fromiter(
        (find(int(index)) for index in faces[:, 0]),
        dtype=np.int64,
        count=faces.shape[0],
    )
    triangle = vertices.astype(np.float64, copy=False)[faces]
    signed_contribution = (
        np.einsum(
            "ij,ij->i",
            triangle[:, 0],
            np.cross(triangle[:, 1], triangle[:, 2]),
            optimize=True,
        )
        / 6.0
    )
    component_volume: dict[int, float] = {}
    for root, contribution in zip(
        face_roots.tolist(),
        signed_contribution.tolist(),
        strict=True,
    ):
        component_volume[root] = component_volume.get(root, 0.0) + contribution
    invalid_volume = any(
        not math.isfinite(volume) or volume == 0.0
        for volume in component_volume.values()
    )
    if invalid_volume:
        raise TopologyError(
            "mesh contains a shell with zero or non-finite signed volume"
        )
    solid_shells = sum(volume > 0.0 for volume in component_volume.values())
    cavity_shells = sum(volume < 0.0 for volume in component_volume.values())
    return len(roots), solid_shells, cavity_shells


def validate_mesh(
    mesh: MeshData,
    bounds: NDArray[np.float32],
) -> TopologyReport:
    """Reject invalid indices, open/non-manifold edges, winding, and inward normals."""

    if (
        not isinstance(bounds, np.ndarray)
        or bounds.dtype != np.float32
        or bounds.shape != (2, 3)
        or not np.isfinite(bounds).all()
        or np.any(bounds[0] >= bounds[1])
    ):
        raise ContractError("bounds must be finite float32[2,3]")
    vertices = mesh.vertices
    faces = mesh.faces
    vertex_count = int(vertices.shape[0])
    if np.any(faces < 0) or np.any(faces >= vertex_count):
        raise TopologyError("mesh face index lies outside the vertex array")
    if np.unique(faces).size != vertex_count:
        raise TopologyError("mesh contains an unreferenced vertex")
    if np.any(
        (faces[:, 0] == faces[:, 1])
        | (faces[:, 1] == faces[:, 2])
        | (faces[:, 2] == faces[:, 0])
    ):
        raise TopologyError("mesh contains a repeated-index triangle")
    triangle = vertices.astype(np.float64, copy=False)[faces]
    double_area = np.linalg.norm(
        np.cross(
            triangle[:, 1] - triangle[:, 0],
            triangle[:, 2] - triangle[:, 0],
        ),
        axis=1,
    )
    if np.any(double_area <= 0.0) or not np.isfinite(double_area).all():
        raise TopologyError("mesh contains a zero-area or non-finite triangle")

    directed_edges = np.concatenate(
        (
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]],
        ),
        axis=0,
    )
    undirected_edges = np.sort(directed_edges, axis=1)
    unique_edges, inverse, counts = np.unique(
        undirected_edges,
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    if np.any(counts != 2):
        raise TopologyError("mesh is open or contains a non-manifold edge")
    direction = np.where(
        directed_edges[:, 0] < directed_edges[:, 1],
        np.int64(1),
        np.int64(-1),
    )
    direction_sum = np.bincount(
        inverse,
        weights=direction,
        minlength=unique_edges.shape[0],
    )
    if np.any(direction_sum != 0.0):
        raise TopologyError("adjacent triangle winding is inconsistent")

    extent = bounds[1].astype(np.float64) - bounds[0].astype(np.float64)
    tolerance = max(float(extent.max()) * 1e-6, 1e-7)
    if np.any(vertices < bounds[0] - tolerance) or np.any(
        vertices > bounds[1] + tolerance
    ):
        raise TopologyError("mesh AABB lies outside the SDF scene bounds")
    signed_volume = _signed_volume(vertices, faces)
    if not math.isfinite(signed_volume) or signed_volume <= 0.0:
        raise TopologyError("mesh normals are not consistently outward")
    surface_area = float(0.5 * double_area.sum())
    connected_components, solid_shells, cavity_shells = _component_shells(
        vertex_count,
        vertices,
        faces,
    )
    return TopologyReport(
        vertex_count=vertex_count,
        face_count=int(faces.shape[0]),
        edge_count=int(unique_edges.shape[0]),
        connected_components=connected_components,
        solid_shells=solid_shells,
        cavity_shells=cavity_shells,
        surface_area=surface_area,
        signed_volume=signed_volume,
        watertight=True,
        winding_consistent=True,
        outward=True,
    )


def _extract_surface(sdf: DenseSDF) -> MeshData:
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:  # pragma: no cover - fixed runtime dependency
        raise ContractError(
            "scikit-image 0.26.0 is required for mesh extraction"
        ) from exc

    # DenseSDF is immutable, while scikit-image's Cython backend requests a
    # writable buffer even though extraction is semantically read-only.
    volume = sdf.phi[0, 0].copy()
    spacing_xyz = sdf.spec.spacing
    try:
        vertices_zyx, faces, _, _ = marching_cubes(
            volume,
            level=0.0,
            spacing=(
                float(spacing_xyz[2]),
                float(spacing_xyz[1]),
                float(spacing_xyz[0]),
            ),
            gradient_direction="ascent",
            step_size=1,
            allow_degenerate=False,
            method="lewiner",
        )
    except (RuntimeError, ValueError) as exc:
        raise TopologyError(
            "Marching Cubes could not extract the zero level set"
        ) from exc
    vertices_xyz = vertices_zyx[:, [2, 1, 0]].astype(np.float32, copy=False)
    vertices_xyz += sdf.spec.bounds[0]
    vertices = np.ascontiguousarray(vertices_xyz, dtype=np.float32)
    triangles = np.ascontiguousarray(faces, dtype=np.int64)
    if _signed_volume(vertices, triangles) < 0.0:
        triangles = np.ascontiguousarray(triangles[:, [0, 2, 1]], dtype=np.int64)
    normals = sample_sdf_gradient(sdf, vertices, normalize=True)
    mesh = MeshData(vertices=vertices, faces=triangles, vertex_normals=normals)
    validate_mesh(mesh, sdf.spec.bounds)
    return mesh


def extract_mesh(sdf: DenseSDF) -> MeshData:
    """Extract a release mesh; only a frozen 192-cubed SDF is accepted."""

    if sdf.spec.resolution != FINAL_RESOLUTION:
        raise ContractError("release mesh extraction requires a 192-cubed SDF")
    return _extract_surface(sdf)


def extract_preview_mesh(sdf: DenseSDF) -> MeshData:
    """Extract a non-release mesh for the fixed 64/128-cubed validation stages."""

    if sdf.spec.resolution not in PREVIEW_RESOLUTIONS:
        raise ContractError("preview mesh extraction requires a 64- or 128-cubed SDF")
    return _extract_surface(sdf)


def _look_at_transform(
    eye: NDArray[np.float64],
    target: NDArray[np.float64],
) -> NDArray[np.float64]:
    backward = eye - target
    backward /= np.linalg.norm(backward)
    up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(up_hint, backward)
    if np.linalg.norm(right) <= 1e-8:
        up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(up_hint, backward)
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.stack((right, up, backward), axis=1)
    transform[:3, 3] = eye
    return transform


def _directional_light_transform(
    direction_to_light: tuple[float, float, float],
) -> NDArray[np.float64]:
    backward = np.asarray(direction_to_light, dtype=np.float64)
    backward /= np.linalg.norm(backward)
    transform = _look_at_transform(backward, np.zeros(3, dtype=np.float64))
    transform[:3, 3] = 0.0
    return transform


def _gltf_matrix(transform: NDArray[np.float64]) -> list[float]:
    return transform.T.reshape(-1).tolist()


def _scene_postprocessor(
    light: DirectionalLight,
    vertex_color_material: GGXMaterial | None = None,
) -> Any:
    def postprocess(tree: dict[str, Any]) -> None:
        scenes = tree.get("scenes")
        if not isinstance(scenes, list) or len(scenes) != 1:
            raise TopologyError("GLB exporter produced an unexpected scene graph")
        if vertex_color_material is not None:
            existing_materials = tree.get("materials")
            if existing_materials is not None and existing_materials != []:
                raise TopologyError(
                    "vertex-colored GLB unexpectedly contains a material"
                )
            meshes = tree.get("meshes")
            if not isinstance(meshes, list) or len(meshes) != 1:
                raise TopologyError("vertex-colored GLB must contain one mesh")
            primitives = meshes[0].get("primitives")
            if not isinstance(primitives, list) or len(primitives) != 1:
                raise TopologyError("vertex-colored GLB must contain one primitive")
            attributes = primitives[0].get("attributes")
            if not isinstance(attributes, dict) or "COLOR_0" not in attributes:
                raise TopologyError("vertex-colored GLB lacks COLOR_0")
            tree["materials"] = [
                {
                    "name": "GVLS_Material",
                    "doubleSided": False,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "metallicFactor": vertex_color_material.metallic,
                        "roughnessFactor": vertex_color_material.roughness,
                    },
                }
            ]
            primitives[0]["material"] = 0
        nodes = tree.setdefault("nodes", [])
        camera_index = len(tree.setdefault("cameras", []))
        tree["cameras"].append(
            {
                "name": "GVLS_Camera",
                "type": "perspective",
                "perspective": {
                    "aspectRatio": 1.0,
                    "yfov": math.radians(45.0),
                    "znear": 0.01,
                    "zfar": 100.0,
                },
            }
        )
        camera_node = len(nodes)
        nodes.append(
            {
                "name": "GVLS_Camera",
                "camera": camera_index,
                "matrix": _gltf_matrix(
                    _look_at_transform(
                        np.array([3.0, 2.0, 3.0], dtype=np.float64),
                        np.zeros(3, dtype=np.float64),
                    )
                ),
            }
        )
        extensions_used = tree.setdefault("extensionsUsed", [])
        if "KHR_lights_punctual" not in extensions_used:
            extensions_used.append("KHR_lights_punctual")
        root_extensions = tree.setdefault("extensions", {})
        root_extensions["KHR_lights_punctual"] = {
            "lights": [
                {
                    "name": "GVLS_KeyLight",
                    "type": "directional",
                    "color": list(light.color),
                    "intensity": light.export_intensity_lux,
                }
            ]
        }
        light_node = len(nodes)
        nodes.append(
            {
                "name": "GVLS_KeyLight",
                "extensions": {"KHR_lights_punctual": {"light": 0}},
                "matrix": _gltf_matrix(
                    _directional_light_transform(light.direction_to_light)
                ),
            }
        )
        scene_nodes = scenes[0].setdefault("nodes", [])
        scene_nodes.extend((camera_node, light_node))

    return postprocess


def _glb_json(payload: bytes) -> dict[str, Any]:
    if len(payload) < 20 or payload[:4] != b"glTF":
        raise TopologyError("GLB payload has an invalid header")
    version, total_length = struct.unpack_from("<II", payload, 4)
    if version != 2 or total_length != len(payload):
        raise TopologyError("GLB version or declared length is invalid")
    chunk_length, chunk_type = struct.unpack_from("<II", payload, 12)
    if chunk_type != 0x4E4F534A or 20 + chunk_length > len(payload):
        raise TopologyError("GLB does not begin with a valid JSON chunk")
    try:
        value = json.loads(payload[20 : 20 + chunk_length].decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise TopologyError("GLB JSON chunk cannot be decoded") from exc
    if not isinstance(value, dict):
        raise TopologyError("GLB JSON root must be an object")
    return value


def _glb_color_bytes(
    payload: bytes,
    expected_vertex_count: int,
) -> NDArray[np.uint8]:
    tree = _glb_json(payload)
    meshes = tree.get("meshes")
    accessors = tree.get("accessors")
    buffer_views = tree.get("bufferViews")
    if (
        not isinstance(meshes, list)
        or len(meshes) != 1
        or not isinstance(accessors, list)
        or not isinstance(buffer_views, list)
    ):
        raise TopologyError("vertex-colored GLB buffer schema is invalid")
    primitives = meshes[0].get("primitives")
    if not isinstance(primitives, list) or len(primitives) != 1:
        raise TopologyError("vertex-colored GLB primitive schema is invalid")
    attributes = primitives[0].get("attributes")
    if not isinstance(attributes, dict) or not isinstance(
        attributes.get("COLOR_0"), int
    ):
        raise TopologyError("vertex-colored GLB lacks a COLOR_0 accessor")
    accessor_index = attributes["COLOR_0"]
    if accessor_index < 0 or accessor_index >= len(accessors):
        raise TopologyError("GLB COLOR_0 accessor index is invalid")
    accessor = accessors[accessor_index]
    if (
        not isinstance(accessor, dict)
        or accessor.get("componentType") != 5121
        or accessor.get("type") != "VEC4"
        or accessor.get("normalized") is not True
        or accessor.get("count") != expected_vertex_count
        or not isinstance(accessor.get("bufferView"), int)
    ):
        raise TopologyError("GLB COLOR_0 must be normalized uint8 VEC4")
    view_index = accessor["bufferView"]
    if view_index < 0 or view_index >= len(buffer_views):
        raise TopologyError("GLB COLOR_0 bufferView index is invalid")
    buffer_view = buffer_views[view_index]
    if not isinstance(buffer_view, dict):
        raise TopologyError("GLB COLOR_0 bufferView is invalid")
    json_length = struct.unpack_from("<I", payload, 12)[0]
    binary_header = 20 + json_length
    if binary_header + 8 > len(payload):
        raise TopologyError("GLB lacks a binary chunk")
    binary_length, binary_type = struct.unpack_from("<II", payload, binary_header)
    binary_start = binary_header + 8
    if binary_type != 0x004E4942 or binary_start + binary_length > len(payload):
        raise TopologyError("GLB binary chunk is invalid")
    byte_offset = int(buffer_view.get("byteOffset", 0)) + int(
        accessor.get("byteOffset", 0)
    )
    byte_stride = int(buffer_view.get("byteStride", 4))
    required = byte_offset + (expected_vertex_count - 1) * byte_stride + 4
    if byte_stride < 4 or byte_offset < 0 or required > binary_length:
        raise TopologyError("GLB COLOR_0 byte range is invalid")
    return np.array(
        np.ndarray(
            shape=(expected_vertex_count, 4),
            dtype=np.uint8,
            buffer=payload,
            offset=binary_start + byte_offset,
            strides=(byte_stride, 1),
        ),
        copy=True,
    )


def load_published_vertex_colors(
    path: Path | str,
    *,
    expected_vertex_count: int,
    expected_rgba_sha256: str,
) -> NDArray[np.float32]:
    """Read the normalized linear COLOR_0 bytes from one frozen release GLB."""

    if (
        not isinstance(expected_vertex_count, int)
        or isinstance(expected_vertex_count, bool)
        or expected_vertex_count <= 0
    ):
        raise ContractError("expected_vertex_count must be a positive integer")
    if (
        not isinstance(expected_rgba_sha256, str)
        or _SHA256.fullmatch(expected_rgba_sha256) is None
    ):
        raise ContractError("expected_rgba_sha256 must be a lowercase SHA-256")
    try:
        payload = Path(path).resolve(strict=True).read_bytes()
    except (OSError, TypeError) as exc:
        raise ContractError("cannot read published GLB") from exc
    colors = _glb_color_bytes(payload, expected_vertex_count)
    actual_sha256 = hashlib.sha256(colors.tobytes(order="C")).hexdigest()
    if actual_sha256 != expected_rgba_sha256:
        raise TopologyError("published GLB COLOR_0 hash differs from quality evidence")
    if not np.all(colors[:, 3] == np.uint8(255)):
        raise TopologyError("published GLB COLOR_0 must be fully opaque")
    linear = np.ascontiguousarray(colors[:, :3].astype(np.float32) / 255.0)
    linear.flags.writeable = False
    return linear


def _validate_glb_scene(
    payload: bytes,
    material: GGXMaterial,
    light: DirectionalLight,
    expected_vertex_colors: NDArray[np.uint8] | None = None,
) -> None:
    tree = _glb_json(payload)
    materials = tree.get("materials")
    cameras = tree.get("cameras")
    lights = tree.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights")
    if not isinstance(materials, list) or len(materials) != 1:
        raise TopologyError("GLB must contain exactly one material")
    pbr = materials[0].get("pbrMetallicRoughness", {})
    base = pbr.get("baseColorFactor")
    expected_base = (
        (1.0, 1.0, 1.0)
        if expected_vertex_colors is not None
        else material.base_color
    )
    if (
        not isinstance(base, list)
        or len(base) != 4
        or not np.allclose(base[:3], expected_base, atol=1.0 / 255.0, rtol=0.0)
        or not math.isclose(float(base[3]), 1.0, abs_tol=1.0 / 255.0)
        or not math.isclose(
            float(pbr.get("roughnessFactor", -1.0)),
            material.roughness,
            abs_tol=1e-7,
        )
        or not math.isclose(
            float(pbr.get("metallicFactor", -1.0)),
            material.metallic,
            abs_tol=1e-7,
        )
    ):
        raise TopologyError("GLB PBR material does not match the fixed material")
    if not isinstance(cameras, list) or len(cameras) != 1:
        raise TopologyError("GLB must contain exactly one camera")
    if not isinstance(lights, list) or len(lights) != 1:
        raise TopologyError("GLB must contain exactly one punctual light")
    glb_light = lights[0]
    if (
        not isinstance(glb_light, dict)
        or glb_light.get("type") != "directional"
        or not np.allclose(
            glb_light.get("color", ()),
            light.color,
            atol=1e-7,
            rtol=0.0,
        )
        or not math.isclose(
            float(glb_light.get("intensity", -1.0)),
            light.export_intensity_lux,
            abs_tol=1e-7,
            rel_tol=0.0,
        )
    ):
        raise TopologyError("GLB directional light differs from the export contract")
    if expected_vertex_colors is not None:
        colors = _glb_color_bytes(payload, expected_vertex_colors.shape[0])
        if not np.array_equal(colors, expected_vertex_colors):
            raise TopologyError("GLB COLOR_0 bytes differ from the linear RGB input")


def _linear_rgb_to_srgb_uint8(
    color: tuple[float, float, float] | NDArray[np.float32],
) -> NDArray[np.uint8]:
    linear = np.asarray(color, dtype=np.float64)
    srgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.rint(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def _export_payloads(
    mesh: MeshData,
    material: GGXMaterial,
    light: DirectionalLight,
    vertex_colors_linear: NDArray[np.float32] | None,
) -> tuple[bytes, bytes, str, str | None, str]:
    try:
        import trimesh
        from trimesh.exchange.gltf import export_glb
        from trimesh.exchange.ply import export_ply
        from trimesh.visual.color import ColorVisuals
        from trimesh.visual.material import PBRMaterial
        from trimesh.visual.texture import TextureVisuals
    except ImportError as exc:  # pragma: no cover - fixed runtime dependency
        raise ContractError("Trimesh 4.12.2 is required for mesh export") from exc

    surface = trimesh.Trimesh(
        vertices=np.array(mesh.vertices, copy=True),
        faces=np.array(mesh.faces, copy=True),
        vertex_normals=np.array(mesh.vertex_normals, copy=True),
        process=False,
        validate=False,
    )
    if (
        not bool(surface.is_watertight)
        or not bool(surface.is_winding_consistent)
        or not bool(surface.is_volume)
    ):
        raise TopologyError("Trimesh rejected the surface as a closed outward volume")
    if vertex_colors_linear is None:
        linear = np.broadcast_to(
            np.asarray(material.base_color, dtype=np.float32),
            (mesh.vertices.shape[0], 3),
        ).copy()
        vertex_color_mode = "fixed_material"
    else:
        if (
            not isinstance(vertex_colors_linear, np.ndarray)
            or vertex_colors_linear.dtype != np.float32
            or vertex_colors_linear.shape != (mesh.vertices.shape[0], 3)
            or not np.isfinite(vertex_colors_linear).all()
            or np.any((vertex_colors_linear < 0.0) | (vertex_colors_linear > 1.0))
        ):
            raise ContractError(
                "vertex_colors_linear must be finite float32[N,3] in [0,1]"
            )
        linear = np.array(vertex_colors_linear, copy=True, dtype=np.float32)
        vertex_color_mode = "multi_view_linear"
    ply_vertex_colors = np.empty((mesh.vertices.shape[0], 4), dtype=np.uint8)
    ply_vertex_colors[:, :3] = _linear_rgb_to_srgb_uint8(linear)
    ply_vertex_colors[:, 3] = np.uint8(255)
    surface.visual = ColorVisuals(
        mesh=surface,
        vertex_colors=ply_vertex_colors,
    )
    ply_payload = export_ply(
        surface,
        encoding="binary_little_endian",
        vertex_normal=True,
    )
    glb_vertex_colors: NDArray[np.uint8] | None = None
    if vertex_colors_linear is None:
        pbr = PBRMaterial(
            name="GVLS_Material",
            baseColorFactor=[*material.base_color, 1.0],
            metallicFactor=material.metallic,
            roughnessFactor=material.roughness,
            doubleSided=False,
        )
        surface.visual = TextureVisuals(material=pbr)
    else:
        glb_vertex_colors = np.empty_like(ply_vertex_colors)
        glb_vertex_colors[:, :3] = np.clip(
            np.rint(linear * 255.0),
            0.0,
            255.0,
        ).astype(np.uint8)
        glb_vertex_colors[:, 3] = np.uint8(255)
        surface.visual = ColorVisuals(
            mesh=surface,
            vertex_colors=glb_vertex_colors,
        )
    scene = trimesh.Scene()
    scene.add_geometry(
        surface,
        node_name="GVLS_Surface",
        geom_name="GVLS_Surface",
    )
    glb_payload = export_glb(
        scene,
        include_normals=True,
        tree_postprocessor=_scene_postprocessor(
            light,
            material if glb_vertex_colors is not None else None,
        ),
    )
    if not isinstance(ply_payload, bytes) or not isinstance(glb_payload, bytes):
        raise TopologyError("mesh exporter did not return binary payloads")

    try:
        reloaded_ply = trimesh.load(
            io.BytesIO(ply_payload),
            file_type="ply",
            force="mesh",
            process=False,
        )
        reloaded_glb = trimesh.load(
            io.BytesIO(glb_payload),
            file_type="glb",
            force="scene",
            process=False,
        )
    except Exception as exc:
        raise TopologyError("exported PLY or GLB cannot be reloaded") from exc
    if not isinstance(reloaded_ply, trimesh.Trimesh) or not isinstance(
        reloaded_glb, trimesh.Scene
    ):
        raise TopologyError("exported PLY or GLB reloaded as an unexpected type")
    if not isinstance(reloaded_ply.visual, ColorVisuals):
        raise TopologyError("reloaded PLY does not contain vertex colors")
    if (
        int(reloaded_ply.vertices.shape[0]) != mesh.vertices.shape[0]
        or int(reloaded_ply.faces.shape[0]) != mesh.faces.shape[0]
        or len(reloaded_glb.geometry) != 1
    ):
        raise TopologyError("reloaded asset counts differ from the source mesh")
    reloaded_colors = np.asarray(reloaded_ply.visual.vertex_colors)
    if (
        reloaded_colors.shape != (mesh.vertices.shape[0], 4)
        or not np.array_equal(reloaded_colors, ply_vertex_colors)
    ):
        raise TopologyError("reloaded PLY does not preserve vertex colors")
    glb_geometry = next(iter(reloaded_glb.geometry.values()))
    if (
        int(glb_geometry.vertices.shape[0]) != mesh.vertices.shape[0]
        or int(glb_geometry.faces.shape[0]) != mesh.faces.shape[0]
    ):
        raise TopologyError("reloaded GLB counts differ from the source mesh")
    _validate_glb_scene(glb_payload, material, light, glb_vertex_colors)
    ply_color_sha256 = hashlib.sha256(
        ply_vertex_colors.tobytes(order="C")
    ).hexdigest()
    glb_color_sha256 = (
        hashlib.sha256(glb_vertex_colors.tobytes(order="C")).hexdigest()
        if glb_vertex_colors is not None
        else None
    )
    return (
        ply_payload,
        glb_payload,
        ply_color_sha256,
        glb_color_sha256,
        vertex_color_mode,
    )


def export_mesh_assets(
    mesh: MeshData,
    bounds: NDArray[np.float32],
    output_dir: Path | str,
    *,
    stem: str,
    material: GGXMaterial,
    light: DirectionalLight,
    vertex_colors_linear: NDArray[np.float32] | None = None,
) -> MeshExportReport:
    """Validate and atomically publish one PLY/GLB pair after in-memory round-trip."""

    if (
        not isinstance(stem, str)
        or _ASSET_STEM.fullmatch(stem) is None
        or stem in {".", ".."}
    ):
        raise ContractError("asset stem contains unsafe characters")
    topology = validate_mesh(mesh, bounds)
    (
        ply_payload,
        glb_payload,
        ply_color_sha256,
        glb_color_sha256,
        vertex_color_mode,
    ) = _export_payloads(mesh, material, light, vertex_colors_linear)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    ply_path = directory / f"{stem}.ply"
    glb_path = directory / f"{stem}.glb"
    token = f"{os.getpid()}.{uuid.uuid4().hex}"
    temporary_ply = directory / f".{ply_path.name}.{token}.tmp"
    temporary_glb = directory / f".{glb_path.name}.{token}.tmp"
    try:
        write_bytes_fsync(temporary_ply, ply_payload)
        write_bytes_fsync(temporary_glb, glb_payload)
        os.replace(temporary_ply, ply_path)
        os.replace(temporary_glb, glb_path)
    except Exception:
        temporary_ply.unlink(missing_ok=True)
        temporary_glb.unlink(missing_ok=True)
        raise
    return MeshExportReport(
        ply_path=str(ply_path.resolve()),
        glb_path=str(glb_path.resolve()),
        ply_sha256=sha256_file(ply_path),
        glb_sha256=sha256_file(glb_path),
        vertex_color_mode=vertex_color_mode,
        ply_vertex_color_sha256=ply_color_sha256,
        glb_vertex_color_sha256=glb_color_sha256,
        topology=topology,
    )


def export_report_dict(report: MeshExportReport) -> dict[str, Any]:
    """Return a canonical JSON-compatible report without path or NumPy objects."""

    value = asdict(report)
    if not isinstance(value, dict):  # defensive: asdict is fixed by the dataclass
        raise RuntimeError("mesh export report could not be converted")
    return value
