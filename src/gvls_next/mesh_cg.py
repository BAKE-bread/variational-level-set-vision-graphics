"""High-resolution mesh extraction, CSG+DRLSE editing, appearance, and upright GLB export."""

from __future__ import annotations

import json
import os
import struct
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial import cKDTree  # type: ignore[import-untyped]
from skimage.measure import marching_cubes  # type: ignore[import-untyped]

from gvls.engine.edit import SDFEditor
from gvls.errors import ContractError, TopologyError
from gvls.geometry.csg import EditCommand, SpherePrimitive
from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.geometry.quality import evaluate_mesh_sdf_quality, sample_sdf_gradient
from gvls.geometry.topology import seal_unresolved_cavities
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync
from gvls.io.export_mesh import MeshData, TopologyReport, validate_mesh
from gvls_next.model import NeuralVariationalSDF

Float32Array = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class ExtractedAsset:
    """Watertight high-resolution mesh with linear RGB appearance and full audit."""

    sdf: DenseSDF
    mesh: MeshData
    vertex_colors_srgb: Float32Array  # float32[N, 3] in [0, 1]
    vertex_colors_linear: Float32Array  # float32[N, 3] in [0, 1]
    topology: TopologyReport
    quality: dict[str, Any]


def srgb_to_linear_np(srgb: Float32Array) -> Float32Array:
    s = np.clip(srgb.astype(np.float32, copy=False), 0.0, 1.0)
    lin = np.where(s <= 0.04045, s / 12.92, np.power((s + 0.055) / 1.055, 2.4))
    return np.ascontiguousarray(np.clip(lin, 0.0, 1.0), dtype=np.float32)


def linear_to_srgb_np(linear: Float32Array) -> Float32Array:
    lin = np.clip(linear.astype(np.float32, copy=False), 0.0, 1.0)
    s = np.where(
        lin <= 0.0031308,
        12.92 * lin,
        1.055 * np.power(lin, 1.0 / 2.4) - 0.055,
    )
    return np.ascontiguousarray(np.clip(s, 0.0, 1.0), dtype=np.float32)


def zup_to_yup(vectors: Float32Array) -> Float32Array:
    """Right-handed -90 deg X rotation converting Z-up (NeRF/Blender) to glTF Y-up."""

    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ContractError("vectors must have shape [N, 3]")
    out = np.empty_like(vectors, dtype=np.float32)
    out[:, 0] = vectors[:, 0]
    out[:, 1] = vectors[:, 2]
    out[:, 2] = -vectors[:, 1]
    return np.ascontiguousarray(out, dtype=np.float32)


@torch.no_grad()
def sample_neural_sdf_grid(
    model: NeuralVariationalSDF,
    resolution: int = 256,
    *,
    chunk_size: int = 262144,
    enforce_boundary_margin: bool = True,
) -> DenseSDF:
    """Evaluate a trained NeuralVariationalSDF onto a cubic DenseSDF grid."""

    if not 32 <= resolution <= 512:
        raise ContractError("grid resolution must lie in [32, 512]")
    device = model.bounds.device
    bmin = model.bounds[0].detach().cpu().numpy().astype(np.float32)
    bmax = model.bounds[1].detach().cpu().numpy().astype(np.float32)
    axes = [
        torch.linspace(float(bmin[a]), float(bmax[a]), resolution, device=device)
        for a in range(3)
    ]
    zz, yy, xx = torch.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    pts = torch.stack((xx, yy, zz), dim=-1).reshape(-1, 3)

    total = pts.shape[0]
    sdf_flat = torch.empty(total, dtype=torch.float32, device=device)
    model.eval()
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        sdf_flat[start:stop] = model.forward_sdf(pts[start:stop])[:, 0]

    volume = sdf_flat.reshape(resolution, resolution, resolution).cpu().numpy()
    spacing = float((bmax[0] - bmin[0]) / (resolution - 1))
    if enforce_boundary_margin:
        margin = np.float32(2.0 * spacing)
        volume[0, :, :] = np.maximum(volume[0, :, :], margin)
        volume[-1, :, :] = np.maximum(volume[-1, :, :], margin)
        volume[:, 0, :] = np.maximum(volume[:, 0, :], margin)
        volume[:, -1, :] = np.maximum(volume[:, -1, :], margin)
        volume[:, :, 0] = np.maximum(volume[:, :, 0], margin)
        volume[:, :, -1] = np.maximum(volume[:, :, -1], margin)

    phi = np.ascontiguousarray(volume[None, None], dtype=np.float32)
    bounds_np = np.ascontiguousarray(np.stack((bmin, bmax), axis=0), dtype=np.float32)
    return DenseSDF(phi=phi, spec=GridSpec(resolution=resolution, bounds=bounds_np))


def extract_watertight_mesh(
    sdf: DenseSDF,
    *,
    seal_small_cavities: bool = True,
) -> tuple[DenseSDF, MeshData, TopologyReport, dict[str, Any]]:
    """Sanitize tiny cavities, run Marching Cubes, and audit topology + SDF quality."""

    working_sdf = sdf
    if seal_small_cavities:
        sanitized, _ = seal_unresolved_cavities(sdf)
        working_sdf = sanitized

    volume = working_sdf.phi[0, 0].copy()
    spacing_xyz = working_sdf.spec.spacing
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
        raise TopologyError("Marching Cubes could not extract the zero level set") from exc

    vertices_xyz = vertices_zyx[:, [2, 1, 0]].astype(np.float32, copy=False)
    vertices_xyz += working_sdf.spec.bounds[0]
    vertices = np.ascontiguousarray(vertices_xyz, dtype=np.float32)
    triangles = np.ascontiguousarray(faces, dtype=np.int64)

    # Ensure strictly positive signed volume (outward winding)
    tri_pts = vertices.astype(np.float64)[triangles]
    signed_vol = float(
        np.einsum(
            "ij,ij->i",
            tri_pts[:, 0],
            np.cross(tri_pts[:, 1], tri_pts[:, 2]),
            optimize=True,
        ).sum()
        / 6.0
    )
    if signed_vol < 0.0:
        triangles = np.ascontiguousarray(triangles[:, [0, 2, 1]], dtype=np.int64)

    normals = sample_sdf_gradient(working_sdf, vertices, normalize=True)
    mesh = MeshData(vertices=vertices, faces=triangles, vertex_normals=normals)
    topology = validate_mesh(mesh, working_sdf.spec.bounds)
    quality = evaluate_mesh_sdf_quality(
        working_sdf,
        mesh.vertices,
        mesh.faces,
        mesh.vertex_normals,
    )
    return working_sdf, mesh, topology, asdict(quality)


def extract_colored_asset(
    model: NeuralVariationalSDF,
    *,
    resolution: int = 256,
    seal_small_cavities: bool = True,
) -> ExtractedAsset:
    """Extract high-resolution watertight mesh + canonical neural surface appearance."""

    raw_sdf = sample_neural_sdf_grid(model, resolution=resolution)
    sdf, mesh, topology, quality = extract_watertight_mesh(
        raw_sdf,
        seal_small_cavities=seal_small_cavities,
    )
    device = model.bounds.device
    pts_t = torch.from_numpy(np.array(mesh.vertices, copy=True)).to(device)
    nrm_t = torch.from_numpy(np.array(mesh.vertex_normals, copy=True)).to(device)
    srgb_t = model.query_canonical_albedo(pts_t, nrm_t)
    srgb = np.ascontiguousarray(srgb_t.cpu().numpy(), dtype=np.float32)
    linear = srgb_to_linear_np(srgb)
    return ExtractedAsset(
        sdf=sdf,
        mesh=mesh,
        vertex_colors_srgb=srgb,
        vertex_colors_linear=linear,
        topology=topology,
        quality=quality,
    )


def apply_csg_edit_on_asset(
    source: ExtractedAsset,
    commands: tuple[EditCommand, ...],
    *,
    device: torch.device | str = "cuda",
    edit_surface_srgb: tuple[float, float, float] = (0.82, 0.85, 0.90),
    seal_small_cavities: bool = True,
) -> tuple[ExtractedAsset, dict[str, Any]]:
    """Apply audited CSG + local DRLSE repair and cleanly transfer surface colors."""

    torch_device = torch.device(device)
    phi_t = torch.from_numpy(np.array(source.sdf.phi, copy=True)).to(torch_device)
    bounds_t = torch.from_numpy(np.array(source.sdf.spec.bounds, copy=True)).to(
        torch_device
    )
    editor = SDFEditor()
    edit_result = editor.apply(phi_t, bounds_t, commands)

    edited_phi = np.ascontiguousarray(
        edit_result.phi.detach().cpu().numpy(),
        dtype=np.float32,
    )
    edited_raw = DenseSDF(phi=edited_phi, spec=source.sdf.spec)
    edited_sdf, edited_mesh, topology, quality = extract_watertight_mesh(
        edited_raw,
        seal_small_cavities=seal_small_cavities,
    )

    # Transfer original vertex colors where surface matches source; apply clean
    # machined accent color on newly created CSG surfaces
    spacing = float(source.sdf.spec.spacing[0])
    tree = cKDTree(source.mesh.vertices)
    dists, nn_idx = tree.query(edited_mesh.vertices, k=1, workers=1)
    is_new_surface = dists > (1.5 * spacing)

    srgb = source.vertex_colors_srgb[nn_idx].copy()
    accent = np.asarray(edit_surface_srgb, dtype=np.float32)
    # Smooth blend over a narrow 1-voxel seam for crisp yet artifact-free transition
    blend = np.clip((dists - 1.0 * spacing) / (1.5 * spacing), 0.0, 1.0).astype(
        np.float32
    )[:, None]
    srgb = np.ascontiguousarray(
        srgb * (1.0 - blend) + accent[None, :] * blend,
        dtype=np.float32,
    )
    linear = srgb_to_linear_np(srgb)

    audit = {
        "commands": [asdict(rec) for rec in edit_result.command_audit],
        "repair": asdict(edit_result.repair_audit),
        "new_surface_vertex_count": int(np.count_nonzero(is_new_surface)),
        "new_surface_vertex_fraction": float(np.mean(is_new_surface)),
        "pre_repair_sha256": edit_result.pre_repair_sha256,
        "post_repair_sha256": edit_result.post_repair_sha256,
    }
    asset = ExtractedAsset(
        sdf=edited_sdf,
        mesh=edited_mesh,
        vertex_colors_srgb=srgb,
        vertex_colors_linear=linear,
        topology=topology,
        quality=quality,
    )
    return asset, audit


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def build_upright_glb_bytes(
    mesh: MeshData,
    vertex_colors_linear: Float32Array,
    *,
    roughness: float = 0.45,
    metallic: float = 0.05,
    convert_zup_to_yup: bool = True,
) -> bytes:
    """Build a standards-compliant glTF 2.0 binary (GLB) with Y-up & float32 COLOR_0.

    - Converts NeRF/Blender Z-up coordinates to glTF 2.0 mandatory Y-up so assets
      stand upright in Blender, Three.js, Windows 3D Viewer, and all glTF viewers.
    - Stores COLOR_0 as full-precision float32 VEC4 linear RGB (no 8-bit dark banding).
    """

    verts = zup_to_yup(mesh.vertices) if convert_zup_to_yup else np.ascontiguousarray(
        mesh.vertices, dtype=np.float32
    )
    norms = zup_to_yup(mesh.vertex_normals) if convert_zup_to_yup else np.ascontiguousarray(
        mesh.vertex_normals, dtype=np.float32
    )
    indices = np.ascontiguousarray(mesh.faces.reshape(-1), dtype=np.uint32)
    n_verts = verts.shape[0]
    n_indices = indices.shape[0]

    colors_rgba = np.ones((n_verts, 4), dtype=np.float32)
    colors_rgba[:, :3] = np.clip(vertex_colors_linear, 0.0, 1.0)
    colors_rgba = np.ascontiguousarray(colors_rgba, dtype=np.float32)

    pos_bytes = _pad4(verts.astype("<f4", copy=False).tobytes(order="C"))
    nrm_bytes = _pad4(norms.astype("<f4", copy=False).tobytes(order="C"))
    col_bytes = _pad4(colors_rgba.astype("<f4", copy=False).tobytes(order="C"))
    idx_bytes = _pad4(indices.astype("<u4", copy=False).tobytes(order="C"))

    off_pos = 0
    off_nrm = off_pos + len(pos_bytes)
    off_col = off_nrm + len(nrm_bytes)
    off_idx = off_col + len(col_bytes)
    bin_blob = pos_bytes + nrm_bytes + col_bytes + idx_bytes

    pos_min = verts.min(axis=0).astype(float).tolist()
    pos_max = verts.max(axis=0).astype(float).tolist()

    gltf: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "gvls_next_upright_glb_v1",
        },
        "scene": 0,
        "scenes": [{"name": "GVLS_Scene", "nodes": [0]}],
        "nodes": [{"name": "GVLS_Surface", "mesh": 0}],
        "materials": [
            {
                "name": "GVLS_Material",
                "doubleSided": False,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": float(metallic),
                    "roughnessFactor": float(roughness),
                },
            }
        ],
        "meshes": [
            {
                "name": "GVLS_Surface",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "COLOR_0": 2,
                        },
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": off_pos,
                "byteLength": n_verts * 12,
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": off_nrm,
                "byteLength": n_verts * 12,
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": off_col,
                "byteLength": n_verts * 16,
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": off_idx,
                "byteLength": n_indices * 4,
                "target": 34963,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC4",
            },
            {
                "bufferView": 3,
                "componentType": 5125,
                "count": n_indices,
                "type": "SCALAR",
                "min": [0],
                "max": [n_verts - 1],
            },
        ],
    }

    json_bytes = _pad4(
        json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8"),
        pad_byte=b" ",
    )
    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_length)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    return header + json_chunk + bin_chunk


def build_ply_bytes(
    mesh: MeshData,
    vertex_colors_srgb: Float32Array,
) -> bytes:
    """Build binary little-endian PLY with world Z-up coordinates, normals, and sRGB."""

    import trimesh
    from trimesh.exchange.ply import export_ply
    from trimesh.visual.color import ColorVisuals

    surface = trimesh.Trimesh(
        vertices=np.array(mesh.vertices, copy=True),
        faces=np.array(mesh.faces, copy=True),
        vertex_normals=np.array(mesh.vertex_normals, copy=True),
        process=False,
        validate=False,
    )
    rgba_u8 = np.empty((mesh.vertices.shape[0], 4), dtype=np.uint8)
    rgba_u8[:, :3] = np.clip(np.rint(vertex_colors_srgb * 255.0), 0.0, 255.0).astype(
        np.uint8
    )
    rgba_u8[:, 3] = np.uint8(255)
    surface.visual = ColorVisuals(mesh=surface, vertex_colors=rgba_u8)
    payload = export_ply(
        surface,
        encoding="binary_little_endian",
        vertex_normal=True,
    )
    if not isinstance(payload, bytes):
        raise TopologyError("PLY exporter did not return bytes")
    return payload


def export_asset_bundle(
    asset: ExtractedAsset,
    output_dir: Path | str,
    *,
    stem: str,
    roughness: float = 0.45,
    metallic: float = 0.05,
    extra_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write upright GLB, Z-up PLY, and JSON geometry/topology report."""

    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    glb_bytes = build_upright_glb_bytes(
        asset.mesh,
        asset.vertex_colors_linear,
        roughness=roughness,
        metallic=metallic,
        convert_zup_to_yup=True,
    )
    ply_bytes = build_ply_bytes(asset.mesh, asset.vertex_colors_srgb)

    glb_path = directory / f"{stem}.glb"
    ply_path = directory / f"{stem}.ply"
    token = f"{os.getpid()}.{uuid.uuid4().hex}"
    tmp_glb = directory / f".{glb_path.name}.{token}.tmp"
    tmp_ply = directory / f".{ply_path.name}.{token}.tmp"
    write_bytes_fsync(tmp_glb, glb_bytes)
    write_bytes_fsync(tmp_ply, ply_bytes)
    os.replace(tmp_glb, glb_path)
    os.replace(tmp_ply, ply_path)

    report: dict[str, Any] = {
        "schema_version": 2,
        "stem": stem,
        "glb_path": str(glb_path),
        "ply_path": str(ply_path),
        "glb_sha256": sha256_file(glb_path),
        "ply_sha256": sha256_file(ply_path),
        "glb_coordinate_convention": "gltf_y_up_from_z_up",
        "glb_color_encoding": "linear_float32_vec4",
        "grid_resolution": asset.sdf.spec.resolution,
        "bounds": asset.sdf.spec.bounds.tolist(),
        "topology": asdict(asset.topology),
        "quality": asset.quality,
    }
    if extra_report:
        report.update(extra_report)
    write_bytes_fsync(
        directory / f"{stem}_report.json",
        canonical_json_bytes(report),
    )
    return report


def default_csg_commands_for_scene(
    scene_name: str,
    mesh: MeshData,
) -> tuple[EditCommand, ...]:
    """Build a well-placed, visually legible CSG edit anchored to the mesh geometry."""

    vmin = mesh.vertices.min(axis=0)
    vmax = mesh.vertices.max(axis=0)
    center = 0.5 * (vmin + vmax)
    extent = vmax - vmin
    scale = float(np.linalg.norm(extent))

    if scene_name == "lego":
        # Clean machined spherical dome + concentric stepped recess on the front baseplate
        # (well-anchored into the baseplate and clearly visible from the front-3/4 hero angle)
        px = float(center[0] + 0.0)
        py = float(vmin[1] + 0.22 * extent[1])
        pz = float(vmin[2] + 0.10 * extent[2])
        return (
            EditCommand(
                operation="union",
                primitive=SpherePrimitive(
                    center=(px, py, pz + 0.08),
                    radius=0.22,
                ),
            ),
            EditCommand(
                operation="difference",
                primitive=SpherePrimitive(
                    center=(px, py, pz + 0.24),
                    radius=0.14,
                ),
            ),
        )

    r_add = max(0.08, 0.09 * scale)
    r_sub = 0.65 * r_add
    cx, cy, cz = float(center[0]), float(center[1]), float(vmin[2] + 0.25 * extent[2])
    return (
        EditCommand(
            operation="union",
            primitive=SpherePrimitive(center=(cx, cy, cz), radius=r_add),
        ),
        EditCommand(
            operation="difference",
            primitive=SpherePrimitive(center=(cx, cy, cz + 0.7 * r_add), radius=r_sub),
        ),
    )


EditMode = Literal["default", "none"]
