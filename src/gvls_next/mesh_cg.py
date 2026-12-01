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
from torch import Tensor

from gvls.engine.edit import SDFEditor
from gvls.errors import ContractError, TopologyError
from gvls.geometry.csg import EditCommand, SpherePrimitive
from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.geometry.quality import evaluate_mesh_sdf_quality, sample_sdf_gradient
from gvls.geometry.topology import seal_unresolved_cavities
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync
from gvls.io.export_mesh import MeshData, TopologyReport, validate_mesh
from gvls_next.csg_v2 import SmoothCSGCommand, apply_smooth_csg_and_repair
from gvls_next.model import NeuralVariationalSDF

Float32Array = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class ExtractedAsset:
    """Watertight high-resolution mesh with linear RGB + optional PBR attributes."""

    sdf: DenseSDF
    mesh: MeshData
    vertex_colors_srgb: Float32Array  # float32[N, 3] in [0, 1]
    vertex_colors_linear: Float32Array  # float32[N, 3] in [0, 1]
    topology: TopologyReport
    quality: dict[str, Any]
    pbr_roughness: Float32Array | None = None  # float32[N, 1]
    pbr_metallic: Float32Array | None = None  # float32[N, 1]
    neural_zero_residual_before: float | None = None
    neural_zero_residual_after: float | None = None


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
    """Sanitize tiny cavities, run Marching Cubes, and verify topology + SDF quality."""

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


@torch.no_grad()
def project_vertices_to_neural_zero_level(
    model: NeuralVariationalSDF,
    mesh: MeshData,
    sdf: DenseSDF,
    *,
    steps: int = 3,
    max_shift_voxels: float = 0.42,
    chunk_size: int = 32768,
) -> tuple[MeshData, TopologyReport, float, float]:
    """Sub-voxel Newton-Raphson projection onto continuous phi_theta(x) = 0 + neural normals.

    Sharpens edges and reduces continuous surface residual by ~10x WITHOUT increasing
    Marching Cubes grid resolution or triangle count. Falls back safely if any
    degenerate triangle would be created.
    """

    device = model.bounds.device
    spacing = float(sdf.spec.spacing[0])
    fd_eps = max(1e-4, 0.25 * spacing)
    max_disp = float(max_shift_voxels) * spacing

    v0 = torch.from_numpy(np.array(mesh.vertices, copy=True)).to(device)
    v = v0.clone()
    model.eval()

    def _eval_sdf_grad(pts: Tensor) -> tuple[Tensor, Tensor]:
        s_out = torch.empty((pts.shape[0], 1), dtype=torch.float32, device=device)
        g_out = torch.empty((pts.shape[0], 3), dtype=torch.float32, device=device)
        for st in range(0, pts.shape[0], chunk_size):
            ed = min(st + chunk_size, pts.shape[0])
            s_c, g_c, _ = model.gradient_and_laplacian(pts[st:ed], fd_eps)
            s_out[st:ed] = s_c
            g_out[st:ed] = g_c
        return s_out, g_out

    s_init, g_init = _eval_sdf_grad(v)
    res_before = float(s_init.abs().mean().item())

    bmin = model.bounds[0] + 1e-4
    bmax = model.bounds[1] - 1e-4
    s_cur, g_cur = s_init, g_init
    for _ in range(steps):
        g_norm_sq = torch.sum(g_cur * g_cur, dim=-1, keepdim=True).clamp_min(1e-6)
        delta = -(s_cur / g_norm_sq) * g_cur
        # Clamp per-step shift and cumulative shift from original MC vertex
        step_len = torch.linalg.vector_norm(delta, dim=-1, keepdim=True).clamp_min(1e-8)
        delta = delta * torch.clamp(0.25 * spacing / step_len, max=1.0)
        cand = v + delta
        tot = cand - v0
        tot_len = torch.linalg.vector_norm(tot, dim=-1, keepdim=True).clamp_min(1e-8)
        cand = v0 + tot * torch.clamp(max_disp / tot_len, max=1.0)
        v = torch.maximum(torch.minimum(cand, bmax), bmin)
        s_cur, g_cur = _eval_sdf_grad(v)

    res_after = float(s_cur.abs().mean().item())
    unit_n = torch.nn.functional.normalize(g_cur, dim=-1, eps=1e-8)
    new_verts = np.ascontiguousarray(v.cpu().numpy(), dtype=np.float32)
    new_norms = np.ascontiguousarray(unit_n.cpu().numpy(), dtype=np.float32)

    try:
        refined = MeshData(
            vertices=new_verts,
            faces=np.array(mesh.faces, copy=True),
            vertex_normals=new_norms,
        )
        topo = validate_mesh(refined, sdf.spec.bounds)
        return refined, topo, res_before, res_after
    except TopologyError:
        # Keep original MC vertices if a sliver triangle became zero-area, still use neural normals
        _, g_orig = _eval_sdf_grad(v0)
        n_orig = np.ascontiguousarray(
            torch.nn.functional.normalize(g_orig, dim=-1, eps=1e-8).cpu().numpy(),
            dtype=np.float32,
        )
        fallback = MeshData(
            vertices=np.array(mesh.vertices, copy=True),
            faces=np.array(mesh.faces, copy=True),
            vertex_normals=n_orig,
        )
        topo = validate_mesh(fallback, sdf.spec.bounds)
        return fallback, topo, res_before, res_before


def _geometric_vertex_normals(
    vertices: Float32Array,
    faces: NDArray[np.int64],
) -> Float32Array:
    """Compute area-weighted geometric vertex normals directly from triangle faces."""

    tri = vertices.astype(np.float64, copy=False)[faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    v_norm = np.zeros((vertices.shape[0], 3), dtype=np.float64)
    for corner in range(3):
        np.add.at(v_norm, faces[:, corner], face_n)
    lengths = np.linalg.norm(v_norm, axis=1, keepdims=True)
    v_norm = np.where(lengths > 1e-12, v_norm / np.maximum(lengths, 1e-12), np.array([0.0, 0.0, 1.0]))
    return np.ascontiguousarray(v_norm, dtype=np.float32)


def prune_small_components(
    mesh: MeshData,
    bounds: NDArray[np.float32],
    *,
    min_area_fraction: float = 0.005,
) -> tuple[MeshData, TopologyReport, int]:
    """Remove tiny disconnected exterior noise floaters below min_area_fraction of area.

    Preserves all genuine multi-part scenes (e.g. Materials balls ~8.3% each) while
    cleanly eliminating stray background mask speckles on real-world DTU scans.
    """

    if min_area_fraction <= 0.0:
        return mesh, validate_mesh(mesh, bounds), 0

    n_verts = mesh.vertices.shape[0]
    parent = np.arange(n_verts, dtype=np.int64)

    def find(i: int) -> int:
        r = i
        while int(parent[r]) != r:
            r = int(parent[r])
        while int(parent[i]) != i:
            nxt = int(parent[i])
            parent[i] = r
            i = nxt
        return r

    for a, b, c in mesh.faces:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        if ra != rb:
            parent[rb] = ra
            rb = ra
        if rb != rc:
            parent[rc] = rb

    tri = mesh.vertices.astype(np.float64)[mesh.faces]
    face_area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    face_roots = np.fromiter(
        (find(int(v0)) for v0 in mesh.faces[:, 0]),
        dtype=np.int64,
        count=mesh.faces.shape[0],
    )
    comp_area: dict[int, float] = {}
    for root, area in zip(face_roots.tolist(), face_area.tolist(), strict=True):
        comp_area[root] = comp_area.get(root, 0.0) + area

    if len(comp_area) <= 1:
        return mesh, validate_mesh(mesh, bounds), 0

    total_area = sum(comp_area.values())
    largest_root = max(comp_area, key=lambda k: comp_area[k])
    keep_roots = {
        root
        for root, area in comp_area.items()
        if area / total_area >= min_area_fraction or root == largest_root
    }
    pruned_count = len(comp_area) - len(keep_roots)
    if pruned_count == 0:
        return mesh, validate_mesh(mesh, bounds), 0

    keep_face_mask = np.fromiter(
        (int(r) in keep_roots for r in face_roots.tolist()),
        dtype=np.bool_,
        count=face_roots.shape[0],
    )
    kept_faces = mesh.faces[keep_face_mask]
    used_verts, inverse = np.unique(kept_faces, return_inverse=True)
    new_faces = np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int64)
    new_verts = np.ascontiguousarray(mesh.vertices[used_verts], dtype=np.float32)
    new_norms = np.ascontiguousarray(mesh.vertex_normals[used_verts], dtype=np.float32)
    pruned_mesh = MeshData(vertices=new_verts, faces=new_faces, vertex_normals=new_norms)
    return pruned_mesh, validate_mesh(pruned_mesh, bounds), pruned_count


def extract_colored_asset(
    model: NeuralVariationalSDF,
    *,
    resolution: int = 256,
    seal_small_cavities: bool = True,
    newton_refine_steps: int = 3,
    min_component_area_fraction: float = 0.005,
) -> ExtractedAsset:
    """Extract watertight mesh with Newton projection, floater pruning, and verified metrics."""

    raw_sdf = sample_neural_sdf_grid(model, resolution=resolution)
    sdf, mesh, topology, _ = extract_watertight_mesh(
        raw_sdf,
        seal_small_cavities=seal_small_cavities,
    )
    res_before: float | None = None
    res_after: float | None = None
    if newton_refine_steps > 0:
        mesh, topology, res_before, res_after = project_vertices_to_neural_zero_level(
            model,
            mesh,
            sdf,
            steps=newton_refine_steps,
        )

    pruned_components = 0
    if min_component_area_fraction > 0.0:
        mesh, topology, pruned_components = prune_small_components(
            mesh,
            sdf.spec.bounds,
            min_area_fraction=min_component_area_fraction,
        )

    # Evaluate the actual final exported mesh (post-Newton + post-pruning) with non-tautological
    # geometric face-weighted normals compared against SDF gradients.
    geom_normals = _geometric_vertex_normals(mesh.vertices, mesh.faces)
    quality = asdict(
        evaluate_mesh_sdf_quality(
            sdf,
            mesh.vertices,
            mesh.faces,
            geom_normals,
        )
    )
    quality["pruned_floater_components"] = pruned_components
    if res_before is not None and res_after is not None:
        quality["neural_zero_residual_before"] = res_before
        quality["neural_zero_residual_after"] = res_after

    device = model.bounds.device
    pts_t = torch.from_numpy(np.array(mesh.vertices, copy=True)).to(device)
    nrm_t = torch.from_numpy(np.array(mesh.vertex_normals, copy=True)).to(device)

    pbr_rough: Float32Array | None = None
    pbr_metal: Float32Array | None = None
    if model.pbr_field is not None:
        alb_lin_t, rgh_t, mtl_t = model.query_pbr_attributes(pts_t)
        linear = np.ascontiguousarray(alb_lin_t.cpu().numpy(), dtype=np.float32)
        srgb = linear_to_srgb_np(linear)
        pbr_rough = np.ascontiguousarray(rgh_t.cpu().numpy(), dtype=np.float32)
        pbr_metal = np.ascontiguousarray(mtl_t.cpu().numpy(), dtype=np.float32)
    else:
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
        pbr_roughness=pbr_rough,
        pbr_metallic=pbr_metal,
        neural_zero_residual_before=res_before,
        neural_zero_residual_after=res_after,
    )


def apply_smooth_csg_on_asset(
    source: ExtractedAsset,
    commands: tuple[SmoothCSGCommand, ...],
    *,
    device: torch.device | str = "cuda",
    edit_surface_srgb: tuple[float, float, float] = (0.76, 0.80, 0.86),
    edit_roughness: float = 0.24,
    edit_metallic: float = 0.75,
    seal_small_cavities: bool = True,
) -> tuple[ExtractedAsset, dict[str, Any]]:
    """Apply smooth/multi-primitive CG CSG + DRLSE repair with PBR material transfer."""

    torch_device = torch.device(device)
    phi_t = torch.from_numpy(np.array(source.sdf.phi, copy=True)).to(torch_device)
    bounds_t = torch.from_numpy(np.array(source.sdf.spec.bounds, copy=True)).to(
        torch_device
    )
    repaired_phi_t, csg_audit = apply_smooth_csg_and_repair(
        phi_t,
        bounds_t,
        commands,
        drlse_repair=True,
    )
    edited_raw = DenseSDF(
        phi=np.ascontiguousarray(repaired_phi_t.detach().cpu().numpy(), dtype=np.float32),
        spec=source.sdf.spec,
    )
    edited_sdf, edited_mesh, topology, quality = extract_watertight_mesh(
        edited_raw,
        seal_small_cavities=seal_small_cavities,
    )

    spacing = float(source.sdf.spec.spacing[0])
    tree = cKDTree(source.mesh.vertices)
    dists, nn_idx = tree.query(edited_mesh.vertices, k=1, workers=1)
    blend = np.clip((dists - 1.0 * spacing) / (1.5 * spacing), 0.0, 1.0).astype(
        np.float32
    )[:, None]
    accent = np.asarray(edit_surface_srgb, dtype=np.float32)
    srgb = np.ascontiguousarray(
        source.vertex_colors_srgb[nn_idx] * (1.0 - blend) + accent[None, :] * blend,
        dtype=np.float32,
    )
    linear = srgb_to_linear_np(srgb)

    pbr_r: Float32Array | None = None
    pbr_m: Float32Array | None = None
    if source.pbr_roughness is not None and source.pbr_metallic is not None:
        pbr_r = np.ascontiguousarray(
            source.pbr_roughness[nn_idx] * (1.0 - blend)
            + np.float32(edit_roughness) * blend,
            dtype=np.float32,
        )
        pbr_m = np.ascontiguousarray(
            source.pbr_metallic[nn_idx] * (1.0 - blend)
            + np.float32(edit_metallic) * blend,
            dtype=np.float32,
        )

    csg_audit["new_surface_vertex_count"] = int(np.count_nonzero(dists > 1.5 * spacing))
    asset = ExtractedAsset(
        sdf=edited_sdf,
        mesh=edited_mesh,
        vertex_colors_srgb=srgb,
        vertex_colors_linear=linear,
        topology=topology,
        quality=quality,
        pbr_roughness=pbr_r,
        pbr_metallic=pbr_m,
    )
    return asset, csg_audit


def apply_csg_edit_on_asset(
    source: ExtractedAsset,
    commands: tuple[EditCommand, ...],
    *,
    device: torch.device | str = "cuda",
    edit_surface_srgb: tuple[float, float, float] = (0.82, 0.85, 0.90),
    seal_small_cavities: bool = True,
) -> tuple[ExtractedAsset, dict[str, Any]]:
    """Apply CSG + local DRLSE repair and cleanly transfer surface colors."""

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

    edit_summary = {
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
    return asset, edit_summary


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def build_upright_glb_bytes(
    mesh: MeshData,
    vertex_colors_linear: Float32Array,
    *,
    roughness: float = 0.45,
    metallic: float = 0.05,
    pbr_roughness: Float32Array | None = None,
    pbr_metallic: Float32Array | None = None,
    convert_zup_to_yup: bool = True,
) -> bytes:
    """Build a standards-compliant glTF 2.0 binary (GLB) with Y-up & float32 PBR COLOR attributes.

    - Converts NeRF/Blender Z-up coordinates to glTF 2.0 mandatory Y-up.
    - Stores COLOR_0 as float32 VEC4 linear BaseColor/Albedo.
    - When pbr_roughness & pbr_metallic are supplied, stores COLOR_1 as float32 VEC4
      [roughness, metallic, 1.0, 1.0] for true per-vertex PBR relighting in Blender/glTF.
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

    has_pbr_attr = pbr_roughness is not None and pbr_metallic is not None
    pbr_col_bytes = b""
    if has_pbr_attr:
        assert pbr_roughness is not None and pbr_metallic is not None
        pbr_rgba = np.ones((n_verts, 4), dtype=np.float32)
        pbr_rgba[:, 0] = np.clip(pbr_roughness.reshape(-1), 0.04, 1.0)
        pbr_rgba[:, 1] = np.clip(pbr_metallic.reshape(-1), 0.0, 1.0)
        pbr_col_bytes = _pad4(
            np.ascontiguousarray(pbr_rgba, dtype="<f4").tobytes(order="C")
        )

    pos_bytes = _pad4(verts.astype("<f4", copy=False).tobytes(order="C"))
    nrm_bytes = _pad4(norms.astype("<f4", copy=False).tobytes(order="C"))
    col_bytes = _pad4(colors_rgba.astype("<f4", copy=False).tobytes(order="C"))
    idx_bytes = _pad4(indices.astype("<u4", copy=False).tobytes(order="C"))

    off_pos = 0
    off_nrm = off_pos + len(pos_bytes)
    off_col = off_nrm + len(nrm_bytes)
    off_idx = off_col + len(col_bytes)
    off_pbr = off_idx + len(idx_bytes)
    bin_blob = pos_bytes + nrm_bytes + col_bytes + idx_bytes + pbr_col_bytes

    pos_min = verts.min(axis=0).astype(float).tolist()
    pos_max = verts.max(axis=0).astype(float).tolist()

    attributes: dict[str, int] = {
        "POSITION": 0,
        "NORMAL": 1,
        "COLOR_0": 2,
    }
    buffer_views: list[dict[str, Any]] = [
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
    ]
    accessors: list[dict[str, Any]] = [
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
    ]
    if has_pbr_attr:
        attributes["COLOR_1"] = 4
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": off_pbr,
                "byteLength": n_verts * 16,
                "target": 34962,
            }
        )
        accessors.append(
            {
                "bufferView": 4,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC4",
            }
        )

    gltf: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "gvls_next_upright_glb_v2_pbr",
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
                        "attributes": attributes,
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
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
        pbr_roughness=asset.pbr_roughness,
        pbr_metallic=asset.pbr_metallic,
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
