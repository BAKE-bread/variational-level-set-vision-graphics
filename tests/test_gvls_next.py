"""Unit and integration tests for the gvls_next neural variational SDF pipeline."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from gvls.geometry.csg import EditCommand, SpherePrimitive
from gvls.io.export_mesh import MeshData
from gvls_next.csg_v2 import (
    CylinderPrimitive,
    SmoothCSGCommand,
    TorusPrimitive,
    apply_smooth_csg_and_repair,
)
from gvls_next.dtu_dataset import decompose_dtu_projection
from gvls_next.hash_grid import HashGridConfig, HashGridEncoder
from gvls_next.losses import VariationalLossWeights, compute_variational_loss
from gvls_next.mesh_cg import (
    apply_csg_edit_on_asset,
    apply_smooth_csg_on_asset,
    build_upright_glb_bytes,
    export_asset_bundle,
    extract_colored_asset,
    prune_small_components,
    zup_to_yup,
)
from gvls_next.model import NeuralSDFConfig, NeuralVariationalSDF, encode_sh_degree3
from gvls_next.occupancy import OccupancyGrid
from gvls_next.patch_ncc import compute_patch_ncc_loss, precompute_neighbor_views
from gvls_next.pbr_field import PBRFieldConfig, PBRMaterialAndLightingField
from gvls_next.renderer import NeuralNeuSRenderer
from gvls_next.trainer import load_neural_checkpoint, save_neural_checkpoint


def _small_config() -> NeuralSDFConfig:
    return NeuralSDFConfig(
        hash_grid=HashGridConfig(
            num_levels=4,
            min_resolution=8,
            max_resolution=32,
            features_per_level=2,
            log2_hashmap_size=12,
        ),
        sdf_hidden_dim=32,
        sdf_num_layers=2,
        geo_feature_dim=16,
        color_hidden_dim=32,
        color_num_layers=2,
        init_sphere_radius=0.5,
    )


def test_hash_grid_progressive_masking_and_gradients() -> None:
    cfg = HashGridConfig(
        num_levels=4,
        min_resolution=8,
        max_resolution=32,
        features_per_level=2,
        log2_hashmap_size=12,
    )
    enc = HashGridEncoder(cfg)
    pts = torch.rand(64, 3)

    enc.set_active_levels(2.0)
    out = enc(pts)
    assert out.shape == (64, 8)
    assert torch.allclose(out[:, 4:], torch.zeros_like(out[:, 4:]))

    enc.set_active_levels(4.0)
    out_full = enc(pts)
    loss = out_full.square().sum()
    loss.backward()
    assert enc.table.grad is not None
    assert float(enc.table.grad.abs().sum()) > 0.0


def test_neural_sdf_geometric_sphere_init_and_tetra_gradient() -> None:
    torch.manual_seed(42)
    bounds = torch.tensor([[-1.2, -1.2, -1.2], [1.2, 1.2, 1.2]], dtype=torch.float32)
    model = NeuralVariationalSDF(bounds, _small_config())
    pts = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, -1.1, 0.0]],
        dtype=torch.float32,
    )
    sdf, grad, lap = model.gradient_and_laplacian(pts, epsilon=0.01)
    assert sdf.shape == (3, 1)
    assert grad.shape == (3, 3)
    assert lap.shape == (3, 1)
    # Center must be negative_inside, outer radius 1.0 must be positive outside
    assert float(sdf[0, 0]) < -0.2
    assert float(sdf[1, 0]) > 0.1
    assert float(sdf[2, 0]) > 0.1
    # Spherical harmonic encoding produces 16 finite components
    sh = encode_sh_degree3(torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]))
    assert sh.shape == (2, 16)
    assert torch.isfinite(sh).all()


def test_renderer_loss_and_backward_step() -> None:
    bounds = torch.tensor([[-1.2, -1.2, -1.2], [1.2, 1.2, 1.2]], dtype=torch.float32)
    model = NeuralVariationalSDF(bounds, _small_config())
    occ = OccupancyGrid(bounds, resolution=24)
    renderer = NeuralNeuSRenderer(
        coarse_samples=16,
        importance_samples_1=8,
        importance_samples_2=8,
        base_fine_samples=8,
    )

    origins = torch.tensor(
        [[0.0, 0.0, 2.5], [0.1, 0.0, 2.5], [1.1, 1.1, 2.5]],
        dtype=torch.float32,
    )
    directions = torch.tensor(
        [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0]],
        dtype=torch.float32,
    )
    bg = torch.ones((3, 3), dtype=torch.float32)
    out = renderer.render_rays(
        model,
        origins,
        directions,
        background=bg,
        occupancy=occ,
        fd_epsilon=0.02,
        perturb=False,
    )
    assert out.rgb.shape == (3, 3)
    assert out.silhouette.shape == (3, 1)
    assert float(out.silhouette[0, 0]) > 0.5
    assert float(out.silhouette[2, 0]) < 0.2

    loss = compute_variational_loss(
        model,
        out,
        torch.full((3, 3), 0.7),
        torch.tensor([[1.0], [1.0], [0.0]]),
        bg,
        weights=VariationalLossWeights(),
        fd_epsilon=0.02,
        global_eikonal_samples=64,
        boundary_samples=32,
    )
    assert torch.isfinite(loss.total)
    loss.total.backward()
    assert model.encoder.table.grad is not None


def test_mesh_extraction_csg_upright_glb_and_checkpoint_roundtrip(
    tmp_path: Path,
) -> None:
    bounds = torch.tensor([[-1.2, -1.2, -1.2], [1.2, 1.2, 1.2]], dtype=torch.float32)
    model = NeuralVariationalSDF(bounds, _small_config())

    # Checkpoint round-trip
    ckpt_path, _ = save_neural_checkpoint(model, None, tmp_path / "ckpt", name="test")
    reloaded, meta = load_neural_checkpoint(ckpt_path, device="cpu")
    assert meta["sign_convention"] == "negative_inside"
    probe = torch.tensor([[0.1, -0.2, 0.3]], dtype=torch.float32)
    assert torch.allclose(model.forward_sdf(probe), reloaded.forward_sdf(probe), atol=1e-6)

    # Extract watertight colored mesh from sphere-initialized SDF
    asset = extract_colored_asset(reloaded, resolution=40, seal_small_cavities=True)
    assert asset.topology.watertight
    assert asset.topology.winding_consistent
    assert asset.topology.outward
    assert asset.vertex_colors_srgb.shape == asset.mesh.vertices.shape

    # Check Z-up -> Y-up right-handed rotation
    v_zup = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    v_yup = zup_to_yup(v_zup)
    assert np.allclose(v_yup, np.array([[1.0, 3.0, -2.0]], dtype=np.float32))

    # Build and inspect upright GLB header + float32 COLOR_0
    glb = build_upright_glb_bytes(asset.mesh, asset.vertex_colors_linear)
    assert glb[:4] == b"glTF"
    json_len = struct.unpack_from("<I", glb, 12)[0]
    tree = json.loads(glb[20 : 20 + json_len].decode("utf-8"))
    col_acc = tree["accessors"][tree["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]]
    assert col_acc["componentType"] == 5126  # float32
    assert col_acc["type"] == "VEC4"

    # CSG edit + export bundle
    cmds = (
        EditCommand(
            operation="union",
            primitive=SpherePrimitive(center=(0.45, 0.0, 0.0), radius=0.25),
        ),
        EditCommand(
            operation="difference",
            primitive=SpherePrimitive(center=(0.6, 0.0, 0.0), radius=0.18),
        ),
    )
    edited, edit_summary = apply_csg_edit_on_asset(asset, cmds, device="cpu")
    assert edited.topology.watertight
    assert edit_summary["new_surface_vertex_count"] > 0

    rep = export_asset_bundle(edited, tmp_path / "export", stem="sphere_edited")
    assert Path(rep["glb_path"]).is_file()
    assert Path(rep["ply_path"]).is_file()
    assert rep["glb_coordinate_convention"] == "gltf_y_up_from_z_up"


def test_pbr_field_newton_projection_smooth_csg_and_color1_glb(tmp_path: Path) -> None:
    torch.manual_seed(7)
    bounds = torch.tensor([[-1.2, -1.2, -1.2], [1.2, 1.2, 1.2]], dtype=torch.float32)
    cfg = NeuralSDFConfig(
        hash_grid=HashGridConfig(
            num_levels=4,
            min_resolution=8,
            max_resolution=32,
            features_per_level=2,
            log2_hashmap_size=12,
        ),
        sdf_hidden_dim=32,
        sdf_num_layers=2,
        geo_feature_dim=16,
        color_hidden_dim=32,
        color_num_layers=2,
        init_sphere_radius=0.5,
        enable_pbr=True,
        pbr_num_sg_lobes=8,
    )
    model = NeuralVariationalSDF(bounds, cfg)
    assert model.pbr_field is not None

    # Render with PBR + verify env map preview
    renderer = NeuralNeuSRenderer(
        coarse_samples=16,
        importance_samples_1=8,
        importance_samples_2=8,
        base_fine_samples=8,
    )
    origins = torch.tensor([[0.0, 0.0, 2.4], [0.1, 0.0, 2.4]], dtype=torch.float32)
    dirs = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=torch.float32)
    bg = torch.ones((2, 3), dtype=torch.float32)
    out = renderer.render_rays(model, origins, dirs, background=bg, perturb=False)
    assert out.pbr_rgb is not None
    assert out.pbr_albedo is not None
    assert out.pbr_roughness is not None
    assert out.pbr_metallic is not None
    env = model.pbr_field.render_env_map(16, 32)
    assert env.shape == (16, 32, 3)

    # Extract with Newton zero-level projection & PBR attributes
    asset = extract_colored_asset(model, resolution=36, newton_refine_steps=2)
    assert asset.pbr_roughness is not None
    assert asset.pbr_metallic is not None
    assert asset.neural_zero_residual_after is not None
    assert asset.neural_zero_residual_before is not None
    assert asset.neural_zero_residual_after <= asset.neural_zero_residual_before + 1e-4

    # Smooth-boolean CSG (Cylinder + Torus fillet) preserves watertightness & PBR
    scmds = (
        SmoothCSGCommand(
            operation="smooth_union",
            primitive=CylinderPrimitive(center=(0.35, 0.0, 0.0), radius=0.18, half_height=0.22),
            smooth_k=0.05,
        ),
        SmoothCSGCommand(
            operation="smooth_difference",
            primitive=TorusPrimitive(center=(0.35, 0.0, 0.15), major_radius=0.14, minor_radius=0.05),
            smooth_k=0.03,
        ),
    )
    edited, audit = apply_smooth_csg_on_asset(asset, scmds, device="cpu")
    assert edited.topology.watertight
    assert edited.pbr_roughness is not None
    assert len(audit["commands"]) == 2

    # Verify GLB contains both COLOR_0 and COLOR_1
    glb = build_upright_glb_bytes(
        edited.mesh,
        edited.vertex_colors_linear,
        pbr_roughness=edited.pbr_roughness,
        pbr_metallic=edited.pbr_metallic,
    )
    json_len = struct.unpack_from("<I", glb, 12)[0]
    tree = json.loads(glb[20 : 20 + json_len].decode("utf-8"))
    attrs = tree["meshes"][0]["primitives"][0]["attributes"]
    assert "COLOR_0" in attrs and "COLOR_1" in attrs

    # Verify direct smooth CSG tensor API
    repaired_phi, _ = apply_smooth_csg_and_repair(
        torch.from_numpy(asset.sdf.phi.copy()),
        bounds,
        scmds[:1],
        drlse_repair=False,
    )
    assert repaired_phi.shape == asset.sdf.phi.shape

    # Save & reload PBR checkpoint
    ckpt, _ = save_neural_checkpoint(model, None, tmp_path / "pbr_ckpt", name="pbr")
    reloaded, _ = load_neural_checkpoint(ckpt, device="cpu")
    assert reloaded.pbr_field is not None


def test_patch_ncc_and_dtu_krt_decomposition() -> None:
    # Build two synthetic cameras at 20 deg separation looking at a textured plane
    c2w0 = np.eye(4, dtype=np.float32)
    c2w0[:3, 3] = np.array([0.0, 0.0, 2.5], dtype=np.float32)
    ang = np.deg2rad(18.0)
    rot = np.array(
        [
            [np.cos(ang), 0.0, np.sin(ang)],
            [0.0, 1.0, 0.0],
            [-np.sin(ang), 0.0, np.cos(ang)],
        ],
        dtype=np.float32,
    )
    c2w1 = np.eye(4, dtype=np.float32)
    c2w1[:3, :3] = rot
    c2w1[:3, 3] = rot @ np.array([0.0, 0.0, 2.5], dtype=np.float32)
    c2w = torch.from_numpy(np.stack([c2w0, c2w1], axis=0))
    k_mat = torch.tensor(
        [[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )[None].expand(2, 3, 3).contiguous()
    neighbors = precompute_neighbor_views(c2w, k_neighbors=1)
    assert int(neighbors[0, 0].item()) == 1

    # Textured grayscale image
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 6.0, 64), torch.linspace(0.0, 6.0, 64), indexing="ij"
    )
    img = (0.5 + 0.4 * torch.sin(xx) * torch.cos(yy))[None, None].expand(2, 1, 64, 64).contiguous()
    n_pts = 32
    vids = torch.zeros(n_pts, dtype=torch.int64)
    ys = torch.randint(12, 52, (n_pts,))
    xs = torch.randint(12, 52, (n_pts,))
    pts = torch.zeros((n_pts, 3), dtype=torch.float32, requires_grad=True)
    nrms = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32).expand(n_pts, 3).clone().requires_grad_(True)
    loss = compute_patch_ncc_loss(
        view_ids=vids,
        ys=ys,
        xs=xs,
        surface_points=pts,
        surface_normals=nrms,
        valid_mask=torch.ones(n_pts, dtype=torch.bool),
        c2w=c2w,
        intrinsics=k_mat,
        gray_images=img,
        neighbor_table=neighbors,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert pts.grad is not None and nrms.grad is not None

    # Verify DTU KRt decomposition exact round-trip
    k_true = np.array([[800.0, 0.0, 400.0], [0.0, 800.0, 300.0], [0.0, 0.0, 1.0]])
    r_true = np.eye(3)
    t_true = np.array([0.0, 0.0, 2.5])
    w_mat = np.eye(4)
    w_mat[:3, :3] = k_true @ r_true
    w_mat[:3, 3] = k_true @ t_true
    s_mat = np.diag([2.0, 2.0, 2.0, 1.0])
    c2w_out, k_out = decompose_dtu_projection(w_mat, s_mat)
    assert np.allclose(k_out, k_true, atol=1e-3)
    assert np.allclose(c2w_out[:3, 3], np.array([0.0, 0.0, -1.25]), atol=1e-4)


def test_pbr_energy_conservation_and_anti_collapse_priors() -> None:
    torch.manual_seed(0)
    field = PBRMaterialAndLightingField(PBRFieldConfig(geo_feature_dim=16, num_sg_lobes=12))
    n_pts = 32
    albedo = torch.full((n_pts, 3), 0.5, dtype=torch.float32)
    roughness = torch.linspace(0.12, 0.95, n_pts, dtype=torch.float32).unsqueeze(-1)
    metallic = torch.linspace(0.0, 1.0, n_pts, dtype=torch.float32).unsqueeze(-1)
    normals = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32).expand(n_pts, 3)
    view_to_cam = torch.tensor([[0.0, 0.2, 0.98]], dtype=torch.float32).expand(n_pts, 3)

    shaded = field.shade_pbr(albedo, roughness, metallic, normals, view_to_cam)
    assert shaded.shape == (n_pts, 3)
    assert torch.isfinite(shaded).all()
    assert float(shaded.min()) >= 0.0 and float(shaded.max()) <= 1.0

    # Regularization must penalize collapsed roughness and high metallic on dielectrics
    reg_balanced = field.regularization_loss(
        roughness=torch.full((16, 1), 0.55),
        metallic=torch.full((16, 1), 0.05),
    )
    reg_collapsed = field.regularization_loss(
        roughness=torch.full((16, 1), 0.12),
        metallic=torch.full((16, 1), 0.85),
    )
    assert float(reg_collapsed) > float(reg_balanced) + 0.015


def test_prune_small_components_and_non_tautological_normals() -> None:
    # Build two closed axis-aligned boxes: one large (side 1.0), one tiny floater (side 0.02)
    def _unit_box(center: tuple[float, float, float], half: float) -> tuple[np.ndarray, np.ndarray]:
        cx, cy, cz = center
        verts = np.array(
            [
                [cx - half, cy - half, cz - half],
                [cx + half, cy - half, cz - half],
                [cx + half, cy + half, cz - half],
                [cx - half, cy + half, cz - half],
                [cx - half, cy - half, cz + half],
                [cx + half, cy - half, cz + half],
                [cx + half, cy + half, cz + half],
                [cx - half, cy + half, cz + half],
            ],
            dtype=np.float32,
        )
        faces = np.array(
            [
                [0, 2, 1], [0, 3, 2],
                [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4],
                [2, 3, 7], [2, 7, 6],
                [0, 4, 7], [0, 7, 3],
                [1, 2, 6], [1, 6, 5],
            ],
            dtype=np.int64,
        )
        return verts, faces

    v_big, f_big = _unit_box((0.0, 0.0, 0.0), 0.5)
    v_tiny, f_tiny = _unit_box((0.9, 0.9, 0.9), 0.01)
    verts = np.concatenate((v_big, v_tiny), axis=0)
    faces = np.concatenate((f_big, f_tiny + v_big.shape[0]), axis=0)
    norms = np.zeros_like(verts)
    norms[:, 2] = 1.0
    bounds = np.array([[-1.2, -1.2, -1.2], [1.2, 1.2, 1.2]], dtype=np.float32)

    pruned, topo, removed = prune_small_components(
        MeshData(vertices=verts, faces=faces, vertex_normals=norms),
        bounds,
        min_area_fraction=0.005,
    )
    assert removed == 1
    assert topo.watertight
    assert topo.connected_components == 1
    assert pruned.vertices.shape[0] == v_big.shape[0]

    # Extracted asset quality uses geometric face normals vs SDF gradients (not 1.0 tautology)
    bounds_t = torch.from_numpy(bounds)
    model = NeuralVariationalSDF(bounds_t, _small_config())
    asset = extract_colored_asset(model, resolution=36, newton_refine_steps=2)
    assert 0.9 < float(asset.quality["normal_alignment_mean"]) < 1.0


def test_pinhole_mask_excludes_silhouette_carving_only() -> None:
    bounds = torch.tensor([[-1.2, -1.2, -1.2], [1.2, 1.2, 1.2]], dtype=torch.float32)
    model = NeuralVariationalSDF(bounds, _small_config())
    renderer = NeuralNeuSRenderer(
        coarse_samples=16,
        importance_samples_1=8,
        importance_samples_2=8,
        base_fine_samples=8,
    )
    origins = torch.tensor([[0.0, 0.0, 2.5], [0.1, 0.0, 2.5]], dtype=torch.float32)
    dirs = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=torch.float32)
    bg = torch.ones((2, 3), dtype=torch.float32)
    out = renderer.render_rays(model, origins, dirs, background=bg, perturb=False)

    # Mark all rays as pinholes with target alpha=0 -> silhouette loss must become zero
    loss_pinhole = compute_variational_loss(
        model,
        out,
        torch.full((2, 3), 0.5),
        torch.zeros((2, 1)),
        bg,
        weights=VariationalLossWeights(),
        fd_epsilon=0.02,
        is_pinhole=torch.ones(2, dtype=torch.bool),
        global_eikonal_samples=32,
        boundary_samples=16,
    )
    assert float(loss_pinhole.silhouette_bce.item()) == 0.0
    assert float(loss_pinhole.rgb.item()) > 0.0


def test_cli_help_flags_are_safe() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for script in (
        "scripts/train_neural_sdf.py",
        "scripts/run_v3_benchmark.py",
        "scripts/run_multiscene_v2.py",
        "scripts/download_dtu.py",
        "scripts/render_blender_v2.py",
        "scripts/render_blender_relight.py",
    ):
        proc = subprocess.run(
            [sys.executable, str(repo_root / script), "--help"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower()
