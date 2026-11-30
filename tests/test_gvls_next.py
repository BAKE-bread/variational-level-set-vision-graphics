"""Unit and integration tests for the gvls_next neural variational SDF pipeline."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch

from gvls.geometry.csg import EditCommand, SpherePrimitive
from gvls_next.hash_grid import HashGridConfig, HashGridEncoder
from gvls_next.losses import VariationalLossWeights, compute_variational_loss
from gvls_next.mesh_cg import (
    apply_csg_edit_on_asset,
    build_upright_glb_bytes,
    export_asset_bundle,
    extract_colored_asset,
    zup_to_yup,
)
from gvls_next.model import NeuralSDFConfig, NeuralVariationalSDF, encode_sh_degree3
from gvls_next.occupancy import OccupancyGrid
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

    # Audited CSG edit + export bundle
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
    edited, audit = apply_csg_edit_on_asset(asset, cmds, device="cpu")
    assert edited.topology.watertight
    assert audit["new_surface_vertex_count"] > 0

    rep = export_asset_bundle(edited, tmp_path / "export", stem="sphere_edited")
    assert Path(rep["glb_path"]).is_file()
    assert Path(rep["ply_path"]).is_file()
    assert rep["glb_coordinate_convention"] == "gltf_y_up_from_z_up"
