"""Differentiable multi-view homography Patch NCC loss (Geo-NeuS style)."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor


def precompute_neighbor_views(
    c2w: Tensor,
    *,
    min_angle_deg: float = 6.0,
    max_angle_deg: float = 40.0,
    k_neighbors: int = 3,
) -> Tensor:
    """For each view, find up to k_neighbors closest angular neighbors within [min, max]."""

    # Camera viewing direction in world space (OpenGL -Z or center-to-origin vector)
    positions = c2w[:, :3, 3]  # [V, 3]
    dirs = functional.normalize(positions, dim=-1, eps=1e-8)
    cos_sim = torch.clamp(dirs @ dirs.transpose(0, 1), -1.0, 1.0)
    angles_deg = torch.rad2deg(torch.acos(cos_sim))  # [V, V]

    v_count = c2w.shape[0]
    neighbors = torch.zeros((v_count, k_neighbors), dtype=torch.int64, device=c2w.device)
    for i in range(v_count):
        ang = angles_deg[i]
        in_range = (ang >= min_angle_deg) & (ang <= max_angle_deg)
        if int(in_range.sum().item()) >= k_neighbors:
            # Prefer smaller angles inside [min_angle_deg, max_angle_deg]
            scores = torch.where(in_range, ang, torch.full_like(ang, 1e6))
        else:
            scores = ang.clone()
            scores[i] = 1e6
        topk = torch.topk(scores, k=min(k_neighbors, v_count), largest=False).indices
        neighbors[i, : topk.shape[0]] = topk
    return neighbors


def compute_patch_ncc_loss(
    *,
    view_ids: Tensor,  # int64[N]
    ys: Tensor,  # int64[N]
    xs: Tensor,  # int64[N]
    surface_points: Tensor,  # float32[N, 3] (differentiable w.r.t. depth)
    surface_normals: Tensor,  # float32[N, 3] (differentiable w.r.t. grad phi)
    valid_mask: Tensor,  # bool[N] (foreground & converged hits)
    c2w: Tensor,  # float32[V, 4, 4] OpenGL c2w
    intrinsics: Tensor,  # float32[V, 3, 3]
    gray_images: Tensor,  # float32[V, 1, H, W] luminance in [0, 1]
    neighbor_table: Tensor,  # int64[V, K]
    patch_radius: int = 2,
    max_patches: int = 512,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Differentiable 5x5 tangent-plane homography Patch NCC loss.

    Pulls warped or dimpled surfaces onto true multi-view stereo agreement and
    breaks textureless shape-radiance ambiguity / false bridging sheets.
    """

    device = surface_points.device
    zero = torch.tensor(0.0, dtype=torch.float32, device=device)
    _, _, height, width = gray_images.shape

    margin = patch_radius + 1
    in_bounds = (
        valid_mask
        & (xs >= margin)
        & (xs < width - margin)
        & (ys >= margin)
        & (ys < height - margin)
    )
    sel_idx = torch.nonzero(in_bounds, as_tuple=False).squeeze(1)
    if sel_idx.numel() < 16:
        return zero

    if sel_idx.numel() > max_patches:
        perm = torch.randperm(sel_idx.numel(), device=device, generator=generator)[
            :max_patches
        ]
        sel_idx = sel_idx[perm]

    vid = view_ids[sel_idx]
    y_c = ys[sel_idx].to(torch.float32)
    x_c = xs[sel_idx].to(torch.float32)
    pts = surface_points[sel_idx]  # [B, 3]
    nrm = functional.normalize(surface_normals[sel_idx], dim=-1, eps=1e-8)  # [B, 3]
    b_size = pts.shape[0]

    # Pick one random close neighbor view per ray
    k_cols = neighbor_table.shape[1]
    k_pick = torch.randint(0, k_cols, (b_size,), device=device, generator=generator)
    nbr_vid = neighbor_table[vid, k_pick]

    # Build (2r+1)x(2r+1) pixel offset grid
    offs = torch.arange(
        -patch_radius,
        patch_radius + 1,
        device=device,
        dtype=torch.float32,
    )
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    ox_f = ox.reshape(1, -1)  # [1, P]
    oy_f = oy.reshape(1, -1)  # [1, P]
    n_patch = ox_f.shape[1]

    u_ref = x_c[:, None] + ox_f  # [B, P]
    v_ref = y_c[:, None] + oy_f  # [B, P]

    # Back-project reference patch pixels into world rays (OpenGL convention)
    k_ref = intrinsics[vid]  # [B, 3, 3]
    fx_r = k_ref[:, 0, 0:1]
    fy_r = k_ref[:, 1, 1:2]
    cx_r = k_ref[:, 0, 2:3]
    cy_r = k_ref[:, 1, 2:3]
    dx_r = (u_ref + 0.5 - cx_r) / fx_r
    dy_r = -(v_ref + 0.5 - cy_r) / fy_r
    dz_r = -torch.ones_like(dx_r)
    local_r = functional.normalize(
        torch.stack((dx_r, dy_r, dz_r), dim=-1),
        dim=-1,
        eps=1e-8,
    )  # [B, P, 3]
    rot_r = c2w[vid, :3, :3]  # [B, 3, 3]
    o_ref = c2w[vid, :3, 3]  # [B, 3]
    d_ref = torch.einsum("bij,bpj->bpi", rot_r, local_r)  # [B, P, 3]

    # Differentiable ray-plane intersection with local tangent plane (pts, nrm)
    numer = torch.sum((pts - o_ref) * nrm, dim=-1, keepdim=True)  # [B, 1]
    denom = torch.sum(d_ref * nrm[:, None, :], dim=-1)  # [B, P]
    # Guard against grazing rays parallel to tangent plane
    front_ok = (denom.abs() > 0.15).all(dim=-1) & (numer[:, 0].abs() > 1e-4)
    safe_denom = torch.where(
        denom.abs() > 0.15,
        denom,
        torch.where(denom >= 0, torch.full_like(denom, 0.15), torch.full_like(denom, -0.15)),
    )
    t_hit = (numer / safe_denom).clamp(0.05, 20.0)  # [B, P]
    world_patch = o_ref[:, None, :] + d_ref * t_hit[:, :, None]  # [B, P, 3]

    # Project 3D tangent-plane patch into neighbor camera
    rot_n = c2w[nbr_vid, :3, :3]  # [B, 3, 3]
    o_nbr = c2w[nbr_vid, :3, 3]  # [B, 3]
    cam_n = torch.einsum("bpi,bij->bpj", world_patch - o_nbr[:, None, :], rot_n)
    z_n = -cam_n[..., 2]  # OpenGL forward is -Z
    z_ok = (z_n > 0.1).all(dim=-1)
    inv_zn = 1.0 / z_n.clamp_min(0.1)

    k_nbr = intrinsics[nbr_vid]
    u_nbr = cam_n[..., 0] * inv_zn * k_nbr[:, 0, 0:1] + k_nbr[:, 0, 2:3] - 0.5
    v_nbr = -cam_n[..., 1] * inv_zn * k_nbr[:, 1, 1:2] + k_nbr[:, 1, 2:3] - 0.5

    nbr_in_bounds = (
        (u_nbr >= 1.0)
        & (u_nbr <= width - 2.0)
        & (v_nbr >= 1.0)
        & (v_nbr <= height - 2.0)
    ).all(dim=-1)

    # Check neighbor camera also faces the front of the tangent plane
    to_nbr = functional.normalize(o_nbr - pts, dim=-1, eps=1e-8)
    nbr_facing = torch.sum(to_nbr * nrm, dim=-1) > 0.15

    keep = front_ok & z_ok & nbr_in_bounds & nbr_facing
    if int(keep.sum().item()) < 8:
        return zero

    # Sample reference patches directly from integer grid
    ref_x = u_ref[keep].to(torch.int64).clamp(0, width - 1)
    ref_y = v_ref[keep].to(torch.int64).clamp(0, height - 1)
    ref_v = vid[keep][:, None].expand(-1, n_patch)
    patch_ref = gray_images[ref_v, 0, ref_y, ref_x]  # [M, P]

    # Differentiably sample neighbor patches via manual bilinear interpolation
    # (100% vectorized across arbitrary per-ray neighbor view IDs!)
    un = u_nbr[keep]  # [M, P]
    vn = v_nbr[keep]  # [M, P]
    nv = nbr_vid[keep][:, None].expand(-1, n_patch)
    x0 = torch.floor(un).to(torch.int64).clamp(0, width - 2)
    y0 = torch.floor(vn).to(torch.int64).clamp(0, height - 2)
    wx = (un - x0.to(torch.float32)).clamp(0.0, 1.0)
    wy = (vn - y0.to(torch.float32)).clamp(0.0, 1.0)

    i00 = gray_images[nv, 0, y0, x0]
    i10 = gray_images[nv, 0, y0, x0 + 1]
    i01 = gray_images[nv, 0, y0 + 1, x0]
    i11 = gray_images[nv, 0, y0 + 1, x0 + 1]
    patch_nbr = (
        (1.0 - wx) * (1.0 - wy) * i00
        + wx * (1.0 - wy) * i10
        + (1.0 - wx) * wy * i01
        + wx * wy * i11
    )

    # Zero-mean Normalized Cross-Correlation (invariant to exposure/gain shifts!)
    ref_mean = patch_ref.mean(dim=-1, keepdim=True)
    nbr_mean = patch_nbr.mean(dim=-1, keepdim=True)
    ref_c = patch_ref - ref_mean
    nbr_c = patch_nbr - nbr_mean
    ref_var = torch.sum(ref_c * ref_c, dim=-1)
    nbr_var = torch.sum(nbr_c * nbr_c, dim=-1)

    # Ignore flat textureless patches where variance is below noise floor
    textured = (ref_var > 1e-4) & (nbr_var > 1e-4)
    if int(textured.sum().item()) < 4:
        return zero

    cov = torch.sum(ref_c[textured] * nbr_c[textured], dim=-1)
    ncc = cov / torch.sqrt(ref_var[textured] * nbr_var[textured] + 1e-8)
    ncc = ncc.clamp(-1.0, 1.0)
    # Robust truncated NCC loss (clamps occluded outlier patches at 1.0)
    loss_per_patch = (1.0 - ncc).clamp(0.0, 1.0) * 0.5
    return loss_per_patch.mean()
