"""GPU-resident real-world DTU MVS dataset loader with KRt decomposition and upright alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.linalg import rq  # type: ignore[import-untyped]
from torch import Tensor

from gvls.errors import ContractError
from gvls_next.dataset import RayColorBatch
from gvls_next.patch_ncc import precompute_neighbor_views


def decompose_dtu_projection(
    world_mat: np.ndarray,
    scale_mat: np.ndarray,
    *,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose DTU P = (world_mat @ scale_mat)[:3,:4] into OpenGL c2w [4,4] & K [3,3]."""

    p_mat = (world_mat.astype(np.float64) @ scale_mat.astype(np.float64))[:3, :4]
    k_raw, rot = rq(p_mat[:, :3])
    sign = np.diag(np.sign(np.diag(k_raw)))
    k_raw = k_raw @ sign
    rot = sign @ rot
    if np.linalg.det(rot) < 0.0:
        k_raw = -k_raw
        rot = -rot
    s_val = float(k_raw[2, 2])
    k_norm = k_raw / s_val
    trans = np.linalg.solve(k_norm, p_mat[:, 3] / s_val)

    c2w_cv = np.eye(4, dtype=np.float64)
    c2w_cv[:3, :3] = rot.T
    c2w_cv[:3, 3] = -rot.T @ trans

    # Convert OpenCV (+X right, +Y down, +Z forward) -> OpenGL (+X right, +Y up, -Z forward)
    c2w_gl = c2w_cv.copy()
    c2w_gl[:3, 1:3] *= -1.0

    k_scaled = k_norm.copy()
    k_scaled[0, 0] *= scale_x
    k_scaled[0, 2] *= scale_x
    k_scaled[1, 1] *= scale_y
    k_scaled[1, 2] *= scale_y
    return c2w_gl.astype(np.float32), k_scaled.astype(np.float32)


def _upright_rotation_from_cameras(c2w_all: np.ndarray) -> np.ndarray:
    """Compute a right-handed 3x3 world rotation mapping DTU tabletop dome pole to +Z.

    In DTU MVS, cameras lie on an upper hemisphere above the tabletop looking downward,
    so mean normalized camera position points along the true tabletop normal (+Z),
    whereas mean camera-up is tilted ~80 deg sideways toward the table.
    """

    positions = c2w_all[:, :3, 3].astype(np.float64)
    pos_norms = np.linalg.norm(positions, axis=1, keepdims=True)
    unit_pos = positions / np.maximum(pos_norms, 1e-8)
    dome_pole = unit_pos.mean(axis=0)
    pole_norm = np.linalg.norm(dome_pole)
    if pole_norm < 1e-6:
        return np.eye(3, dtype=np.float32)
    z_axis = dome_pole / pole_norm

    # Choose horizontal X axis perpendicular to tabletop normal aligned with mean camera right
    mean_right = c2w_all[:, :3, 0].mean(axis=0).astype(np.float64)
    x_axis = mean_right - np.dot(mean_right, z_axis) * z_axis
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_axis = x_axis - np.dot(x_axis, z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    r_align = np.stack((x_axis, y_axis, z_axis), axis=0)
    return r_align.astype(np.float32)


class DTUSceneDataset:
    """Real-world DTU MVS scan loader with OpenGL ray contract & Patch-NCC buffers."""

    def __init__(
        self,
        scan_dir: Path | str,
        split: str = "train",
        *,
        target_width: int = 800,
        val_stride: int = 8,
        align_upright: bool = True,
        device: torch.device | str = "cuda",
    ) -> None:
        if split not in {"train", "val", "all"}:
            raise ContractError("DTU split must be train, val, or all")
        self.scene_dir = Path(scan_dir).resolve(strict=True)
        self.split = split
        self.device = torch.device(device)

        cam_path = self.scene_dir / "cameras.npz"
        img_dir = self.scene_dir / "image"
        msk_dir = self.scene_dir / "mask"
        if not cam_path.is_file() or not img_dir.is_dir() or not msk_dir.is_dir():
            raise ContractError(f"incomplete DTU scan directory: {self.scene_dir}")

        img_paths = sorted(img_dir.glob("*.png"))
        msk_paths = sorted(msk_dir.glob("*.png"))
        if not img_paths or len(img_paths) != len(msk_paths):
            raise ContractError("DTU image and mask counts do not match")

        total_views = len(img_paths)
        with Image.open(img_paths[0]) as probe:
            orig_w, orig_h = probe.size
        scale = float(target_width) / float(orig_w)
        self.width = int(round(orig_w * scale))
        self.height = int(round(orig_h * scale))
        scale_x = float(self.width) / float(orig_w)
        scale_y = float(self.height) / float(orig_h)

        cam_npz = np.load(cam_path)
        all_c2w: list[np.ndarray] = []
        all_k: list[np.ndarray] = []
        for idx in range(total_views):
            c2w_i, k_i = decompose_dtu_projection(
                cam_npz[f"world_mat_{idx}"],
                cam_npz[f"scale_mat_{idx}"],
                scale_x=scale_x,
                scale_y=scale_y,
            )
            all_c2w.append(c2w_i)
            all_k.append(k_i)

        c2w_stack = np.stack(all_c2w, axis=0)
        k_stack = np.stack(all_k, axis=0)
        if align_upright:
            r_align = _upright_rotation_from_cameras(c2w_stack)
            t_align = np.eye(4, dtype=np.float32)
            t_align[:3, :3] = r_align
            c2w_stack = np.einsum("ij,njk->nik", t_align, c2w_stack)
            self.world_alignment = r_align
        else:
            self.world_alignment = np.eye(3, dtype=np.float32)

        # Standard deterministic train/val split (every val_stride-th view held out)
        if split == "val":
            selected = [i for i in range(total_views) if i % val_stride == 0]
        elif split == "train":
            selected = [i for i in range(total_views) if i % val_stride != 0]
        else:
            selected = list(range(total_views))

        rgba_list: list[np.ndarray] = []
        for idx in selected:
            with Image.open(img_paths[idx]) as im:
                im_rgb = im.convert("RGB").resize(
                    (self.width, self.height), Image.Resampling.LANCZOS
                )
                rgb_arr = np.asarray(im_rgb, dtype=np.uint8)
            with Image.open(msk_paths[idx]) as mk:
                mk_l = mk.convert("L").resize(
                    (self.width, self.height), Image.Resampling.BILINEAR
                )
                a_arr = np.asarray(mk_l, dtype=np.uint8)
                a_bin = np.where(a_arr >= 128, np.uint8(255), np.uint8(0))
            rgba = np.concatenate((rgb_arr, a_bin[..., None]), axis=-1)
            rgba_list.append(rgba)

        self.view_count = len(selected)
        self.c2w = torch.from_numpy(
            np.ascontiguousarray(c2w_stack[selected], dtype=np.float32)
        ).to(self.device)
        self.intrinsics = torch.from_numpy(
            np.ascontiguousarray(k_stack[selected], dtype=np.float32)
        ).to(self.device)
        self.rgba_u8 = torch.from_numpy(np.stack(rgba_list, axis=0)).to(self.device)

        # Precompute grayscale luminance [V, 1, H, W] for Patch NCC
        rgb_f = self.rgba_u8[..., :3].to(torch.float32) / 255.0
        gray = (
            0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
        ).unsqueeze(1)
        self.gray_images = gray.contiguous()
        self.neighbor_views = precompute_neighbor_views(self.c2w, k_neighbors=3)

        alpha_f = self.rgba_u8[..., 3].to(torch.float32) / 255.0
        fg = alpha_f > 0.5
        fg_f = fg.to(torch.float32).unsqueeze(1)
        dil = torch.nn.functional.max_pool2d(fg_f, kernel_size=5, stride=1, padding=2)
        ero = -torch.nn.functional.max_pool2d(-fg_f, kernel_size=5, stride=1, padding=2)
        boundary = (dil - ero).squeeze(1) > 0.5
        self.boundary_mask = boundary
        self.boundary_coords = torch.nonzero(boundary, as_tuple=False)
        self.fg_coords = torch.nonzero(fg, as_tuple=False)

    def rays_from_indices(
        self,
        view_ids: Tensor,
        ys: Tensor,
        xs: Tensor,
    ) -> tuple[Tensor, Tensor]:
        k_mat = self.intrinsics[view_ids]
        dx = (xs.to(torch.float32) + 0.5 - k_mat[:, 0, 2]) / k_mat[:, 0, 0]
        dy = -(ys.to(torch.float32) + 0.5 - k_mat[:, 1, 2]) / k_mat[:, 1, 1]
        dz = -torch.ones_like(dx)
        local = torch.nn.functional.normalize(
            torch.stack((dx, dy, dz), dim=-1), dim=-1, eps=1e-8
        )
        rot = self.c2w[view_ids, :3, :3]
        direction = torch.nn.functional.normalize(
            torch.einsum("nij,nj->ni", rot, local), dim=-1, eps=1e-8
        )
        origin = self.c2w[view_ids, :3, 3]
        return origin, direction

    def sample_batch(
        self,
        batch_size: int,
        *,
        boundary_fraction: float = 0.20,
        fg_fraction: float = 0.45,
        generator: torch.Generator | None = None,
    ) -> RayColorBatch:
        n_boundary = (
            int(batch_size * boundary_fraction)
            if self.boundary_coords.shape[0] > 0
            else 0
        )
        n_fg = int(batch_size * fg_fraction) if self.fg_coords.shape[0] > 0 else 0
        n_uniform = batch_size - n_boundary - n_fg

        v_parts: list[Tensor] = []
        y_parts: list[Tensor] = []
        x_parts: list[Tensor] = []

        if n_uniform > 0:
            v_parts.append(
                torch.randint(
                    0, self.view_count, (n_uniform,), device=self.device, generator=generator
                )
            )
            y_parts.append(
                torch.randint(
                    0, self.height, (n_uniform,), device=self.device, generator=generator
                )
            )
            x_parts.append(
                torch.randint(
                    0, self.width, (n_uniform,), device=self.device, generator=generator
                )
            )
        if n_fg > 0:
            sel = torch.randint(
                0,
                self.fg_coords.shape[0],
                (n_fg,),
                device=self.device,
                generator=generator,
            )
            coords = self.fg_coords[sel]
            v_parts.append(coords[:, 0])
            y_parts.append(coords[:, 1])
            x_parts.append(coords[:, 2])
        if n_boundary > 0:
            sel = torch.randint(
                0,
                self.boundary_coords.shape[0],
                (n_boundary,),
                device=self.device,
                generator=generator,
            )
            coords = self.boundary_coords[sel]
            v_parts.append(coords[:, 0])
            y_parts.append(coords[:, 1])
            x_parts.append(coords[:, 2])

        view_ids = torch.cat(v_parts, dim=0)
        ys = torch.cat(y_parts, dim=0)
        xs = torch.cat(x_parts, dim=0)
        origin, direction = self.rays_from_indices(view_ids, ys, xs)
        rgba = self.rgba_u8[view_ids, ys, xs].to(torch.float32) / 255.0
        return RayColorBatch(
            origin=origin,
            direction=direction,
            rgb=rgba[:, :3],
            alpha=rgba[:, 3:4],
            is_boundary=self.boundary_mask[view_ids, ys, xs],
            view_ids=view_ids,
            ys=ys,
            xs=xs,
        )

    def view_rays(
        self,
        view_index: int,
        *,
        stride: int = 1,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, int, int]:
        ys = torch.arange(0, self.height, stride, device=self.device, dtype=torch.int64)
        xs = torch.arange(0, self.width, stride, device=self.device, dtype=torch.int64)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        out_h, out_w = int(yy.shape[0]), int(yy.shape[1])
        yf = yy.reshape(-1)
        xf = xx.reshape(-1)
        vf = torch.full_like(yf, int(view_index))
        origin, direction = self.rays_from_indices(vf, yf, xf)
        rgba = self.rgba_u8[view_index, yf, xf].to(torch.float32) / 255.0
        return origin, direction, rgba[:, :3], rgba[:, 3:4], out_h, out_w

    @torch.no_grad()
    def visual_hull_occupancy(
        self,
        bounds_half_extent: float = 1.15,
        resolution: int = 96,
        dilation_pixels: int = 2,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute visual hull occupancy & signed distance inside [-H, H]^3."""

        from scipy.ndimage import distance_transform_edt  # type: ignore[import-untyped]

        axes = [
            torch.linspace(
                -bounds_half_extent,
                bounds_half_extent,
                resolution,
                device=self.device,
            )
            for _ in range(3)
        ]
        zz, yy, xx = torch.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
        pts = torch.stack((xx, yy, zz), dim=-1).reshape(-1, 3)

        masks_f = (self.rgba_u8[..., 3] > 127).to(torch.float32).unsqueeze(1)
        if dilation_pixels > 0:
            k = 2 * dilation_pixels + 1
            masks_f = torch.nn.functional.max_pool2d(
                masks_f, kernel_size=k, stride=1, padding=dilation_pixels
            )
        masks_b = masks_f.squeeze(1) > 0.5

        occ = torch.ones(pts.shape[0], dtype=torch.bool, device=self.device)
        for vi in range(self.view_count):
            active = torch.nonzero(occ, as_tuple=False).squeeze(1)
            if active.numel() == 0:
                break
            ap = pts[active]
            rot = self.c2w[vi, :3, :3]
            tr = self.c2w[vi, :3, 3]
            k_m = self.intrinsics[vi]
            cam = (ap - tr[None, :]) @ rot
            z = -cam[:, 2]
            vz = z > 1e-3
            inv_z = 1.0 / z.clamp_min(1e-3)
            u = torch.round(cam[:, 0] * inv_z * k_m[0, 0] + k_m[0, 2] - 0.5).to(
                torch.int64
            )
            v = torch.round(-cam[:, 1] * inv_z * k_m[1, 1] + k_m[1, 2] - 0.5).to(
                torch.int64
            )
            in_im = vz & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
            keep = torch.zeros_like(in_im)
            if bool(in_im.any()):
                keep[in_im] = masks_b[vi, v[in_im], u[in_im]]
            occ[active] = keep

        occ_np = np.ascontiguousarray(
            occ.reshape(resolution, resolution, resolution).cpu().numpy(),
            dtype=np.bool_,
        )
        spacing = float((2.0 * bounds_half_extent) / (resolution - 1))
        if occ_np.any():
            sdf_np = (
                distance_transform_edt(~occ_np) - distance_transform_edt(occ_np)
            ) * spacing
        else:
            # Fallback sphere if masks have noisy cutouts
            r = np.linalg.norm(
                pts.cpu().numpy().reshape(resolution, resolution, resolution, 3),
                axis=-1,
            )
            occ_np = r <= 0.85
            sdf_np = r - 0.85
        return occ_np, np.ascontiguousarray(sdf_np, dtype=np.float32)
