"""GPU-resident RGBA multi-view dataset and ray sampler for NeRF Synthetic."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from gvls.data.nerf_synthetic import load_scene_split
from gvls.errors import ContractError
from gvls_next.patch_ncc import precompute_neighbor_views


@dataclass(frozen=True, slots=True)
class RayColorBatch:
    """One training or evaluation ray batch with RGB and alpha targets."""

    origin: Tensor  # float32[N, 3]
    direction: Tensor  # float32[N, 3]
    rgb: Tensor  # float32[N, 3] in [0, 1] sRGB (straight, unpremultiplied)
    alpha: Tensor  # float32[N, 1] in [0, 1]
    is_boundary: Tensor  # bool[N]
    view_ids: Tensor | None = None  # int64[N]
    ys: Tensor | None = None  # int64[N]
    xs: Tensor | None = None  # int64[N]
    is_pinhole: Tensor | None = None  # bool[N] sub-pixel wire-mesh internal pores


class RGBASceneDataset:
    """Keep all views of a calibrated NeRF Synthetic split resident on GPU."""

    def __init__(
        self,
        scene_dir: Path | str,
        split: str,
        *,
        image_size: int = 800,
        device: torch.device | str = "cuda",
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ContractError("split must be train, val, or test")
        if not 64 <= image_size <= 1600:
            raise ContractError("image_size must lie in [64, 1600]")
        self.scene_dir = Path(scene_dir).resolve(strict=True)
        self.split = split
        self.image_size = image_size
        self.device = torch.device(device)

        transforms_path = self.scene_dir / f"transforms_{split}.json"
        if not transforms_path.is_file():
            raise ContractError(f"missing transforms file: {transforms_path}")
        payload = json.loads(transforms_path.read_text(encoding="utf-8"))
        camera_angle_x = float(payload["camera_angle_x"])
        frames = payload["frames"]
        if not frames:
            raise ContractError("transforms file contains no frames")

        focal = 0.5 * float(image_size) / math.tan(0.5 * camera_angle_x)
        self.focal = focal
        self.cx = 0.5 * float(image_size)
        self.cy = 0.5 * float(image_size)
        self.height = image_size
        self.width = image_size
        self.view_count = len(frames)

        c2w_list: list[np.ndarray] = []
        rgba_list: list[np.ndarray] = []
        for frame in frames:
            rel = str(frame["file_path"])
            img_path = (self.scene_dir / f"{rel}.png").resolve()
            if not img_path.is_file():
                img_path = (self.scene_dir / rel).resolve()
            with Image.open(img_path) as image:
                if image.mode != "RGBA":
                    image = image.convert("RGBA")
                if image.size != (image_size, image_size):
                    image = image.resize(
                        (image_size, image_size),
                        Image.Resampling.LANCZOS,
                    )
                rgba_list.append(np.asarray(image, dtype=np.uint8))
            c2w_list.append(np.asarray(frame["transform_matrix"], dtype=np.float32))

        self.c2w = torch.from_numpy(np.stack(c2w_list, axis=0)).to(self.device)
        k_single = np.array(
            [[focal, 0.0, self.cx], [0.0, focal, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        self.intrinsics = torch.from_numpy(
            np.broadcast_to(k_single, (self.view_count, 3, 3)).copy()
        ).to(self.device)
        # Keep uint8 on GPU (100 x 800 x 800 x 4 = 256 MB) and unpack per batch
        self.rgba_u8 = torch.from_numpy(np.stack(rgba_list, axis=0)).to(self.device)

        rgb_f = self.rgba_u8[..., :3].to(torch.float32) / 255.0
        self.gray_images = (
            0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
        ).unsqueeze(1).contiguous()
        self.neighbor_views = precompute_neighbor_views(self.c2w, k_neighbors=3)

        # Precompute silhouette boundary pixels & internal sub-3px screen pinholes
        # (protects fine woven wire-mesh screens like Mic grille from Swiss-cheese cratering)
        alpha_f = self.rgba_u8[..., 3].to(torch.float32) / 255.0
        fg = alpha_f > 0.5
        fg_f = fg.to(torch.float32).unsqueeze(1)
        dil = torch.nn.functional.max_pool2d(fg_f, kernel_size=5, stride=1, padding=2)
        ero = -torch.nn.functional.max_pool2d(-fg_f, kernel_size=5, stride=1, padding=2)
        boundary = (dil - ero).squeeze(1) > 0.5
        # Morphological closing (dilate 7x7 then erode 7x7) fills only tiny <=3px screen pores
        dil7 = torch.nn.functional.max_pool2d(fg_f, kernel_size=7, stride=1, padding=3)
        closed7 = (
            -torch.nn.functional.max_pool2d(-dil7, kernel_size=7, stride=1, padding=3)
        ).squeeze(1) > 0.5
        self.pinhole_mask = closed7 & ~fg
        self.boundary_mask = boundary
        self.boundary_coords = torch.nonzero(boundary, as_tuple=False)  # [M, 3]: (v, y, x)
        self.fg_coords = torch.nonzero(fg, as_tuple=False)  # [K, 3]: (v, y, x)

        # Cache standard gvls SceneSplit (400x400 or 800x800) for bounds / legacy metrics
        self._scene_split = None

    def as_scene_split(self):
        if self._scene_split is None:
            self._scene_split = load_scene_split(self.scene_dir, self.split)  # type: ignore[arg-type]
        return self._scene_split

    def rays_from_indices(
        self,
        view_ids: Tensor,
        ys: Tensor,
        xs: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute OpenGL unit world-space rays (origin [N,3], direction [N,3])."""

        dx = (xs.to(torch.float32) + 0.5 - self.cx) / self.focal
        dy = -(ys.to(torch.float32) + 0.5 - self.cy) / self.focal
        dz = -torch.ones_like(dx)
        local = torch.stack((dx, dy, dz), dim=-1)
        local = torch.nn.functional.normalize(local, dim=-1, eps=1e-8)
        rot = self.c2w[view_ids, :3, :3]
        direction = torch.einsum("nij,nj->ni", rot, local)
        direction = torch.nn.functional.normalize(direction, dim=-1, eps=1e-8)
        origin = self.c2w[view_ids, :3, 3]
        return origin, direction

    def sample_batch(
        self,
        batch_size: int,
        *,
        boundary_fraction: float = 0.20,
        fg_fraction: float = 0.30,
        generator: torch.Generator | None = None,
    ) -> RayColorBatch:
        """Sample a stratified mix of uniform, foreground, and boundary rays on GPU."""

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
                    0,
                    self.view_count,
                    (n_uniform,),
                    device=self.device,
                    generator=generator,
                )
            )
            y_parts.append(
                torch.randint(
                    0,
                    self.height,
                    (n_uniform,),
                    device=self.device,
                    generator=generator,
                )
            )
            x_parts.append(
                torch.randint(
                    0,
                    self.width,
                    (n_uniform,),
                    device=self.device,
                    generator=generator,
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
        rgb = rgba[:, :3]
        alpha = rgba[:, 3:4]
        is_boundary = self.boundary_mask[view_ids, ys, xs]
        is_pinhole = self.pinhole_mask[view_ids, ys, xs]
        return RayColorBatch(
            origin=origin,
            direction=direction,
            rgb=rgb,
            alpha=alpha,
            is_boundary=is_boundary,
            view_ids=view_ids,
            ys=ys,
            xs=xs,
            is_pinhole=is_pinhole,
        )

    def view_rays(
        self,
        view_index: int,
        *,
        stride: int = 1,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, int, int]:
        """Return all rays and GT (rgb, alpha) for one view (optionally strided)."""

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
