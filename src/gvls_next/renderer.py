"""Occupancy-accelerated hierarchical NeuS volume renderer for NeuralVariationalSDF."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor

from gvls.errors import ContractError
from gvls_next.model import NeuralVariationalSDF
from gvls_next.occupancy import OccupancyGrid


@dataclass(frozen=True, slots=True)
class NeuralRenderOutput:
    """Differentiable outputs from rendering a batch of rays."""

    rgb: Tensor  # float32[N, 3] composited over background
    surface_rgb: Tensor  # float32[N, 3] premultiplied foreground RGB
    silhouette: Tensor  # float32[N, 1] accumulated opacity in [0, 1]
    depth: Tensor  # float32[N, 1] expected ray depth
    normal: Tensor  # float32[N, 3] expected unit surface normal
    valid: Tensor  # bool[N] ray intersected scene bounds
    active_sdf: Tensor  # float32[M, 1] SDF at active surface midpoints
    active_grad: Tensor  # float32[M, 3] finite-diff gradient at active midpoints
    active_laplacian: Tensor  # float32[M, 1] discrete Laplacian at active midpoints
    active_weights: Tensor  # float32[M, 1] rendering weights at active midpoints
    active_ray_dirs: Tensor  # float32[M, 3] ray directions at active midpoints
    ray_min_sdf: Tensor  # float32[N, 1] minimum SDF along each ray (for free-space carving)
    pbr_rgb: Tensor | None = None  # float32[N, 3] composited PBR GGX shaded RGB
    pbr_albedo: Tensor | None = None  # float32[N, 3] expected linear albedo
    pbr_roughness: Tensor | None = None  # float32[N, 1] expected roughness
    pbr_metallic: Tensor | None = None  # float32[N, 1] expected metallic


def ray_aabb_intersection(
    origins: Tensor,
    directions: Tensor,
    bounds: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute forward ray-AABB intersection [near, far] and hit validity."""

    inv_dir = torch.where(
        directions.abs() > 1e-12,
        1.0 / torch.where(directions.abs() > 1e-12, directions, torch.ones_like(directions)),
        torch.full_like(directions, 1e12),
    )
    t0 = (bounds[0][None, :] - origins) * inv_dir
    t1 = (bounds[1][None, :] - origins) * inv_dir
    t_min = torch.minimum(t0, t1)
    t_max = torch.maximum(t0, t1)
    near = t_min.max(dim=-1).values.clamp_min(0.0)
    far = t_max.min(dim=-1).values
    valid = (far - near) > 1e-5
    near = torch.where(valid, near, torch.zeros_like(near))
    far = torch.where(valid, far, torch.zeros_like(far))
    return near, far, valid


def neus_weights_from_sdf(
    sdf: Tensor,
    inv_s: Tensor,
    ray_valid: Tensor,
) -> tuple[Tensor, Tensor]:
    """Unbiased discrete NeuS opacity and transmittance weights from endpoint SDFs."""

    cdf = torch.sigmoid(inv_s * sdf)
    prev_cdf = cdf[:, :-1]
    next_cdf = cdf[:, 1:]
    alpha = ((prev_cdf - next_cdf).clamp_min(0.0) / (prev_cdf + 1e-6)).clamp(0.0, 1.0)
    alpha = alpha * ray_valid[:, None].to(alpha.dtype)
    survival = (1.0 - alpha).clamp_min(1e-7)
    transmittance = torch.cumprod(
        torch.cat((torch.ones_like(survival[:, :1]), survival), dim=1),
        dim=1,
    )[:, :-1]
    weights = alpha * transmittance
    return alpha, weights


def _stratified_depths(
    near: Tensor,
    far: Tensor,
    num_samples: int,
    *,
    perturb: bool,
    generator: torch.Generator | None = None,
) -> Tensor:
    n_rays = near.shape[0]
    t_bins = torch.linspace(0.0, 1.0, num_samples, device=near.device, dtype=near.dtype)
    depths = near[:, None] + (far - near)[:, None] * t_bins[None, :]
    if perturb and num_samples > 1:
        mids = 0.5 * (depths[:, :-1] + depths[:, 1:])
        upper = torch.cat((mids, depths[:, -1:]), dim=1)
        lower = torch.cat((depths[:, :1], mids), dim=1)
        rand = torch.rand(
            (n_rays, num_samples),
            device=near.device,
            dtype=near.dtype,
            generator=generator,
        )
        depths = lower + (upper - lower) * rand
    return depths


def _importance_depths(
    depths: Tensor,
    weights: Tensor,
    num_samples: int,
    *,
    perturb: bool,
    generator: torch.Generator | None = None,
) -> Tensor:
    n_rays = depths.shape[0]
    w = weights + 1e-5
    pdf = w / w.sum(dim=1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=1)
    cdf = torch.cat((torch.zeros_like(cdf[:, :1]), cdf), dim=1)

    if perturb:
        u = torch.rand(
            (n_rays, num_samples),
            device=depths.device,
            dtype=depths.dtype,
            generator=generator,
        )
    else:
        u = torch.linspace(
            0.5 / num_samples,
            1.0 - 0.5 / num_samples,
            num_samples,
            device=depths.device,
            dtype=depths.dtype,
        )[None, :].expand(n_rays, num_samples)

    u = u.contiguous()
    inds = torch.searchsorted(cdf, u, right=True)
    below = (inds - 1).clamp(0, cdf.shape[1] - 2)
    above = inds.clamp(1, cdf.shape[1] - 1)

    cdf_below = torch.gather(cdf, 1, below)
    cdf_above = torch.gather(cdf, 1, above)
    d_below = torch.gather(depths, 1, below)
    d_above = torch.gather(depths, 1, above)

    denom = (cdf_above - cdf_below).clamp_min(1e-5)
    t = ((u - cdf_below) / denom).clamp(0.0, 1.0)
    return d_below + t * (d_above - d_below)


class NeuralNeuSRenderer:
    """Hierarchical NeuS volume renderer with occupancy-guided empty-space skipping."""

    def __init__(
        self,
        *,
        coarse_samples: int = 48,
        importance_samples_1: int = 24,
        importance_samples_2: int = 24,
        base_fine_samples: int = 24,
        active_weight_threshold: float = 1e-3,
        max_active_points: int = 12288,
    ) -> None:
        if coarse_samples < 16 or base_fine_samples < 8:
            raise ContractError("sample counts are too small")
        self.coarse_samples = coarse_samples
        self.importance_samples_1 = importance_samples_1
        self.importance_samples_2 = importance_samples_2
        self.base_fine_samples = base_fine_samples
        self.active_weight_threshold = active_weight_threshold
        self.max_active_points = max_active_points

    def render_rays(
        self,
        model: NeuralVariationalSDF,
        origins: Tensor,
        directions: Tensor,
        *,
        background: Tensor | None = None,
        occupancy: OccupancyGrid | None = None,
        fd_epsilon: float = 0.005,
        perturb: bool = True,
        generator: torch.Generator | None = None,
        compute_geometry_terms: bool = True,
    ) -> NeuralRenderOutput:
        """Render RGB, silhouette, depth, normal, and surface variational probes."""

        n_rays = origins.shape[0]
        device = origins.device
        bounds = model.bounds
        bg = (
            background
            if background is not None
            else torch.zeros((n_rays, 3), dtype=torch.float32, device=device)
        )
        if bg.ndim == 1:
            bg = bg[None, :].expand(n_rays, 3)

        near, far, box_valid = ray_aabb_intersection(origins, directions, bounds)
        if occupancy is not None:
            near_occ, far_occ, hit_valid = occupancy.tighten_ray_intervals(
                origins,
                directions,
                near,
                far,
                box_valid,
                probe_steps=96,
            )
        else:
            near_occ, far_occ, hit_valid = near, far, box_valid

        hit_indices = torch.nonzero(hit_valid, as_tuple=False).squeeze(1)
        surface_rgb_full = torch.zeros((n_rays, 3), dtype=torch.float32, device=device)
        silhouette_full = torch.zeros((n_rays, 1), dtype=torch.float32, device=device)
        depth_full = torch.zeros((n_rays, 1), dtype=torch.float32, device=device)
        normal_full = torch.zeros((n_rays, 3), dtype=torch.float32, device=device)
        ray_min_sdf_full = torch.full((n_rays, 1), 1.0, dtype=torch.float32, device=device)
        use_pbr = model.pbr_field is not None
        pbr_surface_full = (
            torch.zeros((n_rays, 3), dtype=torch.float32, device=device)
            if use_pbr
            else None
        )
        pbr_albedo_full = (
            torch.zeros((n_rays, 3), dtype=torch.float32, device=device)
            if use_pbr
            else None
        )
        pbr_rough_full = (
            torch.zeros((n_rays, 1), dtype=torch.float32, device=device)
            if use_pbr
            else None
        )
        pbr_metal_full = (
            torch.zeros((n_rays, 1), dtype=torch.float32, device=device)
            if use_pbr
            else None
        )

        if hit_indices.numel() == 0:
            empty1 = torch.zeros((0, 1), dtype=torch.float32, device=device)
            empty3 = torch.zeros((0, 3), dtype=torch.float32, device=device)
            return NeuralRenderOutput(
                rgb=bg,
                surface_rgb=surface_rgb_full,
                silhouette=silhouette_full,
                depth=depth_full,
                normal=normal_full,
                valid=box_valid,
                active_sdf=empty1,
                active_grad=empty3,
                active_laplacian=empty1,
                active_weights=empty1,
                active_ray_dirs=empty3,
                ray_min_sdf=ray_min_sdf_full,
                pbr_rgb=bg if use_pbr else None,
                pbr_albedo=pbr_albedo_full,
                pbr_roughness=pbr_rough_full,
                pbr_metallic=pbr_metal_full,
            )

        o_hit = origins[hit_indices]
        d_hit = directions[hit_indices]
        n_hit = o_hit.shape[0]
        near_h = near_occ[hit_indices]
        far_h = far_occ[hit_indices]
        ones_valid = torch.ones(n_hit, dtype=torch.bool, device=device)

        # Stage 1 & 2: no-grad coarse-to-fine NeuS importance sampling
        with torch.no_grad():
            inv_s_live = model.inverse_scale()
            c_depths = _stratified_depths(
                near_h,
                far_h,
                self.coarse_samples,
                perturb=perturb,
                generator=generator,
            )
            c_pts = o_hit[:, None, :] + d_hit[:, None, :] * c_depths[:, :, None]
            c_sdf = model.forward_sdf(c_pts.reshape(-1, 3)).reshape(n_hit, -1)
            s1 = torch.minimum(inv_s_live, torch.tensor(64.0, device=device))
            _, c_weights = neus_weights_from_sdf(c_sdf, s1, ones_valid)
            f1_depths = _importance_depths(
                c_depths,
                c_weights,
                self.importance_samples_1,
                perturb=perturb,
                generator=generator,
            )

            m_depths = torch.sort(torch.cat((c_depths, f1_depths), dim=1), dim=1).values
            m_pts = o_hit[:, None, :] + d_hit[:, None, :] * m_depths[:, :, None]
            m_sdf = model.forward_sdf(m_pts.reshape(-1, 3)).reshape(n_hit, -1)
            s2 = torch.minimum(inv_s_live, torch.tensor(128.0, device=device))
            _, m_weights = neus_weights_from_sdf(m_sdf, s2, ones_valid)
            f2_depths = _importance_depths(
                m_depths,
                m_weights,
                self.importance_samples_2,
                perturb=perturb,
                generator=generator,
            )

            # Combine base stratified samples (keeps empty rays differentiable) + fine samples
            base_depths = _stratified_depths(
                near_h,
                far_h,
                self.base_fine_samples,
                perturb=perturb,
                generator=generator,
            )
            final_depths = torch.sort(
                torch.cat((base_depths, f1_depths, f2_depths), dim=1),
                dim=1,
            ).values

        # Differentiable SDF evaluation on all final points
        n_pts_per_ray = final_depths.shape[1]
        final_pts = o_hit[:, None, :] + d_hit[:, None, :] * final_depths[:, :, None]
        flat_pts = final_pts.reshape(-1, 3)
        flat_sdf, flat_geo = model.forward_sdf_and_features(flat_pts)
        sdf_ray = flat_sdf.reshape(n_hit, n_pts_per_ray)
        geo_ray = flat_geo.reshape(n_hit, n_pts_per_ray, -1)

        inv_s = model.inverse_scale()
        _, weights = neus_weights_from_sdf(sdf_ray, inv_s, ones_valid)

        mid_depths = 0.5 * (final_depths[:, :-1] + final_depths[:, 1:])
        silhouette_h = weights.sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        depth_h = (weights * mid_depths).sum(dim=1, keepdim=True)

        # Evaluate 4-point finite-diff normals, Laplacian, and Color ONLY on active intervals
        w_flat = weights.reshape(-1)
        active_mask = w_flat > self.active_weight_threshold
        active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(1)
        if (
            compute_geometry_terms
            and active_indices.numel() > self.max_active_points
        ):
            # Keep the highest-weight surface intervals to bound VRAM and step time
            _, top_pos = torch.topk(
                w_flat[active_indices],
                k=self.max_active_points,
                sorted=False,
            )
            active_indices = active_indices[top_pos]

        n_intervals = n_pts_per_ray - 1
        surface_rgb_h = torch.zeros((n_hit, 3), dtype=torch.float32, device=device)
        normal_h = torch.zeros((n_hit, 3), dtype=torch.float32, device=device)
        pbr_rgb_h = (
            torch.zeros((n_hit, 3), dtype=torch.float32, device=device)
            if use_pbr
            else None
        )
        pbr_alb_h = (
            torch.zeros((n_hit, 3), dtype=torch.float32, device=device)
            if use_pbr
            else None
        )
        pbr_rgh_h = (
            torch.zeros((n_hit, 1), dtype=torch.float32, device=device)
            if use_pbr
            else None
        )
        pbr_mtl_h = (
            torch.zeros((n_hit, 1), dtype=torch.float32, device=device)
            if use_pbr
            else None
        )

        if active_indices.numel() > 0:
            ray_idx = torch.div(active_indices, n_intervals, rounding_mode="floor")
            seg_idx = active_indices - ray_idx * n_intervals
            mid_pts = 0.5 * (
                final_pts[ray_idx, seg_idx] + final_pts[ray_idx, seg_idx + 1]
            )
            mid_geo = 0.5 * (
                geo_ray[ray_idx, seg_idx] + geo_ray[ray_idx, seg_idx + 1]
            )
            mid_sdf_est = 0.5 * (
                sdf_ray[ray_idx, seg_idx] + sdf_ray[ray_idx, seg_idx + 1]
            ).unsqueeze(-1)
            active_w = weights[ray_idx, seg_idx].unsqueeze(-1)

            active_sdf, active_grad, active_laplacian = model.gradient_and_laplacian(
                mid_pts,
                fd_epsilon,
                center_sdf=mid_sdf_est,
            )
            unit_normals = functional.normalize(active_grad, dim=-1, eps=1e-8)
            active_dirs = d_hit[ray_idx]
            active_colors = model.forward_color(
                mid_pts,
                unit_normals,
                active_dirs,
                mid_geo,
            )
            surface_rgb_h.index_add_(0, ray_idx, active_w * active_colors)
            normal_h.index_add_(0, ray_idx, active_w * unit_normals)
            if (
                use_pbr
                and pbr_rgb_h is not None
                and pbr_alb_h is not None
                and pbr_rgh_h is not None
                and pbr_mtl_h is not None
            ):
                p_rgb, p_alb, p_rgh, p_mtl = model.forward_pbr(
                    mid_pts,
                    unit_normals,
                    active_dirs,
                    mid_geo,
                )
                pbr_rgb_h.index_add_(0, ray_idx, active_w * p_rgb)
                pbr_alb_h.index_add_(0, ray_idx, active_w * p_alb)
                pbr_rgh_h.index_add_(0, ray_idx, active_w * p_rgh)
                pbr_mtl_h.index_add_(0, ray_idx, active_w * p_mtl)
        else:
            active_sdf = torch.zeros((0, 1), dtype=torch.float32, device=device)
            active_grad = torch.zeros((0, 3), dtype=torch.float32, device=device)
            active_laplacian = torch.zeros((0, 1), dtype=torch.float32, device=device)
            active_w = torch.zeros((0, 1), dtype=torch.float32, device=device)
            active_dirs = torch.zeros((0, 3), dtype=torch.float32, device=device)

        normal_h = functional.normalize(normal_h, dim=-1, eps=1e-8)
        normal_h = torch.where(
            silhouette_h > 1e-4,
            normal_h,
            torch.zeros_like(normal_h),
        )

        surface_rgb_full[hit_indices] = surface_rgb_h
        silhouette_full[hit_indices] = silhouette_h
        depth_full[hit_indices] = depth_h
        normal_full[hit_indices] = normal_h
        ray_min_sdf_full[hit_indices] = sdf_ray.min(dim=1, keepdim=True).values

        composited_rgb = (
            surface_rgb_full + (1.0 - silhouette_full) * bg
        ).clamp(0.0, 1.0)

        pbr_comp: Tensor | None = None
        if (
            use_pbr
            and pbr_surface_full is not None
            and pbr_albedo_full is not None
            and pbr_rough_full is not None
            and pbr_metal_full is not None
            and pbr_rgb_h is not None
            and pbr_alb_h is not None
            and pbr_rgh_h is not None
            and pbr_mtl_h is not None
        ):
            pbr_surface_full[hit_indices] = pbr_rgb_h
            pbr_albedo_full[hit_indices] = pbr_alb_h
            pbr_rough_full[hit_indices] = pbr_rgh_h
            pbr_metal_full[hit_indices] = pbr_mtl_h
            pbr_comp = (
                pbr_surface_full + (1.0 - silhouette_full) * bg
            ).clamp(0.0, 1.0)

        return NeuralRenderOutput(
            rgb=composited_rgb,
            surface_rgb=surface_rgb_full.clamp(0.0, 1.0),
            silhouette=silhouette_full,
            depth=depth_full,
            normal=normal_full,
            valid=box_valid,
            active_sdf=active_sdf,
            active_grad=active_grad,
            active_laplacian=active_laplacian,
            active_weights=active_w,
            active_ray_dirs=active_dirs,
            ray_min_sdf=ray_min_sdf_full,
            pbr_rgb=pbr_comp,
            pbr_albedo=pbr_albedo_full,
            pbr_roughness=pbr_rough_full,
            pbr_metallic=pbr_metal_full,
        )

    @torch.no_grad()
    def render_image(
        self,
        model: NeuralVariationalSDF,
        origins: Tensor,
        directions: Tensor,
        height: int,
        width: int,
        *,
        background_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
        occupancy: OccupancyGrid | None = None,
        fd_epsilon: float = 0.002,
        chunk_size: int = 4096,
    ) -> dict[str, Tensor]:
        """Render a full view in chunks (rgb, silhouette, depth, normal)."""

        device = origins.device
        total = origins.shape[0]
        bg = torch.tensor(background_color, dtype=torch.float32, device=device)
        rgb_out = torch.empty((total, 3), dtype=torch.float32, device=device)
        sil_out = torch.empty((total, 1), dtype=torch.float32, device=device)
        dep_out = torch.empty((total, 1), dtype=torch.float32, device=device)
        nrm_out = torch.empty((total, 3), dtype=torch.float32, device=device)

        use_pbr = model.pbr_field is not None
        pbr_rgb_out = (
            torch.empty((total, 3), dtype=torch.float32, device=device)
            if use_pbr
            else None
        )
        pbr_alb_out = (
            torch.empty((total, 3), dtype=torch.float32, device=device)
            if use_pbr
            else None
        )
        pbr_rgh_out = (
            torch.empty((total, 1), dtype=torch.float32, device=device)
            if use_pbr
            else None
        )
        pbr_mtl_out = (
            torch.empty((total, 1), dtype=torch.float32, device=device)
            if use_pbr
            else None
        )

        for start in range(0, total, chunk_size):
            stop = min(start + chunk_size, total)
            out = self.render_rays(
                model,
                origins[start:stop],
                directions[start:stop],
                background=bg,
                occupancy=occupancy,
                fd_epsilon=fd_epsilon,
                perturb=False,
                compute_geometry_terms=False,
            )
            rgb_out[start:stop] = out.rgb
            sil_out[start:stop] = out.silhouette
            dep_out[start:stop] = out.depth
            nrm_out[start:stop] = out.normal
            if (
                use_pbr
                and pbr_rgb_out is not None
                and pbr_alb_out is not None
                and pbr_rgh_out is not None
                and pbr_mtl_out is not None
                and out.pbr_rgb is not None
                and out.pbr_albedo is not None
                and out.pbr_roughness is not None
                and out.pbr_metallic is not None
            ):
                pbr_rgb_out[start:stop] = out.pbr_rgb
                pbr_alb_out[start:stop] = out.pbr_albedo
                pbr_rgh_out[start:stop] = out.pbr_roughness
                pbr_mtl_out[start:stop] = out.pbr_metallic

        result = {
            "rgb": rgb_out.reshape(height, width, 3),
            "silhouette": sil_out.reshape(height, width, 1),
            "depth": dep_out.reshape(height, width, 1),
            "normal": nrm_out.reshape(height, width, 3),
        }
        if (
            use_pbr
            and pbr_rgb_out is not None
            and pbr_alb_out is not None
            and pbr_rgh_out is not None
            and pbr_mtl_out is not None
        ):
            result["pbr_rgb"] = pbr_rgb_out.reshape(height, width, 3)
            result["pbr_albedo"] = pbr_alb_out.reshape(height, width, 3)
            result["pbr_roughness"] = pbr_rgh_out.reshape(height, width, 1)
            result["pbr_metallic"] = pbr_mtl_out.reshape(height, width, 1)
        return result
