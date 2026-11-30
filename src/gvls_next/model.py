"""Geometric-initialized neural variational SDF and view-dependent color field."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from gvls.errors import ContractError
from gvls_next.hash_grid import HashGridConfig, HashGridEncoder
from gvls_next.pbr_field import PBRFieldConfig, PBRMaterialAndLightingField

# Regular tetrahedron unit direction vectors for isotropic 4-point finite differences
_TETRA_DIRS = (
    (1.0, -1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (-1.0, 1.0, -1.0),
    (1.0, 1.0, 1.0),
)


def encode_sh_degree3(dirs: Tensor) -> Tensor:
    """Evaluate real spherical harmonics up to degree 3 (16 components)."""

    d = functional.normalize(dirs, dim=-1, eps=1e-8)
    x = d[..., 0]
    y = d[..., 1]
    z = d[..., 2]
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z

    c0 = 0.28209479177387814
    c1 = 0.4886025119029199
    c20 = 1.0925484305920792
    c21 = -1.0925484305920792
    c22 = 0.31539156525252005
    c23 = -1.0925484305920792
    c24 = 0.5462742152960396
    c30 = -0.5900435899266435
    c31 = 2.890611442640554
    c32 = -0.4570457994644658
    c33 = 0.3731763325901154
    c34 = -0.4570457994644658
    c35 = 1.445305721320277
    c36 = -0.5900435899266435

    ones = torch.ones_like(x)
    return torch.stack(
        (
            c0 * ones,
            -c1 * y,
            c1 * z,
            -c1 * x,
            c20 * xy,
            c21 * yz,
            c22 * (3.0 * zz - 1.0),
            c23 * xz,
            c24 * (xx - yy),
            c30 * y * (3.0 * xx - yy),
            c31 * xy * z,
            c32 * y * (5.0 * zz - 1.0),
            c33 * z * (5.0 * zz - 3.0),
            c34 * x * (5.0 * zz - 1.0),
            c35 * z * (xx - yy),
            c36 * x * (xx - 3.0 * yy),
        ),
        dim=-1,
    )


@dataclass(frozen=True, slots=True)
class NeuralSDFConfig:
    """Configuration for NeuralVariationalSDF."""

    hash_grid: HashGridConfig = HashGridConfig()
    sdf_hidden_dim: int = 64
    sdf_num_layers: int = 2
    geo_feature_dim: int = 32
    color_hidden_dim: int = 64
    color_num_layers: int = 2
    init_sphere_radius: float = 0.5
    init_deviation: float = 0.3
    max_inv_s: float = 2000.0
    enable_pbr: bool = False
    pbr_num_sg_lobes: int = 16

    def __post_init__(self) -> None:
        if not 16 <= self.sdf_hidden_dim <= 256:
            raise ContractError("sdf_hidden_dim must lie in [16, 256]")
        if not 1 <= self.sdf_num_layers <= 6:
            raise ContractError("sdf_num_layers must lie in [1, 6]")
        if not 8 <= self.geo_feature_dim <= 128:
            raise ContractError("geo_feature_dim must lie in [8, 128]")
        if not 16 <= self.color_hidden_dim <= 256:
            raise ContractError("color_hidden_dim must lie in [16, 256]")
        if not 1 <= self.color_num_layers <= 6:
            raise ContractError("color_num_layers must lie in [1, 6]")
        if not 0.05 <= self.init_sphere_radius <= 2.0:
            raise ContractError("init_sphere_radius must lie in [0.05, 2.0]")


class NeuralVariationalSDF(nn.Module):
    """Continuous SDF phi(x) (negative inside) + view-dependent radiance c(x,n,d)."""

    bounds: Tensor
    tetra_dirs: Tensor

    def __init__(
        self,
        bounds: Tensor,
        config: NeuralSDFConfig | None = None,
    ) -> None:
        super().__init__()
        if bounds.shape != (2, 3) or bounds.dtype != torch.float32:
            raise ContractError("bounds must be float32[2, 3]")
        self.config = config if config is not None else NeuralSDFConfig()
        self.register_buffer("bounds", bounds.detach().clone())

        tetra = torch.tensor(_TETRA_DIRS, dtype=torch.float32) / math.sqrt(3.0)
        self.register_buffer("tetra_dirs", tetra, persistent=False)

        self.encoder = HashGridEncoder(self.config.hash_grid)

        # Geometric-initialized SDF MLP: [x_norm (3) + hash_feat (D)] -> [sdf (1) + geo_feat (G)]
        sdf_in = 3 + self.encoder.output_dim
        sdf_out = 1 + self.config.geo_feature_dim
        sdf_dims = (
            [sdf_in]
            + [self.config.sdf_hidden_dim] * self.config.sdf_num_layers
            + [sdf_out]
        )
        self.sdf_layers = nn.ModuleList()
        for layer_idx in range(len(sdf_dims) - 1):
            in_d = sdf_dims[layer_idx]
            out_d = sdf_dims[layer_idx + 1]
            linear = nn.Linear(in_d, out_d)
            if layer_idx == len(sdf_dims) - 2:
                # Geometric initialization for negative_inside sphere ||x|| - R
                nn.init.normal_(
                    linear.weight,
                    mean=math.sqrt(math.pi) / math.sqrt(in_d),
                    std=1e-4,
                )
                nn.init.constant_(linear.bias, -self.config.init_sphere_radius)
                # Keep geometry feature head zero-mean
                if out_d > 1:
                    nn.init.normal_(
                        linear.weight[1:],
                        mean=0.0,
                        std=math.sqrt(2.0 / in_d),
                    )
                    nn.init.zeros_(linear.bias[1:])
            elif layer_idx == 0:
                nn.init.zeros_(linear.bias)
                nn.init.zeros_(linear.weight[:, 3:])
                nn.init.normal_(
                    linear.weight[:, :3],
                    mean=0.0,
                    std=math.sqrt(2.0 / out_d),
                )
            else:
                nn.init.zeros_(linear.bias)
                nn.init.normal_(
                    linear.weight,
                    mean=0.0,
                    std=math.sqrt(2.0 / out_d),
                )
            self.sdf_layers.append(linear)

        # Color MLP: [x_norm (3) + normal (3) + SH(dir) (16) + geo_feat (G)] -> [rgb (3)]
        color_in = 3 + 3 + 16 + self.config.geo_feature_dim
        color_dims = (
            [color_in]
            + [self.config.color_hidden_dim] * self.config.color_num_layers
            + [3]
        )
        self.color_layers = nn.ModuleList()
        for layer_idx in range(len(color_dims) - 1):
            linear = nn.Linear(color_dims[layer_idx], color_dims[layer_idx + 1])
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
            nn.init.zeros_(linear.bias)
            self.color_layers.append(linear)

        # Learnable NeuS inverse standard deviation: inv_s = exp(10 * deviation)
        self.deviation = nn.Parameter(
            torch.tensor(self.config.init_deviation, dtype=torch.float32)
        )

        # Optional inverse-rendering PBR material + SG environment lighting field
        self.pbr_field: PBRMaterialAndLightingField | None = (
            PBRMaterialAndLightingField(
                PBRFieldConfig(
                    geo_feature_dim=self.config.geo_feature_dim,
                    num_sg_lobes=self.config.pbr_num_sg_lobes,
                )
            )
            if self.config.enable_pbr
            else None
        )

    @property
    def half_extent(self) -> float:
        return float(0.5 * (self.bounds[1, 0] - self.bounds[0, 0]).item())

    def inverse_scale(self) -> Tensor:
        return torch.exp(10.0 * self.deviation).clamp(1.0, self.config.max_inv_s)

    def normalize_coords(self, points: Tensor) -> tuple[Tensor, Tensor]:
        """Map world points to coords_01 in [0, 1]^3 and coords_m11 in [-1, 1]^3."""

        bmin = self.bounds[0]
        bmax = self.bounds[1]
        coords_01 = (points - bmin) / (bmax - bmin)
        coords_m11 = coords_01 * 2.0 - 1.0
        return coords_01, coords_m11

    def forward_sdf_and_features(self, points: Tensor) -> tuple[Tensor, Tensor]:
        """Return (sdf [N, 1], geo_feat [N, G]) in world-space distance units."""

        coords_01, coords_m11 = self.normalize_coords(points)
        encoded = self.encoder(coords_01)
        h = torch.cat((coords_m11, encoded), dim=-1)
        for layer_idx, layer in enumerate(self.sdf_layers):
            h = layer(h)
            if layer_idx < len(self.sdf_layers) - 1:
                h = functional.softplus(h, beta=100.0)
        # Scale SDF by half_extent so |grad_world(phi)| ~ 1 matches world coordinates
        scale = 0.5 * (self.bounds[1, 0] - self.bounds[0, 0])
        sdf = h[:, :1] * scale
        geo_feat = h[:, 1:]
        return sdf, geo_feat

    def forward_sdf(self, points: Tensor) -> Tensor:
        sdf, _ = self.forward_sdf_and_features(points)
        return sdf

    def gradient_and_laplacian(
        self,
        points: Tensor,
        epsilon: float,
        *,
        center_sdf: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Isotropic 4-point tetrahedral finite-difference gradient and Laplacian.

        Returns (sdf [N,1], gradient [N,3], laplacian [N,1]).
        """

        if epsilon <= 0.0:
            raise ContractError("finite-difference epsilon must be positive")
        n_points = points.shape[0]
        if center_sdf is None:
            center_sdf = self.forward_sdf(points)

        offsets = self.tetra_dirs * float(epsilon)  # [4, 3]
        shifted = (points[:, None, :] + offsets[None, :, :]).reshape(n_points * 4, 3)
        shifted_sdf = self.forward_sdf(shifted).reshape(n_points, 4)

        # Since sum_i k_i k_i^T = (4/3) I for unit tetrahedron vertices k_i,
        # grad(phi) = (3 / (4 * eps)) * sum_i k_i * phi(x + eps * k_i).
        coeff = 3.0 / (4.0 * float(epsilon))
        gradient = coeff * torch.einsum("ni,ij->nj", shifted_sdf, self.tetra_dirs)

        # Discrete Laplacian: (1/4) sum phi(x + eps k_i) - phi(x) = (eps^2 / 6) * Delta phi
        laplacian = (6.0 / (float(epsilon) * float(epsilon))) * (
            shifted_sdf.mean(dim=1, keepdim=True) - center_sdf
        )
        return center_sdf, gradient, laplacian

    def forward_color(
        self,
        points: Tensor,
        normals: Tensor,
        view_dirs: Tensor,
        geo_feat: Tensor,
    ) -> Tensor:
        """Predict sRGB radiance in [0, 1]^3 for surface points."""

        _, coords_m11 = self.normalize_coords(points)
        unit_n = functional.normalize(normals, dim=-1, eps=1e-8)
        sh = encode_sh_degree3(view_dirs)
        h = torch.cat((coords_m11, unit_n, sh, geo_feat), dim=-1)
        for layer_idx, layer in enumerate(self.color_layers):
            h = layer(h)
            if layer_idx < len(self.color_layers) - 1:
                h = functional.relu(h, inplace=True)
        return torch.sigmoid(h)

    @torch.no_grad()
    def query_canonical_albedo(
        self,
        points: Tensor,
        normals: Tensor,
        *,
        chunk_size: int = 32768,
    ) -> Tensor:
        """Query view-averaged front-hemisphere sRGB surface color for CG export."""

        device = self.bounds.device
        unit_n = functional.normalize(normals.to(device), dim=-1, eps=1e-8)
        pts = points.to(device)
        # 5 front-hemisphere viewing directions around -normal (camera looking at surface)
        # In NeRF ray convention, ray_dir points FROM camera TO surface, so head-on is -normal.
        out = torch.empty((pts.shape[0], 3), dtype=torch.float32, device=device)
        for start in range(0, pts.shape[0], chunk_size):
            stop = min(start + chunk_size, pts.shape[0])
            p_chunk = pts[start:stop]
            n_chunk = unit_n[start:stop]
            _, geo = self.forward_sdf_and_features(p_chunk)
            # Construct orthonormal tangent basis around n_chunk
            up = torch.where(
                (n_chunk[:, 2:3].abs() < 0.9),
                torch.tensor([[0.0, 0.0, 1.0]], device=device),
                torch.tensor([[1.0, 0.0, 0.0]], device=device),
            )
            t1 = functional.normalize(torch.cross(up, n_chunk, dim=-1), dim=-1, eps=1e-8)
            t2 = torch.cross(n_chunk, t1, dim=-1)
            # Sample 5 directions at 0 deg and 30 deg off-normal (ray dir = -view_to_cam)
            cos30 = 0.8660254
            sin30 = 0.5
            ray_dirs = (
                -n_chunk,
                -(cos30 * n_chunk + sin30 * t1),
                -(cos30 * n_chunk - sin30 * t1),
                -(cos30 * n_chunk + sin30 * t2),
                -(cos30 * n_chunk - sin30 * t2),
            )
            samples = torch.stack(
                [self.forward_color(p_chunk, n_chunk, d, geo) for d in ray_dirs],
                dim=0,
            )
            # Median across hemisphere suppresses specular highlights for clean albedo
            out[start:stop] = torch.median(samples, dim=0).values
        return out

    def forward_pbr(
        self,
        points: Tensor,
        normals: Tensor,
        ray_dirs: Tensor,
        geo_feat: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (shaded_srgb [N,3], albedo_linear [N,3], roughness [N,1], metallic [N,1])."""

        if self.pbr_field is None:
            raise ContractError("PBR field is not enabled on this model")
        _, coords_m11 = self.normalize_coords(points)
        albedo, roughness, metallic = self.pbr_field.predict_materials(
            coords_m11, geo_feat
        )
        shaded_srgb = self.pbr_field.shade_pbr(
            albedo,
            roughness,
            metallic,
            normals,
            -ray_dirs,
        )
        return shaded_srgb, albedo, roughness, metallic

    @torch.no_grad()
    def query_pbr_attributes(
        self,
        points: Tensor,
        *,
        chunk_size: int = 32768,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Query linear albedo [N,3], roughness [N,1], metallic [N,1] on mesh vertices."""

        if self.pbr_field is None:
            raise ContractError("PBR field is not enabled on this model")
        device = self.bounds.device
        pts = points.to(device)
        n = pts.shape[0]
        albedo_out = torch.empty((n, 3), dtype=torch.float32, device=device)
        rough_out = torch.empty((n, 1), dtype=torch.float32, device=device)
        metal_out = torch.empty((n, 1), dtype=torch.float32, device=device)
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            p_c = pts[start:stop]
            _, coords_m11 = self.normalize_coords(p_c)
            _, geo = self.forward_sdf_and_features(p_c)
            a, r, m = self.pbr_field.predict_materials(coords_m11, geo)
            albedo_out[start:stop] = a
            rough_out[start:stop] = r
            metal_out[start:stop] = m
        return albedo_out, rough_out, metal_out
