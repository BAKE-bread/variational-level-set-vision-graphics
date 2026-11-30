"""Physically-based inverse rendering field: PBR materials + Spherical Gaussian lighting."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from gvls.errors import ContractError


@dataclass(frozen=True, slots=True)
class PBRFieldConfig:
    """Configuration for spatially-varying PBR material + SG environment lighting."""

    geo_feature_dim: int = 32
    hidden_dim: int = 64
    num_layers: int = 2
    num_sg_lobes: int = 16
    min_roughness: float = 0.08
    max_roughness: float = 0.96

    def __post_init__(self) -> None:
        if not 4 <= self.num_sg_lobes <= 64:
            raise ContractError("num_sg_lobes must lie in [4, 64]")
        if not 0.02 <= self.min_roughness < self.max_roughness <= 1.0:
            raise ContractError("invalid roughness bounds")


def _fibonacci_sphere_dirs(n: int) -> Tensor:
    """Deterministic uniform directions on S^2 via Fibonacci spiral."""

    idx = torch.arange(n, dtype=torch.float32) + 0.5
    phi = torch.acos(1.0 - 2.0 * idx / float(n))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    x = torch.sin(phi) * torch.cos(theta)
    y = torch.sin(phi) * torch.sin(theta)
    z = torch.cos(phi)
    return torch.stack((x, y, z), dim=-1)


def _linear_to_srgb_torch(linear: Tensor) -> Tensor:
    lin = linear.clamp(0.0, 1.0)
    return torch.where(
        lin <= 0.0031308,
        12.92 * lin,
        1.055 * torch.pow(lin.clamp_min(1e-8), 1.0 / 2.4) - 0.055,
    ).clamp(0.0, 1.0)


class PBRMaterialAndLightingField(nn.Module):
    """Jointly learns Albedo(x), Roughness(x), Metallic(x), and 16-lobe SG lighting.

    Uses analytic Spherical Gaussian (SG) Cook-Torrance GGX integration (PhySG /
    InvRender style) so specular highlights are physically tied to the SDF normal,
    simultaneously breaking shape-radiance ambiguity AND yielding true relightable
    CG PBR assets.
    """

    def __init__(self, config: PBRFieldConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else PBRFieldConfig()
        in_dim = 3 + self.config.geo_feature_dim
        dims = [in_dim] + [self.config.hidden_dim] * self.config.num_layers + [5]
        self.mat_layers = nn.ModuleList()
        for i in range(len(dims) - 1):
            layer = nn.Linear(dims[i], dims[i + 1])
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
            self.mat_layers.append(layer)
        # Initialize roughness around 0.5 and metallic around 0.1 (dielectric prior)
        with torch.no_grad():
            last = self.mat_layers[-1]
            assert isinstance(last, nn.Linear)
            last.bias[3].fill_(0.0)
            last.bias[4].fill_(-2.0)

        # Learnable Spherical Gaussian environment map:
        # L(w) = sum_k mu_k * exp(lambda_k * (dot(w, xi_k) - 1))
        k = self.config.num_sg_lobes
        self.sg_axes = nn.Parameter(_fibonacci_sphere_dirs(k))  # [K, 3]
        self.sg_log_sharpness = nn.Parameter(torch.full((k, 1), math.log(4.0)))
        self.sg_log_amplitude = nn.Parameter(torch.full((k, 3), math.log(0.45)))
        self.ambient_log = nn.Parameter(torch.full((1, 3), math.log(0.18)))

    def predict_materials(
        self,
        coords_m11: Tensor,
        geo_feat: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Predict linear albedo [N,3], roughness [N,1], metallic [N,1]."""

        h = torch.cat((coords_m11, geo_feat), dim=-1)
        for idx, layer in enumerate(self.mat_layers):
            h = layer(h)
            if idx < len(self.mat_layers) - 1:
                h = functional.relu(h, inplace=True)
        albedo = torch.sigmoid(h[:, :3])
        r_min = self.config.min_roughness
        r_max = self.config.max_roughness
        roughness = r_min + (r_max - r_min) * torch.sigmoid(h[:, 3:4])
        metallic = torch.sigmoid(h[:, 4:5])
        return albedo, roughness, metallic

    def shade_pbr(
        self,
        albedo: Tensor,  # [N, 3] linear
        roughness: Tensor,  # [N, 1]
        metallic: Tensor,  # [N, 1]
        normals: Tensor,  # [N, 3] unit outward
        view_to_cam: Tensor,  # [N, 3] unit vector from surface to camera (-ray_dir)
    ) -> Tensor:
        """Evaluate analytic Spherical Gaussian Cook-Torrance GGX shading (returns sRGB)."""

        n = functional.normalize(normals, dim=-1, eps=1e-8)
        v = functional.normalize(view_to_cam, dim=-1, eps=1e-8)
        n_dot_v = torch.sum(n * v, dim=-1, keepdim=True).clamp(1e-4, 1.0)  # [N, 1]

        # SG light parameters
        l_axes = functional.normalize(self.sg_axes, dim=-1, eps=1e-8)  # [K, 3]
        l_sharp = torch.exp(self.sg_log_sharpness).clamp(0.5, 128.0)  # [K, 1]
        l_amp = torch.exp(self.sg_log_amplitude).clamp(1e-4, 15.0)  # [K, 3]
        ambient = torch.exp(self.ambient_log).clamp(1e-4, 2.0)  # [1, 3]

        # --- Diffuse SG Hemisphere Integral (Xu et al. / PhySG closed-form approx) ---
        # Clamped cosine lobe approx as SG(axis=n, sharpness=2.133, amplitude=1.170)
        cos_sharp = 2.133
        cos_amp = 1.170
        # Dot between surface normal [N, 1, 3] and light axes [1, K, 3] -> [N, K]
        n_dot_l = torch.einsum("ni,ki->nk", n, l_axes)
        # Product of two SGs integrated over sphere
        mu_sum = l_sharp.transpose(0, 1) + cos_sharp  # [1, K]
        l_norm_vec = torch.sqrt(
            (l_sharp.transpose(0, 1) ** 2)
            + (cos_sharp**2)
            + 2.0 * l_sharp.transpose(0, 1) * cos_sharp * n_dot_l
            + 1e-8
        )  # [N, K]
        # Analytic SG inner product: 2*pi * (exp(u) - exp(-u)) / u * exp(u - mu_sum)
        # Rewrite stably: 2*pi / l_norm * (exp(l_norm - mu_sum) - exp(-l_norm - mu_sum))
        e1 = torch.exp((l_norm_vec - mu_sum).clamp(min=-40.0, max=0.0))
        e2 = torch.exp((-l_norm_vec - mu_sum).clamp(min=-40.0, max=0.0))
        diff_irrad_k = (2.0 * math.pi * cos_amp / l_norm_vec.clamp_min(1e-4)) * (e1 - e2)
        diff_irradiance = torch.einsum("nk,kc->nc", diff_irrad_k, l_amp) + ambient  # [N, 3]

        # --- Specular GGX SG Convolution ---
        # Reflection direction r = 2 (n.v) n - v
        r_dir = functional.normalize(2.0 * n_dot_v * n - v, dim=-1, eps=1e-8)  # [N, 3]
        alpha = roughness * roughness  # [N, 1]
        alpha2 = (alpha * alpha).clamp_min(1e-4)
        # Spherical warp of NDF SG into reflection direction: lambda_spec = 2 / (4 * n.v * alpha^2)
        spec_sharp = (2.0 / (4.0 * n_dot_v * alpha2 + 1e-4)).clamp(1.0, 256.0)  # [N, 1]
        spec_amp = 1.0 / (math.pi * alpha2).clamp_min(1e-4)  # [N, 1]

        r_dot_l = torch.einsum("ni,ki->nk", r_dir, l_axes)  # [N, K]
        mu_s = l_sharp.transpose(0, 1) + spec_sharp  # [N, K]
        s_norm = torch.sqrt(
            (l_sharp.transpose(0, 1) ** 2)
            + (spec_sharp**2)
            + 2.0 * l_sharp.transpose(0, 1) * spec_sharp * r_dot_l
            + 1e-8
        )
        es1 = torch.exp((s_norm - mu_s).clamp(min=-40.0, max=0.0))
        es2 = torch.exp((-s_norm - mu_s).clamp(min=-40.0, max=0.0))
        spec_int_k = (2.0 * math.pi / s_norm.clamp_min(1e-4)) * (es1 - es2)  # [N, K]
        spec_irrad = torch.einsum("nk,kc->nc", spec_int_k, l_amp)  # [N, 3]

        # Fresnel + Smith G2 evaluated at dominant half-vector ~ n (split-sum approx)
        f0 = 0.04 * (1.0 - metallic) + albedo * metallic
        fresnel = f0 + (1.0 - f0) * torch.pow((1.0 - n_dot_v).clamp(0.0, 1.0), 5.0)
        k_g = ((roughness + 1.0) ** 2) / 8.0
        g_v = n_dot_v / (n_dot_v * (1.0 - k_g) + k_g)
        g2 = g_v * g_v
        # Normalized Cook-Torrance specular lobe
        spec_weight = (spec_amp * fresnel * g2 / (4.0 * n_dot_v + 1e-4)).clamp(max=4.0)
        specular = (spec_weight * spec_irrad) / (2.0 * math.pi)

        diffuse = (1.0 - fresnel) * (1.0 - metallic) * albedo * (diff_irradiance / math.pi)
        linear_rgb = (diffuse + specular).clamp(0.0, 1.0)
        return _linear_to_srgb_torch(linear_rgb)

    def regularization_loss(self, roughness: Tensor | None = None) -> Tensor:
        """White-light chromaticity prior + anti-collapse roughness regularization.

        Mitigates albedo-lighting color drift and roughness collapse in inverse PBR.
        """

        l_amp = torch.exp(self.sg_log_amplitude).clamp(1e-4, 15.0)  # [K, 3]
        mean_rgb = l_amp.mean(dim=-1, keepdim=True)
        # Encourage near-achromatic (neutral white) environment lobes
        light_chroma = torch.mean(torch.square(l_amp - mean_rgb))
        # Mild energy anchor keeping mean lobe irradiance near unit scale
        light_energy = torch.mean(torch.square(mean_rgb - 0.6))
        loss = 0.05 * light_chroma + 0.01 * light_energy
        if roughness is not None and roughness.numel() > 0:
            # Soft barrier against full-mirror collapse (r -> min_roughness)
            loss = loss + 0.02 * torch.mean(
                torch.square(functional.relu(0.18 - roughness))
            )
        return loss

    @torch.no_grad()
    def render_env_map(self, height: int = 128, width: int = 256) -> Tensor:
        """Render equirectangular sRGB preview of the learned HDR SG environment map."""

        device = self.sg_axes.device
        v = torch.linspace(0.0, math.pi, height, device=device)
        u = torch.linspace(-math.pi, math.pi, width, device=device)
        theta, phi = torch.meshgrid(v, u, indexing="ij")
        dirs = torch.stack(
            (
                torch.sin(theta) * torch.cos(phi),
                torch.sin(theta) * torch.sin(phi),
                torch.cos(theta),
            ),
            dim=-1,
        ).reshape(-1, 3)

        l_axes = functional.normalize(self.sg_axes, dim=-1, eps=1e-8)
        l_sharp = torch.exp(self.sg_log_sharpness).clamp(0.5, 128.0).transpose(0, 1)
        l_amp = torch.exp(self.sg_log_amplitude).clamp(1e-4, 15.0)
        ambient = torch.exp(self.ambient_log).clamp(1e-4, 2.0)

        dots = torch.einsum("ni,ki->nk", dirs, l_axes)
        weights = torch.exp((l_sharp * (dots - 1.0)).clamp(min=-40.0, max=0.0))
        hdr = torch.einsum("nk,kc->nc", weights, l_amp) + ambient
        # Reinhard tone mapping for visualization
        ldr = hdr / (1.0 + hdr)
        return _linear_to_srgb_torch(ldr).reshape(height, width, 3)
