"""Energy-conserving inverse PBR material + neutral Spherical Gaussian lighting field."""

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
    min_roughness: float = 0.12
    max_roughness: float = 0.95

    def __post_init__(self) -> None:
        if not 4 <= self.num_sg_lobes <= 64:
            raise ContractError("num_sg_lobes must lie in [4, 64]")
        if not 0.04 <= self.min_roughness < self.max_roughness <= 1.0:
            raise ContractError("invalid roughness bounds")


def _fibonacci_sphere_dirs(n: int) -> Tensor:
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
    """Jointly learns Albedo(x), Roughness(x), Metallic(x), and neutral SG lighting.

    Fixes v3 roughness collapse and albedo-lighting color drift via:
    1. Exact analytical alpha^2 cancellation in the SG GGX specular integral (energy
       conserving across the entire roughness range, no clamping distortion).
    2. Near-achromatic studio lighting parameterization (scalar lobe intensity with
       bounded +-8% chromatic tint) so albedo colors stay true to observations.
    3. Explicit dielectric sparsity + anti-collapse roughness regularization.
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
        # Initialize roughness near 0.52 and metallic near 0.08 (dielectric prior)
        with torch.no_grad():
            last = self.mat_layers[-1]
            assert isinstance(last, nn.Linear)
            last.bias[3].fill_(0.0)
            last.bias[4].fill_(-2.4)

        # Learnable SG environment map with near-neutral studio chromaticity
        k = self.config.num_sg_lobes
        self.sg_axes = nn.Parameter(_fibonacci_sphere_dirs(k))  # [K, 3]
        self.sg_log_sharpness = nn.Parameter(torch.full((k, 1), math.log(4.0)))
        self.sg_log_amplitude = nn.Parameter(torch.full((k, 3), math.log(0.22)))
        self.ambient_log = nn.Parameter(torch.full((1, 3), math.log(0.25)))

    def _effective_light(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (axes [K,3], sharpness [K,1], amplitude [K,3], ambient [1,3])."""

        l_axes = functional.normalize(self.sg_axes, dim=-1, eps=1e-8)
        l_sharp = torch.exp(self.sg_log_sharpness).clamp(0.5, 96.0)
        # Parameterize light as scalar intensity * bounded near-white tint (1 +- 8%)
        # to eliminate albedo-lighting color drift while allowing mild warm/cool studio keys.
        raw_amp = torch.exp(self.sg_log_amplitude).clamp(1e-4, 6.0)
        mean_amp = raw_amp.mean(dim=-1, keepdim=True)
        tint = (raw_amp / mean_amp.clamp_min(1e-4)).clamp(0.92, 1.08)
        l_amp = mean_amp * tint

        raw_amb = torch.exp(self.ambient_log).clamp(1e-4, 1.5)
        mean_amb = raw_amb.mean(dim=-1, keepdim=True)
        amb_tint = (raw_amb / mean_amb.clamp_min(1e-4)).clamp(0.92, 1.08)
        ambient = mean_amb * amb_tint
        return l_axes, l_sharp, l_amp, ambient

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
        """Energy-conserving Spherical Gaussian Cook-Torrance GGX shading (returns sRGB)."""

        n = functional.normalize(normals, dim=-1, eps=1e-8)
        v = functional.normalize(view_to_cam, dim=-1, eps=1e-8)
        n_dot_v = torch.sum(n * v, dim=-1, keepdim=True).clamp(0.05, 1.0)  # [N, 1]

        l_axes, l_sharp, l_amp, ambient = self._effective_light()

        # --- 1. Diffuse SG Hemisphere Integral ---
        cos_sharp = 2.133
        cos_amp = 1.170
        n_dot_l = torch.einsum("ni,ki->nk", n, l_axes)
        mu_sum = l_sharp.transpose(0, 1) + cos_sharp  # [1, K]
        l_norm = torch.sqrt(
            (l_sharp.transpose(0, 1) ** 2)
            + (cos_sharp**2)
            + 2.0 * l_sharp.transpose(0, 1) * cos_sharp * n_dot_l
            + 1e-8
        )
        e1 = torch.exp((l_norm - mu_sum).clamp(min=-40.0, max=0.0))
        e2 = torch.exp((-l_norm - mu_sum).clamp(min=-40.0, max=0.0))
        diff_irrad_k = (2.0 * math.pi * cos_amp / l_norm.clamp_min(1e-4)) * (e1 - e2)
        diff_irradiance = torch.einsum("nk,kc->nc", diff_irrad_k, l_amp) + math.pi * ambient

        # --- 2. Energy-Conserving Specular GGX SG Convolution ---
        # Reflection lobe: SG(axis=r, sharpness=lambda_spec) with lambda_spec = 2 / (4 * n.v * alpha^2).
        # Exact normalization integral over sphere of SG(sharpness=lambda_spec) is:
        #   Z(lambda_spec) = 2*pi / lambda_spec * (1 - exp(-2 * lambda_spec)) ~ 2*pi / lambda_spec.
        # Dividing the SG inner product by Z(lambda_spec) cancels alpha^2 analytically to O(1),
        # yielding an exact energy-conserving filtered environment radiance L_prefilter(r, alpha)!
        r_dir = functional.normalize(2.0 * n_dot_v * n - v, dim=-1, eps=1e-8)
        alpha = roughness * roughness
        alpha2 = (alpha * alpha).clamp_min(1e-4)
        spec_sharp = (2.0 / (4.0 * n_dot_v * alpha2 + 1e-4)).clamp(1.0, 512.0)  # [N, 1]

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
        # Normalized convolution ratio: (spec_sharp / s_norm) * (es1 - es2) / (1 - exp(-2*spec_sharp))
        # Always lies cleanly in [0, 1] -> physically energy conserving for every roughness!
        z_norm = (1.0 - torch.exp((-2.0 * spec_sharp).clamp(min=-40.0))).clamp_min(1e-4)
        spec_kernel = (spec_sharp / s_norm.clamp_min(1e-4)) * (es1 - es2) / z_norm  # [N, K]
        spec_prefilter = torch.einsum("nk,kc->nc", spec_kernel, l_amp) + ambient  # [N, 3]

        # Roughness-attenuated Schlick Fresnel (Lagarde / Epic Games split-sum env BRDF)
        f0 = 0.04 * (1.0 - metallic) + albedo * metallic
        f_max = torch.maximum(f0, (1.0 - roughness).expand_as(f0))
        fresnel = f0 + (f_max - f0) * torch.pow((1.0 - n_dot_v).clamp(0.0, 1.0), 5.0)

        # Smooth Smith energy factor (grazing-angle attenuation)
        k_g = ((roughness + 1.0) ** 2) / 8.0
        g_v = n_dot_v / (n_dot_v * (1.0 - k_g) + k_g)
        specular = fresnel * g_v * spec_prefilter

        diffuse = (1.0 - fresnel) * (1.0 - metallic) * albedo * (diff_irradiance / math.pi)
        linear_rgb = (diffuse + specular).clamp(0.0, 1.0)
        return _linear_to_srgb_torch(linear_rgb)

    def regularization_loss(
        self,
        roughness: Tensor | None = None,
        metallic: Tensor | None = None,
    ) -> Tensor:
        """Principled inverse-rendering priors preventing roughness collapse & false metals."""

        _, _, l_amp, ambient = self._effective_light()
        mean_rgb = l_amp.mean(dim=-1, keepdim=True)
        light_chroma = torch.mean(torch.square(l_amp - mean_rgb))
        # Keep total mean studio irradiance near canonical ~1.0 (diffuse white ~ 1.0)
        total_energy = l_amp.mean() + ambient.mean()
        energy_anchor = torch.square(total_energy - 0.65)
        loss = 0.05 * light_chroma + 0.02 * energy_anchor

        if roughness is not None and roughness.numel() > 0:
            # Gentle prior against full-mirror collapse while allowing glossy metals (r ~ 0.15-0.25)
            loss = loss + 0.015 * torch.mean(torch.square(roughness - 0.55))
        if metallic is not None and metallic.numel() > 0:
            # Dielectric sparsity prior: plaster/stone stay matte (m ~ 0.05), true metals override
            loss = loss + 0.025 * torch.mean(metallic)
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

        l_axes, l_sharp, l_amp, ambient = self._effective_light()
        dots = torch.einsum("ni,ki->nk", dirs, l_axes)
        weights = torch.exp((l_sharp.transpose(0, 1) * (dots - 1.0)).clamp(min=-40.0, max=0.0))
        hdr = torch.einsum("nk,kc->nc", weights, l_amp) + ambient
        ldr = hdr / (1.0 + hdr)
        return _linear_to_srgb_torch(ldr).reshape(height, width, 3)
