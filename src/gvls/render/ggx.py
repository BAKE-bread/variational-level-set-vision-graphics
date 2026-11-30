"""Differentiable Cook--Torrance GGX shading for NeuS render results."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
import yaml  # type: ignore[import-untyped]
from torch import Tensor

from gvls.errors import ContractError, NumericalError
from gvls.render.contracts import RenderBatch, TorchRayBundle

_ROOT_KEYS = frozenset({"schema_version", "material", "light", "background_color"})
_MATERIAL_KEYS = frozenset({"base_color", "roughness", "metallic"})
_LIGHT_KEYS_V1 = frozenset(
    {"direction_to_light", "color", "intensity", "ambient_intensity"}
)
_LIGHT_KEYS_V2 = _LIGHT_KEYS_V1 | {"gltf_intensity_lux"}


def _finite_triplet(
    value: object,
    name: str,
    *,
    lower: float,
    upper: float,
) -> tuple[float, float, float]:
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(
            not isinstance(item, (int, float))
            or isinstance(item, bool)
            or not math.isfinite(float(item))
            or not lower <= float(item) <= upper
            for item in value
        )
    ):
        raise ContractError(
            f"{name} must contain three finite values in [{lower},{upper}]"
        )
    return (float(value[0]), float(value[1]), float(value[2]))


def _finite_scalar(
    value: object,
    name: str,
    *,
    lower: float,
    upper: float,
) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or not lower <= float(value) <= upper
    ):
        raise ContractError(f"{name} must lie in [{lower},{upper}]")
    return float(value)


@dataclass(frozen=True, slots=True)
class GGXMaterial:
    base_color: tuple[float, float, float]
    roughness: float
    metallic: float

    def __post_init__(self) -> None:
        if (
            not isinstance(self.base_color, tuple)
            or len(self.base_color) != 3
            or any(
                not isinstance(value, float)
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
                for value in self.base_color
            )
        ):
            raise ContractError("base_color must be a float triplet in [0,1]")
        if (
            not isinstance(self.roughness, float)
            or not math.isfinite(self.roughness)
            or not 0.04 <= self.roughness <= 1.0
        ):
            raise ContractError("roughness must lie in [0.04,1]")
        if (
            not isinstance(self.metallic, float)
            or not math.isfinite(self.metallic)
            or not 0.0 <= self.metallic <= 1.0
        ):
            raise ContractError("metallic must lie in [0,1]")


@dataclass(frozen=True, slots=True)
class DirectionalLight:
    direction_to_light: tuple[float, float, float]
    color: tuple[float, float, float]
    intensity: float
    ambient_intensity: float
    gltf_intensity_lux: float | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.direction_to_light, tuple)
            or len(self.direction_to_light) != 3
            or any(not isinstance(value, float) for value in self.direction_to_light)
            or not all(math.isfinite(value) for value in self.direction_to_light)
            or math.sqrt(sum(value * value for value in self.direction_to_light))
            <= 1e-8
        ):
            raise ContractError("direction_to_light must be a finite non-zero triplet")
        if (
            not isinstance(self.color, tuple)
            or len(self.color) != 3
            or any(
                not isinstance(value, float)
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
                for value in self.color
            )
        ):
            raise ContractError("light color must be a float triplet in [0,1]")
        if (
            not isinstance(self.intensity, float)
            or not math.isfinite(self.intensity)
            or not 0.0 < self.intensity <= 100.0
        ):
            raise ContractError("light intensity must lie in (0,100]")
        if (
            not isinstance(self.ambient_intensity, float)
            or not math.isfinite(self.ambient_intensity)
            or not 0.0 <= self.ambient_intensity <= 1.0
        ):
            raise ContractError("ambient intensity must lie in [0,1]")
        if self.gltf_intensity_lux is not None and (
            not isinstance(self.gltf_intensity_lux, float)
            or not math.isfinite(self.gltf_intensity_lux)
            or not 0.0 < self.gltf_intensity_lux <= 1e7
        ):
            raise ContractError("glTF directional illuminance must lie in (0,1e7] lux")

    @property
    def export_intensity_lux(self) -> float:
        """Return physical glTF illuminance, retaining legacy constructor behavior."""

        return (
            self.intensity
            if self.gltf_intensity_lux is None
            else self.gltf_intensity_lux
        )


@dataclass(frozen=True, slots=True)
class GGXStyle:
    material: GGXMaterial
    light: DirectionalLight
    background_color: tuple[float, float, float]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.background_color, tuple)
            or len(self.background_color) != 3
            or any(
                not isinstance(value, float)
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
                for value in self.background_color
            )
        ):
            raise ContractError("background_color must be a float triplet in [0,1]")


@dataclass(frozen=True, slots=True)
class ShadedBatch:
    surface_rgba: Tensor
    composited_rgb: Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.surface_rgba, Tensor) or not isinstance(
            self.composited_rgb, Tensor
        ):
            raise ContractError("shaded outputs must be torch.Tensor")
        count = self.surface_rgba.shape[0]
        if self.surface_rgba.shape != (count, 4) or self.composited_rgb.shape != (
            count,
            3,
        ):
            raise ContractError("surface_rgba must be [N,4] and composited_rgb [N,3]")
        if (
            self.surface_rgba.dtype != torch.float32
            or self.composited_rgb.dtype != torch.float32
            or self.surface_rgba.device != self.composited_rgb.device
        ):
            raise ContractError(
                "shaded outputs must share one device and float32 dtype"
            )
        if not bool(torch.isfinite(self.surface_rgba).all()) or not bool(
            torch.isfinite(self.composited_rgb).all()
        ):
            raise NumericalError("shaded output contains NaN or Inf")
        if bool(
            torch.any((self.surface_rgba < 0.0) | (self.surface_rgba > 1.0))
        ) or bool(torch.any((self.composited_rgb < 0.0) | (self.composited_rgb > 1.0))):
            raise NumericalError("shaded output lies outside [0,1]")


def linear_rgb_to_srgb(linear_rgb: Tensor) -> Tensor:
    """Encode finite linear float32 RGB values for PNG display."""

    if (
        not isinstance(linear_rgb, Tensor)
        or linear_rgb.dtype != torch.float32
        or linear_rgb.ndim < 1
        or linear_rgb.shape[-1] != 3
    ):
        raise ContractError("linear_rgb must be float32[...,3]")
    if not bool(torch.isfinite(linear_rgb).all()):
        raise NumericalError("linear_rgb contains NaN or Inf")
    if bool(torch.any((linear_rgb < 0.0) | (linear_rgb > 1.0))):
        raise NumericalError("linear_rgb lies outside [0,1]")
    encoded = torch.where(
        linear_rgb <= 0.0031308,
        12.92 * linear_rgb,
        1.055 * torch.pow(linear_rgb, 1.0 / 2.4) - 0.055,
    )
    return encoded.clamp(0.0, 1.0)


def _mapping(value: object, name: str, keys: frozenset[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or frozenset(value) != keys:
        raise ContractError(f"{name} fields do not match the fixed schema")
    return value


def load_ggx_style(path: Path | str) -> GGXStyle:
    """Load the sole strict YAML schema used by both tensor and GLB rendering."""

    try:
        value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ContractError("cannot read material configuration") from exc
    root = _mapping(value, "material configuration", _ROOT_KEYS)
    schema_version = root["schema_version"]
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version not in {1, 2}
    ):
        raise ContractError("material schema_version must equal 1 or 2")
    material = _mapping(root["material"], "material", _MATERIAL_KEYS)
    light = _mapping(
        root["light"],
        "light",
        _LIGHT_KEYS_V1 if schema_version == 1 else _LIGHT_KEYS_V2,
    )
    return GGXStyle(
        material=GGXMaterial(
            base_color=_finite_triplet(
                material["base_color"],
                "base_color",
                lower=0.0,
                upper=1.0,
            ),
            roughness=_finite_scalar(
                material["roughness"],
                "roughness",
                lower=0.04,
                upper=1.0,
            ),
            metallic=_finite_scalar(
                material["metallic"],
                "metallic",
                lower=0.0,
                upper=1.0,
            ),
        ),
        light=DirectionalLight(
            direction_to_light=_finite_triplet(
                light["direction_to_light"],
                "direction_to_light",
                lower=-1.0,
                upper=1.0,
            ),
            color=_finite_triplet(
                light["color"],
                "light color",
                lower=0.0,
                upper=1.0,
            ),
            intensity=_finite_scalar(
                light["intensity"],
                "light intensity",
                lower=1e-8,
                upper=100.0,
            ),
            ambient_intensity=_finite_scalar(
                light["ambient_intensity"],
                "ambient intensity",
                lower=0.0,
                upper=1.0,
            ),
            gltf_intensity_lux=(
                None
                if schema_version == 1
                else _finite_scalar(
                    light["gltf_intensity_lux"],
                    "glTF directional illuminance",
                    lower=1e-8,
                    upper=1e7,
                )
            ),
        ),
        background_color=_finite_triplet(
            root["background_color"],
            "background_color",
            lower=0.0,
            upper=1.0,
        ),
    )


def shade_ggx(
    normal: Tensor,
    view_direction: Tensor,
    material: GGXMaterial,
    light: DirectionalLight,
) -> Tensor:
    """Evaluate one direct-light Cook--Torrance GGX lobe plus fixed ambient."""

    if (
        not isinstance(normal, Tensor)
        or not isinstance(view_direction, Tensor)
        or normal.dtype != torch.float32
        or view_direction.dtype != torch.float32
        or normal.shape != view_direction.shape
        or normal.ndim != 2
        or normal.shape[1] != 3
        or normal.shape[0] == 0
    ):
        raise ContractError("normal and view_direction must be float32[N,3]")
    if normal.device != view_direction.device:
        raise ContractError("normal and view_direction must reside on one device")
    if not bool(torch.isfinite(normal).all()) or not bool(
        torch.isfinite(view_direction).all()
    ):
        raise NumericalError("GGX direction contains NaN or Inf")
    normal_length = torch.linalg.vector_norm(normal, dim=1)
    view_length = torch.linalg.vector_norm(view_direction, dim=1)
    if bool(torch.any(normal_length <= 1e-8)) or bool(torch.any(view_length <= 1e-8)):
        raise ContractError("GGX directions must be non-zero")

    n = functional.normalize(normal, dim=1, eps=1e-8)
    v = functional.normalize(view_direction, dim=1, eps=1e-8)
    light_direction = torch.tensor(
        light.direction_to_light,
        dtype=torch.float32,
        device=normal.device,
    )
    light_direction = functional.normalize(light_direction, dim=0, eps=1e-8)
    light_batch = light_direction[None, :].expand_as(n)
    half_vector = functional.normalize(v + light_batch, dim=1, eps=1e-8)
    n_dot_l = torch.sum(n * light_batch, dim=1, keepdim=True).clamp(0.0, 1.0)
    n_dot_v = torch.sum(n * v, dim=1, keepdim=True).clamp(0.0, 1.0)
    n_dot_h = torch.sum(n * half_vector, dim=1, keepdim=True).clamp(0.0, 1.0)
    v_dot_h = torch.sum(v * half_vector, dim=1, keepdim=True).clamp(0.0, 1.0)

    base_color = torch.tensor(
        material.base_color,
        dtype=torch.float32,
        device=normal.device,
    )[None, :]
    metallic = material.metallic
    f0 = 0.04 * (1.0 - metallic) + base_color * metallic
    fresnel = f0 + (1.0 - f0) * torch.pow(1.0 - v_dot_h, 5)
    alpha = material.roughness * material.roughness
    alpha_squared = alpha * alpha
    distribution_denominator = math.pi * torch.square(
        n_dot_h * n_dot_h * (alpha_squared - 1.0) + 1.0
    )
    distribution = alpha_squared / distribution_denominator.clamp_min(1e-8)
    k = ((material.roughness + 1.0) ** 2) / 8.0
    geometry_v = n_dot_v / (n_dot_v * (1.0 - k) + k)
    geometry_l = n_dot_l / (n_dot_l * (1.0 - k) + k)
    geometry = geometry_v * geometry_l
    specular = (
        distribution * geometry * fresnel / (4.0 * n_dot_v * n_dot_l).clamp_min(1e-8)
    )
    diffuse = (1.0 - fresnel) * (1.0 - metallic) * base_color / math.pi
    light_color = torch.tensor(
        light.color,
        dtype=torch.float32,
        device=normal.device,
    )[None, :]
    direct = (diffuse + specular) * light_color * light.intensity * n_dot_l
    ambient = light.ambient_intensity * base_color
    result = (direct + ambient).clamp(0.0, 1.0)
    if not bool(torch.isfinite(result).all()):
        raise NumericalError("GGX result contains NaN or Inf")
    return result


def shade_render_batch(
    render: RenderBatch,
    rays: TorchRayBundle,
    style: GGXStyle,
) -> ShadedBatch:
    """Shade NeuS normals and composite their soft silhouette over a fixed background."""

    if render.silhouette.shape[0] != rays.ray_count:
        raise ContractError("render and ray counts do not match")
    hit = render.silhouette[:, 0] > 1e-4
    safe_normal = torch.where(
        hit[:, None],
        render.normal,
        torch.tensor(
            [0.0, 0.0, 1.0],
            dtype=torch.float32,
            device=render.normal.device,
        )[None, :],
    )
    surface_rgb = shade_ggx(
        safe_normal,
        -rays.direction,
        style.material,
        style.light,
    )
    surface_rgb = torch.where(hit[:, None], surface_rgb, torch.zeros_like(surface_rgb))
    alpha = render.silhouette
    background = torch.tensor(
        style.background_color,
        dtype=torch.float32,
        device=render.normal.device,
    )[None, :]
    composited = surface_rgb * alpha + background * (1.0 - alpha)
    return ShadedBatch(
        surface_rgba=torch.cat((surface_rgb, alpha), dim=1).clamp(0.0, 1.0),
        composited_rgb=composited.clamp(0.0, 1.0),
    )
