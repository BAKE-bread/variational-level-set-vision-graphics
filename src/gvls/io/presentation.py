"""Strict configuration contract for the Blender release presentation layer."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gvls.errors import ContractError

_ROOT_KEYS = frozenset(
    {"schema_version", "render", "camera", "world", "ground", "lights", "turntable"}
)
_RENDER_KEYS = frozenset(
    {
        "resolution",
        "samples",
        "minimum_mean_linear_luminance",
        "maximum_mean_linear_luminance",
        "minimum_luminance_span",
    }
)
_CAMERA_KEYS = frozenset(
    {"focal_length_mm", "azimuth_degrees", "elevation_degrees", "framing_margin"}
)
_WORLD_KEYS = frozenset({"color", "strength"})
_GROUND_KEYS = frozenset(
    {"color", "roughness", "radius_factor", "thickness_factor"}
)
_LIGHT_KEYS = frozenset({"name", "offset", "color", "energy", "size_factor"})
_TURNTABLE_KEYS = frozenset({"frames", "fps"})
_LIGHT_NAMES = (
    "GVLS_Presentation_Key",
    "GVLS_Presentation_Fill",
    "GVLS_Presentation_Rim",
)


def _mapping(value: object, name: str, keys: frozenset[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or frozenset(value) != keys:
        raise ContractError(f"{name} fields do not match the fixed schema")
    return value


def _number(
    value: object,
    name: str,
    *,
    lower: float,
    upper: float,
    lower_inclusive: bool = True,
) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ContractError(f"{name} must be finite")
    result = float(value)
    lower_ok = result >= lower if lower_inclusive else result > lower
    if not lower_ok or result > upper:
        bracket = "[" if lower_inclusive else "("
        raise ContractError(f"{name} must lie in {bracket}{lower},{upper}]")
    return result


def _integer(value: object, name: str, *, lower: int, upper: int) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not lower <= value <= upper
    ):
        raise ContractError(f"{name} must be an integer in [{lower},{upper}]")
    return value


def _triplet(
    value: object,
    name: str,
    *,
    lower: float,
    upper: float,
    nonzero: bool = False,
) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ContractError(f"{name} must contain three values")
    result = tuple(
        _number(item, name, lower=lower, upper=upper) for item in value
    )
    if nonzero and math.sqrt(sum(item * item for item in result)) <= 1e-8:
        raise ContractError(f"{name} must be non-zero")
    return result[0], result[1], result[2]


@dataclass(frozen=True, slots=True)
class StudioLightSpec:
    name: str
    offset: tuple[float, float, float]
    color: tuple[float, float, float]
    energy: float
    size_factor: float


@dataclass(frozen=True, slots=True)
class PresentationSpec:
    resolution: int
    samples: int
    minimum_mean_linear_luminance: float
    maximum_mean_linear_luminance: float
    minimum_luminance_span: float
    focal_length_mm: float
    azimuth_degrees: float
    elevation_degrees: float
    framing_margin: float
    world_color: tuple[float, float, float]
    world_strength: float
    ground_color: tuple[float, float, float]
    ground_roughness: float
    ground_radius_factor: float
    ground_thickness_factor: float
    lights: tuple[StudioLightSpec, StudioLightSpec, StudioLightSpec]
    turntable_frames: int
    turntable_fps: int


def load_presentation_spec(path: Path | str) -> PresentationSpec:
    """Load the sole fixed Blender presentation schema."""

    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("cannot read presentation configuration") from exc
    root = _mapping(value, "presentation configuration", _ROOT_KEYS)
    if root["schema_version"] != 1 or isinstance(root["schema_version"], bool):
        raise ContractError("presentation schema_version must equal 1")
    render = _mapping(root["render"], "render", _RENDER_KEYS)
    camera = _mapping(root["camera"], "camera", _CAMERA_KEYS)
    world = _mapping(root["world"], "world", _WORLD_KEYS)
    ground = _mapping(root["ground"], "ground", _GROUND_KEYS)
    turntable = _mapping(root["turntable"], "turntable", _TURNTABLE_KEYS)
    light_values = root["lights"]
    if not isinstance(light_values, list) or len(light_values) != 3:
        raise ContractError("lights must contain the fixed key/fill/rim rig")
    lights: list[StudioLightSpec] = []
    for index, value in enumerate(light_values):
        light = _mapping(value, f"lights[{index}]", _LIGHT_KEYS)
        if light["name"] != _LIGHT_NAMES[index]:
            raise ContractError("light names or order differ from key/fill/rim")
        lights.append(
            StudioLightSpec(
                name=light["name"],
                offset=_triplet(
                    light["offset"],
                    "light offset",
                    lower=-10.0,
                    upper=10.0,
                    nonzero=True,
                ),
                color=_triplet(
                    light["color"],
                    "light color",
                    lower=0.0,
                    upper=1.0,
                ),
                energy=_number(
                    light["energy"],
                    "light energy",
                    lower=0.0,
                    upper=10000.0,
                    lower_inclusive=False,
                ),
                size_factor=_number(
                    light["size_factor"],
                    "light size factor",
                    lower=0.1,
                    upper=10.0,
                ),
            )
        )
    minimum_luminance = _number(
        render["minimum_mean_linear_luminance"],
        "minimum mean linear luminance",
        lower=0.0,
        upper=1.0,
        lower_inclusive=False,
    )
    maximum_luminance = _number(
        render["maximum_mean_linear_luminance"],
        "maximum mean linear luminance",
        lower=0.0,
        upper=1.0,
        lower_inclusive=False,
    )
    if maximum_luminance <= minimum_luminance:
        raise ContractError("maximum luminance must exceed minimum luminance")
    return PresentationSpec(
        resolution=_integer(render["resolution"], "resolution", lower=256, upper=4096),
        samples=_integer(render["samples"], "samples", lower=1, upper=4096),
        minimum_mean_linear_luminance=minimum_luminance,
        maximum_mean_linear_luminance=maximum_luminance,
        minimum_luminance_span=_number(
            render["minimum_luminance_span"],
            "minimum luminance span",
            lower=0.0,
            upper=1.0,
            lower_inclusive=False,
        ),
        focal_length_mm=_number(
            camera["focal_length_mm"],
            "focal length",
            lower=20.0,
            upper=200.0,
        ),
        azimuth_degrees=_number(
            camera["azimuth_degrees"],
            "camera azimuth",
            lower=-180.0,
            upper=180.0,
        ),
        elevation_degrees=_number(
            camera["elevation_degrees"],
            "camera elevation",
            lower=-10.0,
            upper=80.0,
        ),
        framing_margin=_number(
            camera["framing_margin"],
            "framing margin",
            lower=1.01,
            upper=3.0,
        ),
        world_color=_triplet(
            world["color"],
            "world color",
            lower=0.0,
            upper=1.0,
        ),
        world_strength=_number(
            world["strength"],
            "world strength",
            lower=0.0,
            upper=2.0,
        ),
        ground_color=_triplet(
            ground["color"],
            "ground color",
            lower=0.0,
            upper=1.0,
        ),
        ground_roughness=_number(
            ground["roughness"],
            "ground roughness",
            lower=0.04,
            upper=1.0,
        ),
        ground_radius_factor=_number(
            ground["radius_factor"],
            "ground radius factor",
            lower=1.5,
            upper=10.0,
        ),
        ground_thickness_factor=_number(
            ground["thickness_factor"],
            "ground thickness factor",
            lower=0.005,
            upper=0.25,
        ),
        lights=(lights[0], lights[1], lights[2]),
        turntable_frames=_integer(
            turntable["frames"],
            "turntable frames",
            lower=24,
            upper=720,
        ),
        turntable_fps=_integer(
            turntable["fps"],
            "turntable fps",
            lower=12,
            upper=120,
        ),
    )
