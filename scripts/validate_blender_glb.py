"""Inspect a released GVLS GLB through Blender's standard glTF importer.

Run with Blender rather than CPython::

    blender --background --factory-startup --python-exit-code 1 \
        --python scripts/validate_blender_glb.py -- \
        --asset artifacts/.../lego_reconstructed.glb \
        --output artifacts/.../blender_reconstructed.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

_PBR_WATTS_TO_LUMENS = 683.0


def _arguments() -> argparse.Namespace:
    if "--" not in sys.argv:
        raise RuntimeError("script arguments must follow Blender's -- separator")
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--minimum-mean-linear-luminance",
        type=float,
        default=0.03,
    )
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def _glb_light_intensity(path: Path) -> float:
    payload = path.read_bytes()
    if len(payload) < 20 or payload[:4] != b"glTF":
        raise RuntimeError("asset is not a GLB 2.0 payload")
    version, total_length = struct.unpack_from("<II", payload, 4)
    json_length, json_type = struct.unpack_from("<II", payload, 12)
    if (
        version != 2
        or total_length != len(payload)
        or json_type != 0x4E4F534A
        or 20 + json_length > len(payload)
    ):
        raise RuntimeError("asset has an invalid GLB header or JSON chunk")
    tree = json.loads(payload[20 : 20 + json_length].decode("utf-8"))
    lights = tree.get("extensions", {}).get("KHR_lights_punctual", {}).get(
        "lights"
    )
    if (
        not isinstance(lights, list)
        or len(lights) != 1
        or lights[0].get("type") != "directional"
    ):
        raise RuntimeError("asset must contain exactly one directional glTF light")
    intensity = lights[0].get("intensity")
    if (
        not isinstance(intensity, (int, float))
        or isinstance(intensity, bool)
        or not math.isfinite(float(intensity))
        or float(intensity) <= 0.0
    ):
        raise RuntimeError("directional glTF light intensity must be positive lux")
    return float(intensity)


def main() -> int:
    args = _arguments()
    asset = args.asset.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError("output PNG already exists; choose a new audit path")
    minimum_luminance = float(args.minimum_mean_linear_luminance)
    if not math.isfinite(minimum_luminance) or not 0.0 < minimum_luminance < 1.0:
        raise RuntimeError("minimum mean luminance must lie in (0,1)")

    intensity_lux = _glb_light_intensity(asset)
    original_objects = {item.as_pointer() for item in bpy.data.objects}
    result = bpy.ops.import_scene.gltf(
        filepath=str(asset),
        export_import_convert_lighting_mode="SPEC",
    )
    if "FINISHED" not in result:
        raise RuntimeError("Blender glTF importer did not finish")
    imported = [
        item for item in bpy.data.objects if item.as_pointer() not in original_objects
    ]
    for item in bpy.data.objects:
        if item.as_pointer() in original_objects:
            item.hide_render = True

    cameras = [item for item in imported if item.type == "CAMERA"]
    lights = [
        item
        for item in imported
        if item.type == "LIGHT" and item.data.type == "SUN"
    ]
    if len(cameras) != 1 or cameras[0].name != "GVLS_Camera":
        raise RuntimeError("Blender import must yield the sole GVLS_Camera")
    if len(lights) != 1 or lights[0].name != "GVLS_KeyLight":
        raise RuntimeError("Blender import must yield the sole GVLS_KeyLight sun")
    expected_energy = intensity_lux / _PBR_WATTS_TO_LUMENS
    imported_energy = float(lights[0].data.energy)
    if not math.isclose(imported_energy, expected_energy, rel_tol=1e-6, abs_tol=1e-7):
        raise RuntimeError("Blender Standard importer changed the physical light energy")

    scene = bpy.context.scene
    scene.camera = cameras[0]
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 350
    scene.render.resolution_y = 350
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    output.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(output)
    bpy.ops.render.render(write_still=True)

    if not output.is_file():
        raise RuntimeError("Blender did not write the requested PNG")
    rendered_png = bpy.data.images.load(str(output), check_existing=False)
    pixels = np.asarray(rendered_png.pixels[:], dtype=np.float32).reshape(-1, 4)
    foreground = pixels[:, 3] >= 0.5
    foreground_count = int(np.count_nonzero(foreground))
    if foreground_count == 0:
        raise RuntimeError("imported camera did not render the mesh")
    srgb = pixels[foreground, :3]
    linear_rgb = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )
    luminance = linear_rgb @ np.asarray(
        [0.2126, 0.7152, 0.0722],
        dtype=np.float32,
    )
    mean_luminance = float(np.mean(luminance, dtype=np.float64))
    if mean_luminance < minimum_luminance:
        raise RuntimeError(
            "Blender render is below the minimum mean linear luminance"
        )

    report = {
        "asset_path": str(asset),
        "asset_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
        "blender_version": bpy.app.version_string,
        "directional_intensity_lux": intensity_lux,
        "expected_blender_sun_energy": expected_energy,
        "foreground_fraction": foreground_count / int(pixels.shape[0]),
        "imported_blender_sun_energy": imported_energy,
        "mean_linear_luminance": mean_luminance,
        "minimum_mean_linear_luminance": minimum_luminance,
        "output_path": str(output),
        "p05_linear_luminance": float(np.quantile(luminance, 0.05)),
        "p50_linear_luminance": float(np.quantile(luminance, 0.50)),
        "p95_linear_luminance": float(np.quantile(luminance, 0.95)),
        "passed": True,
    }
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
