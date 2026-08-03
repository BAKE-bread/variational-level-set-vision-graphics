"""Build the deterministic Blender presentation layer for one canonical GVLS GLB.

Run with Blender rather than CPython::

    blender --background --factory-startup --python-exit-code 1 \
        --python scripts/render_blender_release.py -- \
        --asset artifacts/.../lego_reconstructed.glb \
        --output-dir artifacts/.../presentation/reconstructed

Use ``--hero-only`` only for parameter probes. Probe manifests are never release-ready.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.atomic import (  # noqa: E402
    canonical_json_bytes,
    sha256_file,
    write_bytes_fsync,
)
from gvls.io.presentation import (  # noqa: E402
    PresentationSpec,
    StudioLightSpec,
    load_presentation_spec,
)


def _arguments() -> argparse.Namespace:
    if "--" not in sys.argv:
        raise RuntimeError("script arguments must follow Blender's -- separator")
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "presentation.json",
    )
    parser.add_argument("--hero-only", action="store_true")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def _look_at(item: bpy.types.Object, target: Vector) -> None:
    direction = target - item.location
    if direction.length <= 1e-8:
        raise RuntimeError("presentation object cannot look at its own location")
    item.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _surface_bounds(
    surface_objects: list[bpy.types.Object],
) -> tuple[np.ndarray, np.ndarray, list[Vector]]:
    corners = [
        item.matrix_world @ Vector(corner)
        for item in surface_objects
        for corner in item.bound_box
    ]
    if len(corners) < 8:
        raise RuntimeError("imported GLB does not expose a finite mesh bounding box")
    values = np.asarray([tuple(corner) for corner in corners], dtype=np.float64)
    if values.shape[1:] != (3,) or not np.isfinite(values).all():
        raise RuntimeError("imported mesh bounds contain NaN or Inf")
    return values.min(axis=0), values.max(axis=0), corners


def _create_ground(
    center: Vector,
    minimum_z: float,
    radius: float,
    spec: PresentationSpec,
) -> bpy.types.Object:
    thickness = radius * spec.ground_thickness_factor
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=128,
        radius=radius * spec.ground_radius_factor,
        depth=thickness,
        location=(center.x, center.y, minimum_z - 0.5 * thickness),
    )
    ground = bpy.context.object
    ground.name = "GVLS_Presentation_Ground"
    bevel = ground.modifiers.new("GVLS_Presentation_GroundBevel", "BEVEL")
    bevel.width = 0.35 * thickness
    bevel.segments = 3
    material = bpy.data.materials.new("GVLS_Presentation_GroundMaterial")
    material.use_nodes = True
    node = material.node_tree.nodes.get("Principled BSDF")
    if node is None:
        raise RuntimeError("Blender did not create a Principled ground material")
    node.inputs["Base Color"].default_value = (*spec.ground_color, 1.0)
    node.inputs["Roughness"].default_value = spec.ground_roughness
    node.inputs["Metallic"].default_value = 0.0
    ground.data.materials.append(material)
    return ground


def _create_area_light(
    light_spec: StudioLightSpec,
    center: Vector,
    radius: float,
) -> bpy.types.Object:
    data = bpy.data.lights.new(light_spec.name, type="AREA")
    data.color = light_spec.color
    data.energy = light_spec.energy
    data.shape = "DISK"
    data.size = radius * light_spec.size_factor
    data.use_shadow = True
    data.use_contact_shadow = True
    item = bpy.data.objects.new(light_spec.name, data)
    bpy.context.collection.objects.link(item)
    item.location = center + radius * Vector(light_spec.offset)
    _look_at(item, center)
    return item


def _create_camera(
    center: Vector,
    radius: float,
    spec: PresentationSpec,
) -> tuple[bpy.types.Object, float]:
    data = bpy.data.cameras.new("GVLS_Presentation_Camera")
    data.lens = spec.focal_length_mm
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    data.dof.use_dof = False
    horizontal_fov = 2.0 * math.atan(data.sensor_width / (2.0 * data.lens))
    distance = radius * spec.framing_margin / math.sin(0.5 * horizontal_fov)
    azimuth = math.radians(spec.azimuth_degrees)
    elevation = math.radians(spec.elevation_degrees)
    direction = Vector(
        (
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        )
    )
    item = bpy.data.objects.new("GVLS_Presentation_Camera", data)
    bpy.context.collection.objects.link(item)
    item.location = center + distance * direction
    _look_at(item, center)
    data.clip_start = max(0.001, distance - 2.5 * radius)
    data.clip_end = distance + 4.0 * radius
    return item, distance


def _projected_bounds(
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    corners: list[Vector],
) -> tuple[list[float], float]:
    projected = [world_to_camera_view(scene, camera, corner) for corner in corners]
    if any(value.z <= 0.0 for value in projected):
        raise RuntimeError("camera places part of the subject behind the near plane")
    x_values = [float(value.x) for value in projected]
    y_values = [float(value.y) for value in projected]
    bounds = [min(x_values), min(y_values), max(x_values), max(y_values)]
    clearance = min(bounds[0], bounds[1], 1.0 - bounds[2], 1.0 - bounds[3])
    return bounds, clearance


def _configure_scene(scene: bpy.types.Scene, spec: PresentationSpec) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = spec.samples
    scene.eevee.use_gtao = True
    scene.eevee.gtao_distance = 3.0
    scene.eevee.gtao_factor = 1.15
    scene.render.resolution_x = spec.resolution
    scene.render.resolution_y = spec.resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("GVLS_Presentation_World")
        scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is None:
        raise RuntimeError("Blender world does not contain a Background node")
    background.inputs["Color"].default_value = (*spec.world_color, 1.0)
    background.inputs["Strength"].default_value = spec.world_strength


def _animate_turntable(
    pivot: bpy.types.Object,
    scene: bpy.types.Scene,
    spec: PresentationSpec,
) -> None:
    scene.frame_start = 1
    scene.frame_end = spec.turntable_frames
    scene.render.fps = spec.turntable_fps
    pivot.rotation_mode = "XYZ"
    pivot.rotation_euler[2] = 0.0
    pivot.keyframe_insert(data_path="rotation_euler", index=2, frame=1)
    pivot.rotation_euler[2] = 2.0 * math.pi
    pivot.keyframe_insert(
        data_path="rotation_euler",
        index=2,
        frame=spec.turntable_frames + 1,
    )
    action = pivot.animation_data.action if pivot.animation_data is not None else None
    if action is None:
        raise RuntimeError("Blender did not create the turntable animation action")
    for curve in action.fcurves:
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR"
    scene.frame_set(1)


def _png_luminance(path: Path) -> dict[str, float]:
    image = bpy.data.images.load(str(path), check_existing=False)
    pixels = np.asarray(image.pixels[:], dtype=np.float32).reshape(-1, 4)
    srgb = pixels[:, :3]
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )
    luminance = linear @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
    return {
        "mean": float(np.mean(luminance, dtype=np.float64)),
        "p05": float(np.quantile(luminance, 0.05)),
        "p50": float(np.quantile(luminance, 0.50)),
        "p95": float(np.quantile(luminance, 0.95)),
    }


def _configure_ffmpeg(
    scene: bpy.types.Scene,
    output_prefix: Path,
) -> None:
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.filepath = str(output_prefix)


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    write_bytes_fsync(temporary, canonical_json_bytes(payload))
    os.replace(temporary, path)


def main() -> int:
    args = _arguments()
    asset = args.asset.resolve(strict=True)
    config = args.config.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise RuntimeError("presentation output directory already exists")
    spec = load_presentation_spec(config)

    original_objects = {item.as_pointer() for item in bpy.data.objects}
    imported_result = bpy.ops.import_scene.gltf(
        filepath=str(asset),
        export_import_convert_lighting_mode="SPEC",
    )
    if "FINISHED" not in imported_result:
        raise RuntimeError("Blender glTF importer did not finish")
    imported = [
        item for item in bpy.data.objects if item.as_pointer() not in original_objects
    ]
    surfaces = [item for item in imported if item.type == "MESH"]
    if len(surfaces) != 1 or surfaces[0].name != "GVLS_Surface":
        raise RuntimeError("canonical GLB must import as the sole GVLS_Surface mesh")
    for item in bpy.data.objects:
        if item.as_pointer() in original_objects or item in imported and item not in surfaces:
            item.hide_render = True

    minimum, maximum, corners = _surface_bounds(surfaces)
    extent = maximum - minimum
    center_array = 0.5 * (minimum + maximum)
    radius = 0.5 * float(np.linalg.norm(extent))
    if not math.isfinite(radius) or radius <= 1e-6:
        raise RuntimeError("canonical GLB has a degenerate world-space extent")
    center = Vector(tuple(center_array.tolist()))

    pivot = bpy.data.objects.new("GVLS_Presentation_Turntable", None)
    pivot.location = (center.x, center.y, float(minimum[2]))
    bpy.context.collection.objects.link(pivot)
    bpy.context.view_layer.update()
    for surface in surfaces:
        world_transform = surface.matrix_world.copy()
        surface.parent = pivot
        surface.matrix_parent_inverse = pivot.matrix_world.inverted()
        surface.matrix_world = world_transform
    bpy.context.view_layer.update()
    post_parent_minimum, post_parent_maximum, corners = _surface_bounds(surfaces)
    parent_bounds_delta = float(
        np.max(
            np.abs(
                np.concatenate(
                    (
                        post_parent_minimum - minimum,
                        post_parent_maximum - maximum,
                    )
                )
            )
        )
    )
    if parent_bounds_delta > 1e-6:
        raise RuntimeError("turntable parenting changed the subject world bounds")

    _create_ground(center, float(minimum[2]), radius, spec)
    lights = [_create_area_light(value, center, radius) for value in spec.lights]
    camera, camera_distance = _create_camera(center, radius, spec)
    scene = bpy.context.scene
    scene.camera = camera
    _configure_scene(scene, spec)
    _animate_turntable(pivot, scene, spec)
    projected_bounds, frame_clearance = _projected_bounds(scene, camera, corners)

    failed_checks: list[str] = []
    if frame_clearance < 0.03:
        failed_checks.append("subject_frame_clearance")
    output_dir.mkdir(parents=True, exist_ok=False)
    hero_path = output_dir / "hero.png"
    video_prefix = output_dir / "turntable_"
    video_path = output_dir / (
        f"turntable_{scene.frame_start:04d}-{scene.frame_end:04d}.mp4"
    )
    blend_path = output_dir / "presentation.blend"
    manifest_path = output_dir / "presentation_manifest.json"

    _configure_ffmpeg(scene, video_prefix)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), check_existing=False)

    scene.frame_set(1)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(hero_path)
    bpy.ops.render.render(write_still=True)
    if not hero_path.is_file():
        raise RuntimeError("Blender did not write hero.png")
    luminance = _png_luminance(hero_path)
    luminance_span = luminance["p95"] - luminance["p05"]
    if luminance["mean"] < spec.minimum_mean_linear_luminance:
        failed_checks.append("mean_luminance_minimum")
    if luminance["mean"] > spec.maximum_mean_linear_luminance:
        failed_checks.append("mean_luminance_maximum")
    if luminance_span < spec.minimum_luminance_span:
        failed_checks.append("luminance_span")

    if not args.hero_only:
        _configure_ffmpeg(scene, video_prefix)
        bpy.ops.render.render(animation=True)
        if (
            not video_path.is_file()
            or video_path.stat().st_size < 100_000
            or video_path.read_bytes()[4:8] != b"ftyp"
        ):
            failed_checks.append("turntable_video")

    output_hashes = {
        "hero_png": sha256_file(hero_path),
        "presentation_blend": sha256_file(blend_path),
        "turntable_mp4": (
            sha256_file(video_path) if video_path.is_file() else None
        ),
    }
    release_ready = not args.hero_only and not failed_checks
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "asset_path": str(asset),
        "asset_sha256": sha256_file(asset),
        "blender_version": bpy.app.version_string,
        "camera": {
            "distance": camera_distance,
            "location": list(camera.location),
            "projected_bounds": projected_bounds,
            "subject_frame_clearance": frame_clearance,
        },
        "config_path": str(config),
        "config_sha256": sha256_file(config),
        "failed_checks": failed_checks,
        "hero_luminance": {
            **luminance,
            "span_p95_p05": luminance_span,
        },
        "light_count": len(lights),
        "mesh": {
            "bounds": [minimum.tolist(), maximum.tolist()],
            "extent": extent.tolist(),
            "face_count": len(surfaces[0].data.polygons),
            "post_parent_bounds_max_abs_delta": parent_bounds_delta,
            "vertex_count": len(surfaces[0].data.vertices),
        },
        "mode": "hero_probe" if args.hero_only else "complete",
        "output_hashes": output_hashes,
        "output_paths": {
            "hero_png": str(hero_path),
            "presentation_blend": str(blend_path),
            "turntable_mp4": str(video_path) if video_path.is_file() else None,
        },
        "release_ready": release_ready,
        "render": {
            "codec": "H264",
            "container": "MPEG4",
            "engine": scene.render.engine,
            "fps": spec.turntable_fps,
            "frames": spec.turntable_frames,
            "resolution": spec.resolution,
            "samples": spec.samples,
        },
    }
    _write_manifest(manifest_path, manifest)
    print(json.dumps(manifest, sort_keys=True))
    if failed_checks:
        raise RuntimeError(
            "presentation failed checks: " + ", ".join(failed_checks)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
