"""Studio-grade Blender 4.1 presentation renderer for upright gvls_next GLB assets.

Renders:
  - hero.png            (1024x1024 Cycles/EEVEE studio hero of colored upright asset)
  - clay_hero.png       (1024x1024 pure neutral-clay geometry render exposing crisp 3D shape)
  - multiview_sheet.png (2x2 multi-angle studio inspection contact sheet)
  - presentation_v2_manifest.json

Run with Blender 4.1:
  blender --background --factory-startup --python-exit-code 1 \
      --python scripts/render_blender_v2.py -- \
      --asset artifacts/gvls_next/lego/assets/lego_reconstructed.glb \
      --output-dir artifacts/gvls_next/lego/presentation/reconstructed
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    import bpy
    from mathutils import Vector
except ImportError:
    bpy = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment,misc]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Studio-grade Blender 4.1 presentation renderer for upright gvls_next GLB assets "
            "(run via `blender --background --factory-startup --python scripts/render_blender_v2.py -- ...`)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--asset", type=Path, required=True, help="Path to upright .glb asset")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for hero, clay, and multiview renders")
    parser.add_argument("--resolution", type=int, default=1024, help="Square hero render resolution (px)")
    parser.add_argument("--samples", type=int, default=64, help="Cycles or EEVEE sample count")
    parser.add_argument("--azimuth", type=float, default=-40.0, help="Hero camera azimuth angle (deg)")
    parser.add_argument("--elevation", type=float, default=26.0, help="Hero camera elevation angle (deg)")
    parser.add_argument("--engine", choices=("CYCLES", "BLENDER_EEVEE"), default="CYCLES", help="Blender render engine")
    return parser


def _parse_args() -> argparse.Namespace:
    parser = _build_parser()
    if bpy is None:
        if any(flag in sys.argv[1:] for flag in ("-h", "--help")):
            parser.print_help()
            raise SystemExit(0)
        print(
            "Error: `render_blender_v2.py` must be executed inside Blender's Python runtime.\n"
            "Example:\n"
            "  blender --background --factory-startup --python-exit-code 1 "
            "--python scripts/render_blender_v2.py -- "
            "--asset <path/to/asset.glb> --output-dir <out_dir>",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if "--" not in sys.argv:
        raise RuntimeError("arguments must follow Blender's -- separator")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def _look_at(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _bounds(objs: list[bpy.types.Object]) -> tuple[np.ndarray, np.ndarray]:
    corners = [
        item.matrix_world @ Vector(corner)
        for item in objs
        for corner in item.bound_box
    ]
    arr = np.asarray([tuple(c) for c in corners], dtype=np.float64)
    return arr.min(axis=0), arr.max(axis=0)


def _configure_cycles_or_eevee(scene: bpy.types.Scene, engine: str, resolution: int, samples: int) -> str:
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    # Standard sRGB view transform preserves vibrant calibrated colors without muddying yellow/red
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    used_device = "CPU"
    if engine == "CYCLES":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 3
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for backend in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = backend
                    prefs.get_devices()
                    gpu_found = False
                    for dev in prefs.devices:
                        if dev.type == backend:
                            dev.use = True
                            gpu_found = True
                        else:
                            dev.use = False
                    if gpu_found:
                        scene.cycles.device = "GPU"
                        used_device = backend
                        break
                except Exception:
                    continue
        except Exception:
            scene.cycles.device = "CPU"
    else:
        scene.render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = samples
        scene.eevee.use_gtao = True
        scene.eevee.gtao_distance = 0.35
        scene.eevee.gtao_factor = 0.85
        used_device = "EEVEE"
    return used_device


def _setup_world(scene: bpy.types.Scene) -> None:
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("StudioWorld")
        scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputWorld")
    bg = nodes.new("ShaderNodeBackground")
    # Balanced neutral studio ambient fill without blowing out highlights
    bg.inputs["Color"].default_value = (0.76, 0.79, 0.84, 1.0)
    bg.inputs["Strength"].default_value = 0.28
    world.node_tree.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _build_studio_floor(center: Vector, min_z: float, radius: float) -> bpy.types.Object:
    bpy.ops.mesh.primitive_plane_add(
        size=radius * 20.0,
        location=(center.x, center.y, min_z - 0.002 * radius),
    )
    floor = bpy.context.object
    floor.name = "Studio_Floor"
    mat = bpy.data.materials.new("Studio_Floor_Mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.48, 0.51, 0.56, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.85
        bsdf.inputs["Metallic"].default_value = 0.0
    floor.data.materials.append(mat)
    return floor


def _add_area_light(
    name: str,
    location: Vector,
    target: Vector,
    color: tuple[float, float, float],
    energy: float,
    size: float,
) -> bpy.types.Object:
    data = bpy.data.lights.new(name, type="AREA")
    data.shape = "DISK"
    data.color = color
    data.energy = energy
    data.size = size
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    _look_at(obj, target)
    return obj


def _setup_lights(center: Vector, radius: float) -> list[bpy.types.Object]:
    scale_e = radius * radius
    key = _add_area_light(
        "Studio_Key",
        center + radius * Vector((2.6, -2.2, 2.8)),
        center,
        (1.00, 0.98, 0.96),
        42.0 * scale_e,
        radius * 2.0,
    )
    fill = _add_area_light(
        "Studio_Fill",
        center + radius * Vector((-2.8, -1.4, 1.8)),
        center,
        (0.92, 0.96, 1.00),
        18.0 * scale_e,
        radius * 2.8,
    )
    rim = _add_area_light(
        "Studio_Rim",
        center + radius * Vector((-0.6, 2.8, 2.4)),
        center,
        (0.96, 0.98, 1.00),
        28.0 * scale_e,
        radius * 1.6,
    )
    return [key, fill, rim]


def _make_vertex_color_material(surface: bpy.types.Object) -> bpy.types.Material:
    mat = bpy.data.materials.new("GVLS_V2_VertexColor_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    attrs = list(surface.data.color_attributes)
    has_pbr_rm = len(attrs) >= 2

    vcol = nt.nodes.new("ShaderNodeVertexColor")
    if attrs:
        vcol.layer_name = attrs[0].name
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])

    if has_pbr_rm:
        # True per-vertex PBR GLB: wire COLOR_1 (R=Roughness, G=Metallic) directly
        vcol_rm = nt.nodes.new("ShaderNodeVertexColor")
        vcol_rm.layer_name = attrs[1].name
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(vcol_rm.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Red"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Metallic"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    else:
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 0.65
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = 0.16

        bsdf.inputs["Roughness"].default_value = 0.55
        bsdf.inputs["Metallic"].default_value = 0.02

        nt.links.new(vcol.outputs["Color"], emit.inputs["Color"])
        nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emit.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _make_clay_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("GVLS_V2_Clay_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.46, 0.50, 0.56, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.38
        bsdf.inputs["Metallic"].default_value = 0.04
    return mat


def _position_camera(
    camera: bpy.types.Object,
    center: Vector,
    radius: float,
    azimuth_deg: float,
    elevation_deg: float,
    *,
    focal_mm: float = 55.0,
    margin: float = 1.18,
) -> None:
    camera.data.lens = focal_mm
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = 36.0
    hfov = 2.0 * math.atan(36.0 / (2.0 * focal_mm))
    dist = radius * margin / math.sin(0.5 * hfov)
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    direction = Vector(
        (
            math.cos(el) * math.cos(az),
            math.cos(el) * math.sin(az),
            math.sin(el),
        )
    )
    camera.location = center + dist * direction
    _look_at(camera, center)
    camera.data.clip_start = max(0.005, dist - 3.0 * radius)
    camera.data.clip_end = dist + 6.0 * radius


def main() -> int:
    args = _parse_args()
    asset = args.asset.resolve(strict=True)
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clear default startup cube/light/camera cleanly
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    res = bpy.ops.import_scene.gltf(filepath=str(asset))
    if "FINISHED" not in res:
        raise RuntimeError("Blender glTF import failed")

    surfaces = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    if not surfaces:
        raise RuntimeError("No mesh found in GLB")
    surface = surfaces[0]

    # Smooth shading using imported SDF vertex normals
    for poly in surface.data.polygons:
        poly.use_smooth = True

    bmin, bmax = _bounds(surfaces)
    extent = bmax - bmin
    center = Vector(((bmin + bmax) * 0.5).tolist())
    radius = 0.5 * float(np.linalg.norm(extent))

    scene = bpy.context.scene
    used_device = _configure_cycles_or_eevee(
        scene, args.engine, args.resolution, args.samples
    )
    _setup_world(scene)
    _build_studio_floor(center, float(bmin[2]), radius)
    _setup_lights(center, radius)

    cam_data = bpy.data.cameras.new("Studio_Camera")
    camera = bpy.data.objects.new("Studio_Camera", cam_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera

    color_mat = _make_vertex_color_material(surface)
    clay_mat = _make_clay_material()

    # 1. Colored upright Hero render
    surface.data.materials.clear()
    surface.data.materials.append(color_mat)
    _position_camera(camera, center, radius, args.azimuth, args.elevation)
    hero_path = out_dir / "hero.png"
    scene.render.filepath = str(hero_path)
    bpy.ops.render.render(write_still=True)

    # 2. Pure Clay geometry render (same hero framing)
    surface.data.materials.clear()
    surface.data.materials.append(clay_mat)
    clay_path = out_dir / "clay_hero.png"
    scene.render.filepath = str(clay_path)
    bpy.ops.render.render(write_still=True)

    # 3. 2x2 Multi-angle studio contact sheet (colored)
    surface.data.materials.clear()
    surface.data.materials.append(color_mat)
    tile_res = args.resolution // 2
    scene.render.resolution_x = tile_res
    scene.render.resolution_y = tile_res
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = max(32, args.samples // 2)
    angles = [(-40.0, 26.0), (50.0, 26.0), (140.0, 26.0), (-130.0, 48.0)]
    tiles: list[np.ndarray] = []
    views_dir = out_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    for idx, (az, el) in enumerate(angles):
        _position_camera(camera, center, radius, az, el)
        tile_path = views_dir / f"view_{idx}.png"
        scene.render.filepath = str(tile_path)
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(str(tile_path), check_existing=False)
        px = np.asarray(img.pixels[:], dtype=np.float32).reshape(tile_res, tile_res, 4)
        # Blender image pixels are bottom-to-top
        tiles.append(px.copy())
        bpy.data.images.remove(img)

    # Bottom-to-top layout in Blender image buffer: bot_row is y=0..H-1, top_row is y=H..2H-1
    top_row = np.concatenate((tiles[0], tiles[1]), axis=1)
    bot_row = np.concatenate((tiles[2], tiles[3]), axis=1)
    sheet_rgba = np.concatenate((bot_row, top_row), axis=0)
    sheet_img = bpy.data.images.new(
        "MultiviewSheet",
        width=tile_res * 2,
        height=tile_res * 2,
        alpha=True,
    )
    sheet_img.pixels[:] = sheet_rgba.reshape(-1).tolist()
    sheet_path = out_dir / "multiview_sheet.png"
    sheet_img.filepath_raw = str(sheet_path)
    sheet_img.file_format = "PNG"
    sheet_img.save()
    bpy.data.images.remove(sheet_img)

    manifest: dict[str, Any] = {
        "schema_version": 2,
        "asset": str(asset),
        "blender_version": bpy.app.version_string,
        "engine": scene.render.engine,
        "cycles_device": used_device,
        "resolution": args.resolution,
        "samples": args.samples,
        "bounds_world_zup": [bmin.tolist(), bmax.tolist()],
        "extent_world_zup": extent.tolist(),
        "hero_png": str(hero_path),
        "clay_hero_png": str(clay_path),
        "multiview_sheet_png": str(sheet_path),
    }
    (out_dir / "presentation_v2_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
