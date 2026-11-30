"""Blender 4.1 Cycles OptiX PBR Relighting Showcase for gvls_next v3 GLB assets.

Wires COLOR_0 (linear Albedo) -> Principled BSDF Base Color, and
COLOR_1 (R=Roughness, G=Metallic) -> Principled BSDF Roughness & Metallic,
then renders the SAME physical 3D asset under 3 distinct studio lighting rigs:
  1. Neutral Museum Studio
  2. Warm Golden-Hour Key + Cool Fill
  3. Dramatic Cyan-Magenta Rim Studio
and packs them + Pure Clay into a 2x2 `relighting_showcase.png`!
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
            "Blender 4.1 Cycles PBR 3-rig relighting showcase for gvls_next GLB assets "
            "(run via `blender --background --factory-startup --python scripts/render_blender_relight.py -- ...`)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--asset", type=Path, required=True, help="Path to upright PBR .glb asset (with COLOR_0 and optional COLOR_1)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for 3 lighting rigs, clay render, and 2x2 showcase")
    parser.add_argument("--resolution", type=int, default=768, help="Square per-tile resolution (px)")
    parser.add_argument("--samples", type=int, default=64, help="Cycles ray-tracing samples per pixel")
    parser.add_argument("--azimuth", type=float, default=-40.0, help="Camera azimuth angle (deg)")
    parser.add_argument("--elevation", type=float, default=26.0, help="Camera elevation angle (deg)")
    return parser


def _parse_args() -> argparse.Namespace:
    parser = _build_parser()
    if bpy is None:
        if any(flag in sys.argv[1:] for flag in ("-h", "--help")):
            parser.print_help()
            raise SystemExit(0)
        print(
            "Error: `render_blender_relight.py` must be executed inside Blender's Python runtime.\n"
            "Example:\n"
            "  blender --background --factory-startup --python-exit-code 1 "
            "--python scripts/render_blender_relight.py -- "
            "--asset <path/to/asset.glb> --output-dir <out_dir>",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if "--" not in sys.argv:
        raise RuntimeError("arguments must follow Blender's -- separator")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def _look_at(obj: bpy.types.Object, target: Vector) -> None:
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def _bounds(objs: list[bpy.types.Object]) -> tuple[np.ndarray, np.ndarray]:
    corners = [
        item.matrix_world @ Vector(corner)
        for item in objs
        for corner in item.bound_box
    ]
    arr = np.asarray([tuple(c) for c in corners], dtype=np.float64)
    return arr.min(axis=0), arr.max(axis=0)


def _setup_cycles(scene: bpy.types.Scene, resolution: int, samples: int) -> str:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Punchy"
    scene.view_settings.exposure = 0.0

    used = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                found = False
                for dev in prefs.devices:
                    if dev.type == backend:
                        dev.use = True
                        found = True
                    else:
                        dev.use = False
                if found:
                    scene.cycles.device = "GPU"
                    used = backend
                    break
            except Exception:
                continue
    except Exception:
        scene.cycles.device = "CPU"
    return used


def _make_pbr_material(surface: bpy.types.Object) -> tuple[bpy.types.Material, bool]:
    mat = bpy.data.materials.new("GVLS_V3_TruePBR_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    attrs = list(surface.data.color_attributes)
    has_rm = len(attrs) >= 2

    vcol_base = nt.nodes.new("ShaderNodeVertexColor")
    if attrs:
        vcol_base.layer_name = attrs[0].name
    nt.links.new(vcol_base.outputs["Color"], bsdf.inputs["Base Color"])

    if has_rm:
        vcol_rm = nt.nodes.new("ShaderNodeVertexColor")
        vcol_rm.layer_name = attrs[1].name
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(vcol_rm.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Red"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Metallic"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.45
        bsdf.inputs["Metallic"].default_value = 0.05

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, has_rm


def _make_clay_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("GVLS_V3_Clay_Mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.50, 0.54, 0.60, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.38
        bsdf.inputs["Metallic"].default_value = 0.04
    return mat


def _set_lighting_rig(
    scene: bpy.types.Scene,
    center: Vector,
    radius: float,
    rig: str,
) -> list[bpy.types.Object]:
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)

    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("RelightWorld")
        scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputWorld")
    bg = nodes.new("ShaderNodeBackground")
    world.node_tree.links.new(bg.outputs["Background"], out.inputs["Surface"])

    se = radius * radius
    if rig == "neutral":
        bg.inputs["Color"].default_value = (0.72, 0.76, 0.82, 1.0)
        bg.inputs["Strength"].default_value = 0.35
        specs = [
            ("Key", (2.6, -2.2, 2.8), (1.00, 0.98, 0.96), 55.0 * se, 2.0 * radius),
            ("Fill", (-2.8, -1.4, 1.8), (0.90, 0.95, 1.00), 22.0 * se, 2.8 * radius),
            ("Rim", (-0.6, 2.8, 2.4), (0.95, 0.98, 1.00), 35.0 * se, 1.6 * radius),
        ]
    elif rig == "sunset":
        bg.inputs["Color"].default_value = (0.18, 0.22, 0.34, 1.0)
        bg.inputs["Strength"].default_value = 0.22
        specs = [
            ("SunKey", (3.0, -1.8, 1.4), (1.00, 0.64, 0.28), 95.0 * se, 1.2 * radius),
            ("SkyFill", (-2.6, 1.2, 2.8), (0.42, 0.65, 1.00), 30.0 * se, 3.0 * radius),
            ("WarmRim", (-1.0, 2.8, 1.6), (1.00, 0.78, 0.45), 40.0 * se, 1.6 * radius),
        ]
    else:  # dramatic_cyber
        bg.inputs["Color"].default_value = (0.04, 0.06, 0.12, 1.0)
        bg.inputs["Strength"].default_value = 0.16
        specs = [
            ("CyanKey", (2.5, -2.0, 2.2), (0.20, 0.85, 1.00), 80.0 * se, 1.4 * radius),
            ("MagentaRim", (-2.4, 1.8, 2.0), (1.00, 0.22, 0.68), 85.0 * se, 1.4 * radius),
            ("TopFill", (0.0, -0.5, 3.2), (0.85, 0.90, 1.00), 25.0 * se, 2.2 * radius),
        ]

    created: list[bpy.types.Object] = []
    for name, offset, col, energy, sz in specs:
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.shape = "DISK"
        ldata.color = col
        ldata.energy = energy
        ldata.size = sz
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = center + radius * Vector(offset)
        _look_at(lobj, center)
        created.append(lobj)
    return created


def main() -> int:
    args = _parse_args()
    asset = args.asset.resolve(strict=True)
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    res = bpy.ops.import_scene.gltf(filepath=str(asset))
    if "FINISHED" not in res:
        raise RuntimeError("glTF import failed")

    surfaces = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    surface = surfaces[0]
    for poly in surface.data.polygons:
        poly.use_smooth = True

    bmin, bmax = _bounds(surfaces)
    center = Vector(((bmin + bmax) * 0.5).tolist())
    radius = 0.5 * float(np.linalg.norm(bmax - bmin))

    scene = bpy.context.scene
    used_dev = _setup_cycles(scene, args.resolution, args.samples)

    bpy.ops.mesh.primitive_plane_add(
        size=radius * 20.0,
        location=(center.x, center.y, float(bmin[2]) - 0.002 * radius),
    )
    floor = bpy.context.object
    fmat = bpy.data.materials.new("Relight_Floor_Mat")
    fmat.use_nodes = True
    fbsdf = fmat.node_tree.nodes.get("Principled BSDF")
    if fbsdf is not None:
        fbsdf.inputs["Base Color"].default_value = (0.36, 0.39, 0.44, 1.0)
        fbsdf.inputs["Roughness"].default_value = 0.72
    floor.data.materials.append(fmat)

    cam_data = bpy.data.cameras.new("Relight_Camera")
    cam_data.lens = 55.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    hfov = 2.0 * math.atan(36.0 / 110.0)
    dist = radius * 1.18 / math.sin(0.5 * hfov)
    az = math.radians(args.azimuth)
    el = math.radians(args.elevation)
    camera = bpy.data.objects.new("Relight_Camera", cam_data)
    bpy.context.collection.objects.link(camera)
    camera.location = center + dist * Vector(
        (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
    )
    _look_at(camera, center)
    scene.camera = camera

    pbr_mat, has_rm = _make_pbr_material(surface)
    clay_mat = _make_clay_material()

    renders: list[tuple[str, bpy.types.Material, str]] = [
        ("relight_neutral", pbr_mat, "neutral"),
        ("relight_sunset", pbr_mat, "sunset"),
        ("relight_dramatic", pbr_mat, "dramatic_cyber"),
        ("clay_neutral", clay_mat, "neutral"),
    ]
    tiles: list[np.ndarray] = []
    for name, mat, rig in renders:
        surface.data.materials.clear()
        surface.data.materials.append(mat)
        _set_lighting_rig(scene, center, radius, rig)
        out_path = out_dir / f"{name}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(str(out_path), check_existing=False)
        px = np.asarray(img.pixels[:], dtype=np.float32).reshape(
            args.resolution, args.resolution, 4
        )
        tiles.append(px.copy())
        bpy.data.images.remove(img)

    top_row = np.concatenate((tiles[0], tiles[1]), axis=1)
    bot_row = np.concatenate((tiles[2], tiles[3]), axis=1)
    sheet = np.concatenate((bot_row, top_row), axis=0)
    simg = bpy.data.images.new(
        "RelightShowcase",
        width=args.resolution * 2,
        height=args.resolution * 2,
        alpha=True,
    )
    simg.pixels[:] = sheet.reshape(-1).tolist()
    sheet_path = out_dir / "relighting_showcase.png"
    simg.filepath_raw = str(sheet_path)
    simg.file_format = "PNG"
    simg.save()
    bpy.data.images.remove(simg)

    manifest: dict[str, Any] = {
        "asset": str(asset),
        "cycles_device": used_dev,
        "has_per_vertex_pbr_rm": has_rm,
        "showcase_png": str(sheet_path),
    }
    (out_dir / "relight_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
