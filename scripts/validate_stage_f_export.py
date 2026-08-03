"""Extract edited geometry, export assets, and render one held-out GGX view."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required for stage F export validation") from exc

from gvls.data.nerf_synthetic import load_scene_frames
from gvls.data.rays import make_rays
from gvls.geometry.topology import seal_unresolved_cavities
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync
from gvls.io.export_mesh import (
    export_mesh_assets,
    export_report_dict,
    extract_mesh,
    extract_preview_mesh,
)
from gvls.io.sdf import load_dense_sdf, save_dense_sdf
from gvls.render.contracts import TorchRayBundle
from gvls.render.ggx import (
    linear_rgb_to_srgb,
    load_ggx_style,
    shade_render_batch,
)
from gvls.render.neus import NeuSSilhouetteRenderer


def _atomic_png(path: Path, rgb: np.ndarray) -> None:
    token = f"{os.getpid()}.{uuid.uuid4().hex}"
    temporary = path.with_name(f".{path.name}.{token}.tmp")
    try:
        stream = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(
            stream,
            format="PNG",
            compress_level=9,
        )
        write_bytes_fsync(temporary, stream.getvalue())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _inverse_scale(resolution: int) -> float:
    return {64: 16.0, 128: 64.0, 192: 128.0}[resolution]


def _silhouette_iou(prediction: np.ndarray, target: np.ndarray) -> float:
    union = int(np.count_nonzero(prediction | target))
    intersection = int(np.count_nonzero(prediction & target))
    return 1.0 if union == 0 else intersection / union


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sdf",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "stage_f" / "lego_edited_64.npz",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "stage_f_export",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda:0"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )

    source_sdf = load_dense_sdf(args.sdf)
    sdf, topology_sanitization = seal_unresolved_cavities(source_sdf)
    style = load_ggx_style(PROJECT_ROOT / "configs" / "material.yaml")
    resolution_eligible = sdf.spec.resolution == 192
    mesh = extract_mesh(sdf) if resolution_eligible else extract_preview_mesh(sdf)
    mesh_report = export_mesh_assets(
        mesh,
        sdf.spec.bounds,
        args.output_dir,
        stem="lego_edited" if resolution_eligible else "lego_edited_preview",
        material=style.material,
        light=style.light,
    )

    image_size = 200
    held_out = load_scene_frames(
        PROJECT_ROOT / "data" / "raw" / "nerf_synthetic" / "lego",
        "val",
        [0],
        image_size=image_size,
    )
    v, u = np.meshgrid(
        np.arange(image_size, dtype=np.int64),
        np.arange(image_size, dtype=np.int64),
        indexing="ij",
    )
    pixels = np.ascontiguousarray(
        np.stack((u.reshape(-1), v.reshape(-1)), axis=1),
        dtype=np.int64,
    )
    source_phi = torch.from_numpy(np.array(source_sdf.phi, copy=True)).to(device)
    phi = torch.from_numpy(np.array(sdf.phi, copy=True)).to(device)
    bounds = torch.from_numpy(np.array(sdf.spec.bounds, copy=True)).to(device)
    renderer = (
        NeuSSilhouetteRenderer(inverse_scale=_inverse_scale(sdf.spec.resolution))
        .to(device)
        .eval()
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rgb_parts: list[np.ndarray] = []
    silhouette_parts: list[np.ndarray] = []
    source_silhouette_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, pixels.shape[0], 8192):
            stop = min(start + 8192, pixels.shape[0])
            ray_numpy = make_rays(
                held_out.cameras,
                np.zeros(stop - start, dtype=np.int64),
                np.ascontiguousarray(pixels[start:stop], dtype=np.int64),
            )
            rays = TorchRayBundle.from_numpy(ray_numpy, device)
            source_silhouette_parts.append(
                renderer(source_phi, bounds, rays).silhouette.cpu().numpy()
            )
            render = renderer(phi, bounds, rays)
            shaded = shade_render_batch(render, rays, style)
            rgb_parts.append(
                linear_rgb_to_srgb(shaded.composited_rgb).cpu().numpy()
            )
            silhouette_parts.append(render.silhouette.cpu().numpy())
    rgb = np.concatenate(rgb_parts, axis=0).reshape(image_size, image_size, 3)
    silhouette = np.concatenate(silhouette_parts, axis=0).reshape(
        image_size,
        image_size,
    )
    source_silhouette = np.concatenate(
        source_silhouette_parts,
        axis=0,
    ).reshape(image_size, image_size)
    prediction = silhouette >= 0.5
    source_prediction = source_silhouette >= 0.5
    target = held_out.silhouettes.mask[0]
    silhouette_iou = _silhouette_iou(prediction, target)
    source_silhouette_iou = _silhouette_iou(source_prediction, target)
    silhouette_iou_delta = silhouette_iou - source_silhouette_iou
    maximum_iou_degradation = 0.001
    if silhouette_iou_delta < -maximum_iou_degradation:
        raise RuntimeError("topology sanitization degraded held-out silhouette IoU")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sanitized_sdf_path = (
        args.output_dir / f"lego_edited_sanitized_{sdf.spec.resolution}.npz"
    )
    save_dense_sdf(sanitized_sdf_path, sdf)
    image_path = args.output_dir / "novel_view_000.png"
    rgb_uint8 = np.clip(np.rint(rgb * 255.0), 0.0, 255.0).astype(np.uint8)
    _atomic_png(image_path, rgb_uint8)
    manifest = {
        "device": str(device),
        "glb_path": mesh_report.glb_path,
        "glb_sha256": mesh_report.glb_sha256,
        "input_sdf_path": str(args.sdf.resolve()),
        "input_sdf_sha256": sha256_file(args.sdf),
        "mesh": export_report_dict(mesh_report)["topology"],
        "novel_view_path": str(image_path.resolve()),
        "novel_view_sha256": sha256_file(image_path),
        "ply_path": mesh_report.ply_path,
        "ply_sha256": mesh_report.ply_sha256,
        "release_ready": False,
        "resolution": sdf.spec.resolution,
        "resolution_eligible": resolution_eligible,
        "sanitized_sdf_path": str(sanitized_sdf_path.resolve()),
        "sanitized_sdf_sha256": sha256_file(sanitized_sdf_path),
        "schema_version": 1,
        "silhouette_iou": silhouette_iou,
        "silhouette_iou_delta": silhouette_iou_delta,
        "source_silhouette_iou": source_silhouette_iou,
        "topology_sanitization": asdict(topology_sanitization),
        "maximum_iou_degradation": maximum_iou_degradation,
    }
    manifest_path = args.output_dir / "asset_manifest.json"
    temporary_manifest = manifest_path.with_name(
        f".{manifest_path.name}.{os.getpid()}.tmp"
    )
    write_bytes_fsync(temporary_manifest, canonical_json_bytes(manifest))
    os.replace(temporary_manifest, manifest_path)
    result = {
        **manifest,
        "asset_manifest_path": str(manifest_path.resolve()),
        "cuda_device": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "peak_memory_bytes": (
            int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
        ),
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
