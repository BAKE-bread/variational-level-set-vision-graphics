"""Render worst silhouette views and inspect boundary-loss spatial allocation."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required for boundary-loss diagnostics") from exc

from gvls.data.nerf_synthetic import load_scene_frames
from gvls.data.rays import make_rays
from gvls.data.training import build_boundary_distance_maps
from gvls.engine.multiscene_acceptance import prepare_frozen_geometry
from gvls.engine.multiview import evaluate_silhouette_view
from gvls.engine.schedule import scale_spec
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync
from gvls.io.checkpoint import CheckpointStore
from gvls.render.contracts import TorchRayBundle
from gvls.render.neus import NeuSSilhouetteRenderer

IMAGE_SIZE = 200
RAY_BATCH_SIZE = 8192
DEFAULT_VIEW_IDS = (26, 50)
NARROW_BAND_DECAY_PIXELS = 2.0


def _render_view(
    renderer: NeuSSilhouetteRenderer,
    phi: torch.Tensor,
    bounds: torch.Tensor,
    cameras: Any,
    view_index: int,
    device: torch.device,
) -> np.ndarray:
    v, u = np.meshgrid(
        np.arange(IMAGE_SIZE, dtype=np.int64),
        np.arange(IMAGE_SIZE, dtype=np.int64),
        indexing="ij",
    )
    pixels = np.ascontiguousarray(
        np.stack((u.reshape(-1), v.reshape(-1)), axis=1),
        dtype=np.int64,
    )
    parts: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, pixels.shape[0], RAY_BATCH_SIZE):
            stop = min(start + RAY_BATCH_SIZE, pixels.shape[0])
            ray_numpy = make_rays(
                cameras,
                np.full(stop - start, view_index, dtype=np.int64),
                np.ascontiguousarray(pixels[start:stop], dtype=np.int64),
            )
            render = renderer(
                phi,
                bounds,
                TorchRayBundle.from_numpy(ray_numpy, device),
            )
            parts.append(render.silhouette[:, 0].cpu().numpy())
    return np.ascontiguousarray(
        np.concatenate(parts).reshape(IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32,
    )


def _region_report(
    error: np.ndarray,
    target: np.ndarray,
    distance: np.ndarray,
    legacy_contribution: np.ndarray,
    narrow_contribution: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    absolute = np.abs(distance)
    regions = {
        "boundary_2px": absolute <= 2.0,
        "near_3_to_6px": (absolute > 2.0) & (absolute <= 6.0),
        "far_over_6px": absolute > 6.0,
    }
    legacy_total = float(legacy_contribution.sum(dtype=np.float64))
    narrow_total = float(narrow_contribution.sum(dtype=np.float64))
    report: dict[str, dict[str, float | int]] = {}
    for name, mask in regions.items():
        count = int(np.count_nonzero(mask))
        legacy_sum = float(legacy_contribution[mask].sum(dtype=np.float64))
        narrow_sum = float(narrow_contribution[mask].sum(dtype=np.float64))
        report[name] = {
            "absolute_error_mean": float(error[mask].mean(dtype=np.float64)),
            "foreground_fraction": float(target[mask].mean(dtype=np.float64)),
            "legacy_contribution_fraction": legacy_sum / legacy_total,
            "narrow_contribution_fraction": narrow_sum / narrow_total,
            "pixel_count": count,
            "pixel_fraction": count / int(mask.size),
        }
    return report


def _heatmap(values: np.ndarray) -> Image.Image:
    positive = values[values > 0.0]
    scale = float(np.percentile(positive, 99.0)) if positive.size else 1.0
    normalized = np.clip(values / max(scale, 1e-12), 0.0, 1.0)
    red = np.asarray(255.0 * normalized, dtype=np.uint8)
    green = np.asarray(255.0 * np.sqrt(normalized) * (1.0 - normalized), dtype=np.uint8)
    blue = np.asarray(64.0 * (1.0 - normalized), dtype=np.uint8)
    rgb = np.stack((red, green, blue), axis=2)
    return Image.fromarray(rgb, mode="RGB")


def _error_overlay(probability: np.ndarray, target: np.ndarray) -> Image.Image:
    prediction = probability >= 0.5
    rgb = np.zeros((*target.shape, 3), dtype=np.uint8)
    rgb[~prediction & ~target] = (20, 24, 30)
    rgb[prediction & target] = (220, 220, 220)
    rgb[prediction & ~target] = (238, 62, 53)
    rgb[~prediction & target] = (48, 119, 232)
    return Image.fromarray(rgb, mode="RGB")


def _panel(view_reports: list[dict[str, Any]]) -> bytes:
    labels = ("target", "probability", "FP red / FN blue", "legacy contribution", "narrow contribution")
    label_height = 20
    canvas = Image.new(
        "RGB",
        (IMAGE_SIZE * len(labels), (IMAGE_SIZE + label_height) * len(view_reports)),
        color=(245, 245, 245),
    )
    draw = ImageDraw.Draw(canvas)
    for row, report in enumerate(view_reports):
        target = report.pop("_target")
        probability = report.pop("_probability")
        legacy = report.pop("_legacy_contribution")
        narrow = report.pop("_narrow_contribution")
        images = (
            Image.fromarray(np.asarray(target, dtype=np.uint8) * 255, mode="L").convert("RGB"),
            Image.fromarray(np.asarray(probability * 255.0, dtype=np.uint8), mode="L").convert("RGB"),
            _error_overlay(probability, target),
            _heatmap(legacy),
            _heatmap(narrow),
        )
        y = row * (IMAGE_SIZE + label_height)
        for column, (label, image) in enumerate(zip(labels, images, strict=True)):
            x = column * IMAGE_SIZE
            draw.text((x + 4, y + 3), f"view {report['view_id']} | {label}", fill=(0, 0, 0))
            canvas.paste(image, (x, y + label_height))
    encoded = io.BytesIO()
    canvas.save(encoded, format="PNG", optimize=True)
    return encoded.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "training_multiscene_v6" / "ship" / "latest.safetensors",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
    )
    parser.add_argument(
        "--dataset-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "manifests" / "nerf_synthetic.sha256.json",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "base.yaml")
    parser.add_argument("--scene", default="ship")
    parser.add_argument("--view-ids", type=int, nargs="+", default=DEFAULT_VIEW_IDS)
    parser.add_argument(
        "--inverse-scale",
        type=float,
        help="diagnostic NeuS inverse scale; defaults to the frozen schedule",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "ship_boundary_diagnostic",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    if len(set(args.view_ids)) != len(args.view_ids):
        raise ValueError("view IDs must be unique")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda:0"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    checkpoint = args.checkpoint.resolve(strict=True)
    dataset_root = args.dataset_root.resolve(strict=True)
    config = args.config.resolve(strict=True)
    manifest = args.dataset_manifest.resolve(strict=True)
    loaded = CheckpointStore().load(
        checkpoint,
        device="cpu",
        expected_config_sha256=sha256_file(config),
        expected_dataset_manifest_sha256=sha256_file(manifest),
    )
    frozen = prepare_frozen_geometry(
        loaded.payload.phi,
        loaded.metadata.grid_resolution,
    )
    scene = load_scene_frames(
        dataset_root / args.scene,
        "val",
        args.view_ids,
        image_size=IMAGE_SIZE,
    )
    distances = build_boundary_distance_maps(scene.silhouettes)
    phi = torch.from_numpy(np.array(frozen.sdf.phi, copy=True)).to(device)
    bounds = torch.from_numpy(np.array(frozen.sdf.spec.bounds, copy=True)).to(device)
    spec = scale_spec(frozen.sdf.spec.resolution)
    renderer = NeuSSilhouetteRenderer(
        inverse_scale=(
            args.inverse_scale
            if args.inverse_scale is not None
            else spec.inverse_scale
        ),
        coarse_samples=spec.coarse_samples,
        importance_samples=spec.importance_samples,
    ).to(device).eval()

    reports: list[dict[str, Any]] = []
    for view_index, view_id in enumerate(args.view_ids):
        probability = _render_view(renderer, phi, bounds, scene.cameras, view_index, device)
        target = scene.silhouettes.mask[view_index]
        distance = distances[view_index]
        error = np.abs(probability - target.astype(np.float32))
        legacy_weight = np.abs(distance) / 20.0
        narrow_weight = np.exp(
            -np.maximum(np.abs(distance) - 1.0, 0.0) / NARROW_BAND_DECAY_PIXELS
        ).astype(np.float32, copy=False)
        legacy_contribution = np.ascontiguousarray(error * legacy_weight, dtype=np.float32)
        narrow_contribution = np.ascontiguousarray(error * narrow_weight, dtype=np.float32)
        reports.append(
            {
                "_legacy_contribution": legacy_contribution,
                "_narrow_contribution": narrow_contribution,
                "_probability": probability,
                "_target": target,
                "legacy_loss": float(legacy_contribution.mean(dtype=np.float64)),
                "metrics": asdict(
                    evaluate_silhouette_view(probability, target, view_id=view_id)
                ),
                "narrow_loss": float(
                    narrow_contribution.sum(dtype=np.float64)
                    / narrow_weight.sum(dtype=np.float64)
                ),
                "regions": _region_report(
                    error,
                    target,
                    distance,
                    legacy_contribution,
                    narrow_contribution,
                ),
                "view_id": view_id,
            }
        )

    png = _panel(reports)
    report = {
        "candidate_formula": "sum(abs(pred-target)*exp(-relu(abs(d)-1)/2))/sum(exp(-relu(abs(d)-1)/2))",
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "device": str(device),
        "image_size": IMAGE_SIZE,
        "inverse_scale": renderer.inverse_scale,
        "legacy_formula": "mean(abs(pred-target)*abs(d)/20)",
        "panel_sha256": hashlib.sha256(png).hexdigest(),
        "scene": args.scene,
        "views": reports,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    panel_path = output_dir / "boundary_diagnostic.png"
    report_path = output_dir / "boundary_diagnostic.json"
    write_bytes_fsync(panel_path, png)
    write_bytes_fsync(report_path, canonical_json_bytes(report))
    print(
        json.dumps(
            {
                "inverse_scale": renderer.inverse_scale,
                "panel_path": str(panel_path),
                "report_path": str(report_path),
                "views": [
                    {
                        "legacy_loss": item["legacy_loss"],
                        "narrow_loss": item["narrow_loss"],
                        "view_id": item["view_id"],
                    }
                    for item in reports
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
