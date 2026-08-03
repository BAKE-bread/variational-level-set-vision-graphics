"""Evaluate the seven remaining NeRF Synthetic scenes without Lego-specific CG."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required for multiscene validation") from exc

from gvls.data.nerf_synthetic import EXPECTED_SPLIT_COUNTS, load_scene_frames
from gvls.data.rays import make_rays
from gvls.engine.multiscene_acceptance import (
    BATCH_SCENES,
    batch_geometry_gate,
    prepare_frozen_geometry,
    scene_geometry_gate,
)
from gvls.engine.multiview import (
    ViewSilhouetteMetrics,
    evaluate_silhouette_view,
    summarize_silhouette_views,
)
from gvls.engine.schedule import scale_spec
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync
from gvls.io.checkpoint import CheckpointStore
from gvls.io.multiscene_report import (
    SCHEMA_VERSION,
    audit_training_lineage,
    evaluation_contract,
)
from gvls.render.contracts import TorchRayBundle
from gvls.render.neus import NeuSSilhouetteRenderer

IMAGE_SIZE = 200
RAY_BATCH_SIZE = 8192
BOUNDARY_TOLERANCE_PIXELS = 2.0


def _render_split(
    label: str,
    sdf: Any,
    scene: Any,
    device: torch.device,
) -> tuple[tuple[ViewSilhouetteMetrics, ...], dict[str, float]]:
    v, u = np.meshgrid(
        np.arange(IMAGE_SIZE, dtype=np.int64),
        np.arange(IMAGE_SIZE, dtype=np.int64),
        indexing="ij",
    )
    pixels = np.ascontiguousarray(
        np.stack((u.reshape(-1), v.reshape(-1)), axis=1),
        dtype=np.int64,
    )
    phi = torch.from_numpy(np.array(sdf.phi, copy=True)).to(device)
    bounds = torch.from_numpy(np.array(sdf.spec.bounds, copy=True)).to(device)
    renderer = (
        NeuSSilhouetteRenderer(
            inverse_scale=scale_spec(sdf.spec.resolution).inverse_scale
        )
        .to(device)
        .eval()
    )
    metrics: list[ViewSilhouetteMetrics] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for view_index in range(scene.cameras.view_count):
            parts: list[np.ndarray] = []
            for start in range(0, pixels.shape[0], RAY_BATCH_SIZE):
                stop = min(start + RAY_BATCH_SIZE, pixels.shape[0])
                ray_numpy = make_rays(
                    scene.cameras,
                    np.full(stop - start, view_index, dtype=np.int64),
                    np.ascontiguousarray(pixels[start:stop], dtype=np.int64),
                )
                render = renderer(
                    phi,
                    bounds,
                    TorchRayBundle.from_numpy(ray_numpy, device),
                )
                parts.append(render.silhouette[:, 0].cpu().numpy())
            probability = np.ascontiguousarray(
                np.concatenate(parts).reshape(IMAGE_SIZE, IMAGE_SIZE),
                dtype=np.float32,
            )
            view_id = int(scene.silhouettes.view_id[view_index])
            metrics.append(
                evaluate_silhouette_view(
                    probability,
                    scene.silhouettes.mask[view_index],
                    view_id=view_id,
                    boundary_tolerance_pixels=BOUNDARY_TOLERANCE_PIXELS,
                )
            )
            if (view_index + 1) % 25 == 0:
                print(
                    f"{label}: evaluated {view_index + 1}/"
                    f"{scene.cameras.view_count} views",
                    file=sys.stderr,
                    flush=True,
                )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return tuple(metrics), {"elapsed_seconds": time.perf_counter() - started}


def _split_report(
    metrics: tuple[ViewSilhouetteMetrics, ...],
    runtime: dict[str, float],
) -> dict[str, Any]:
    summary = asdict(
        summarize_silhouette_views(
            metrics,
            image_height=IMAGE_SIZE,
            image_width=IMAGE_SIZE,
            boundary_tolerance_pixels=BOUNDARY_TOLERANCE_PIXELS,
        )
    )
    return {
        "per_view": [asdict(metric) for metric in metrics],
        "runtime": runtime,
        "summary": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--training-root",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "training_multiscene_v6",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
    )
    parser.add_argument(
        "--dataset-manifest",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "manifests"
            / "nerf_synthetic.sha256.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT / "artifacts" / "multiscene_geometry_evaluation.json"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "base.yaml",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda:0"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    training_root = args.training_root.resolve(strict=True)
    dataset_root = args.dataset_root.resolve(strict=True)
    manifest_path = args.dataset_manifest.resolve(strict=True)
    config_path = args.config.resolve(strict=True)
    config_hash = sha256_file(config_path)
    manifest_hash = sha256_file(manifest_path)

    scene_reports: dict[str, Any] = {}
    scene_gates: dict[str, dict[str, Any]] = {}
    for scene_name in BATCH_SCENES:
        lineage = audit_training_lineage(
            training_root / scene_name,
            config_sha256=config_hash,
            manifest_sha256=manifest_hash,
        )
        candidate = lineage["candidate_checkpoint"]
        loaded = CheckpointStore().load(
            candidate["path"],
            device="cpu",
            expected_config_sha256=config_hash,
            expected_dataset_manifest_sha256=manifest_hash,
        )
        frozen = prepare_frozen_geometry(
            loaded.payload.phi,
            loaded.metadata.grid_resolution,
        )
        split_reports: dict[str, Any] = {}
        for split_name in ("train", "val"):
            scene = load_scene_frames(
                dataset_root / scene_name,
                split_name,
                range(EXPECTED_SPLIT_COUNTS[split_name]),
                image_size=IMAGE_SIZE,
            )
            metrics, runtime = _render_split(
                f"{scene_name}/{split_name}",
                frozen.sdf,
                scene,
                device,
            )
            split_reports[split_name] = _split_report(metrics, runtime)
        gate = scene_geometry_gate(
            split_reports["train"]["summary"],
            split_reports["val"]["summary"],
            frozen.evidence,
            lineage,
        )
        scene_gates[scene_name] = gate
        scene_reports[scene_name] = {
            "gate": gate,
            "geometry": frozen.evidence,
            "train": split_reports["train"],
            "training_lineage": lineage,
            "validation": split_reports["val"],
        }
        print(
            json.dumps(
                {
                    "failed_checks": gate["failed_checks"],
                    "scene": scene_name,
                    "train_iou_mean": split_reports["train"]["summary"][
                        "silhouette_iou_mean"
                    ],
                    "validation_boundary_f_score_mean": split_reports["val"][
                        "summary"
                    ]["boundary_f_score_mean"],
                    "validation_iou_mean": split_reports["val"]["summary"][
                        "silhouette_iou_mean"
                    ],
                },
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )
    aggregate = batch_geometry_gate(scene_gates)
    report = {
        "aggregate_gate": aggregate,
        "cuda_device": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "device": str(device),
        "evaluation_contract": evaluation_contract(),
        "inputs": {
            "config_path": str(config_path),
            "config_sha256": config_hash,
            "dataset_manifest_path": str(manifest_path),
            "dataset_manifest_sha256": manifest_hash,
            "dataset_root": str(dataset_root),
            "training_root": str(training_root),
        },
        "peak_memory_bytes": (
            int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
        ),
        "scenes": scene_reports,
        "schema_version": SCHEMA_VERSION,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_fsync(output, canonical_json_bytes(report))
    print(
        json.dumps(
            {
                **aggregate,
                "device": str(device),
                "peak_memory_bytes": report["peak_memory_bytes"],
                "report_path": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
