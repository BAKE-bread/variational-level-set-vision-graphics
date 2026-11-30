"""Evaluate one frozen Lego release candidate on all 200 untouched test views."""

from __future__ import annotations

import argparse
import json
import os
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
    raise SystemExit("PyTorch is required for final test evaluation") from exc

from gvls.data.manifest import build_dataset_manifest  # noqa: E402
from gvls.data.contracts import SceneSplit  # noqa: E402
from gvls.data.nerf_synthetic import (  # noqa: E402
    EXPECTED_SPLIT_COUNTS,
    load_scene_frames,
)
from gvls.data.rays import make_rays  # noqa: E402
from gvls.engine.appearance import evaluate_published_vertex_colors  # noqa: E402
from gvls.engine.final_test import final_test_gate  # noqa: E402
from gvls.engine.multiview import (  # noqa: E402
    ViewSilhouetteMetrics,
    evaluate_silhouette_view,
    summarize_silhouette_views,
)
from gvls.engine.schedule import scale_spec  # noqa: E402
from gvls.io.atomic import (  # noqa: E402
    canonical_json_bytes,
    sha256_file,
    write_bytes_fsync,
)
from gvls.io.checkpoint import CheckpointStore  # noqa: E402
from gvls.io.export_mesh import (  # noqa: E402
    extract_mesh,
    load_published_vertex_colors,
)
from gvls.io.release_lineage import validate_release_lineage_report  # noqa: E402
from gvls.io.sdf import load_dense_sdf  # noqa: E402
from gvls.geometry.grid import DenseSDF  # noqa: E402
from gvls.render.contracts import TorchRayBundle  # noqa: E402
from gvls.render.ggx import load_ggx_style  # noqa: E402
from gvls.render.neus import NeuSSilhouetteRenderer  # noqa: E402

EVALUATION_IMAGE_SIZE = 200
BOUNDARY_TOLERANCE_PIXELS = 2.0
RAY_BATCH_SIZE = 8192


def _object(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RuntimeError(f"{name} must be an object")
    return value


def _read_json(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read {name}") from exc
    return _object(value, name)


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"{name} must be a non-empty string")
    return value


def _validate_dataset_manifest(dataset_root: Path, manifest_path: Path) -> str:
    stored = _read_json(manifest_path, "dataset manifest")
    rebuilt = build_dataset_manifest(dataset_root)
    if canonical_json_bytes(stored) != canonical_json_bytes(rebuilt):
        raise RuntimeError("dataset files differ from the frozen manifest")
    return sha256_file(manifest_path)


def _render_silhouettes(
    label: str,
    sdf: DenseSDF,
    scene: SceneSplit,
    device: torch.device,
) -> tuple[tuple[ViewSilhouetteMetrics, ...], dict[str, Any]]:
    v, u = np.meshgrid(
        np.arange(EVALUATION_IMAGE_SIZE, dtype=np.int64),
        np.arange(EVALUATION_IMAGE_SIZE, dtype=np.int64),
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
                rays_numpy = make_rays(
                    scene.cameras,
                    np.full(stop - start, view_index, dtype=np.int64),
                    np.ascontiguousarray(pixels[start:stop], dtype=np.int64),
                )
                rays = TorchRayBundle.from_numpy(rays_numpy, device)
                parts.append(renderer(phi, bounds, rays).silhouette.cpu().numpy())
            probability = np.ascontiguousarray(
                np.concatenate(parts).reshape(
                    EVALUATION_IMAGE_SIZE,
                    EVALUATION_IMAGE_SIZE,
                ),
                dtype=np.float32,
            )
            metrics.append(
                evaluate_silhouette_view(
                    probability,
                    scene.silhouettes.mask[view_index],
                    view_id=int(scene.silhouettes.view_id[view_index]),
                    boundary_tolerance_pixels=BOUNDARY_TOLERANCE_PIXELS,
                )
            )
            if (view_index + 1) % 20 == 0:
                print(
                    f"{label}: evaluated {view_index + 1}/"
                    f"{scene.cameras.view_count} test views",
                    file=sys.stderr,
                    flush=True,
                )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return tuple(metrics), {"elapsed_seconds": time.perf_counter() - started}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lineage", type=Path, required=True)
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
        default=PROJECT_ROOT / "artifacts" / "final_test_evaluation.json",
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

    lineage = validate_release_lineage_report(args.lineage)
    geometry = _object(lineage.get("geometry_quality"), "lineage geometry")
    quality_path = Path(
        _string(geometry.get("path"), "geometry quality path")
    ).resolve(strict=True)
    quality = _read_json(quality_path, "geometry quality")
    quality_reconstruction = _object(
        quality.get("reconstruction"), "quality reconstruction"
    )
    quality_export = _object(
        _object(quality_reconstruction.get("asset"), "reconstruction asset").get(
            "export"
        ),
        "reconstruction export",
    )
    manifest_sha256 = _validate_dataset_manifest(
        args.dataset_root.resolve(strict=True),
        args.dataset_manifest.resolve(strict=True),
    )
    checkpoint = _object(geometry.get("checkpoint"), "lineage checkpoint")
    loaded = CheckpointStore().load(
        _string(checkpoint.get("path"), "checkpoint path"),
        device="cpu",
        expected_config_sha256=sha256_file(PROJECT_ROOT / "configs" / "base.yaml"),
        expected_dataset_manifest_sha256=manifest_sha256,
    )
    if loaded.metadata.stage_iteration != 8000 or loaded.metadata.grid_resolution != 192:
        raise RuntimeError("final test requires a completed 192^3 checkpoint")

    evaluated_sdfs = _object(geometry.get("evaluated_sdfs"), "evaluated SDFs")
    reconstruction_sdf = load_dense_sdf(
        _string(
            _object(
                evaluated_sdfs.get("reconstructed"), "reconstruction SDF"
            ).get("path"),
            "reconstruction SDF path",
        )
    )
    edited_sdf = load_dense_sdf(
        _string(
            _object(evaluated_sdfs.get("edited"), "edited SDF").get("path"),
            "edited SDF path",
        )
    )
    reconstruction_mesh = extract_mesh(reconstruction_sdf)
    assets = _object(geometry.get("assets"), "lineage assets")
    reconstructed_asset = _object(assets.get("reconstructed"), "reconstructed asset")
    expected_color_sha256 = quality_export.get("glb_vertex_color_sha256")
    if not isinstance(expected_color_sha256, str):
        raise RuntimeError("quality report lacks the published COLOR_0 hash")
    published_colors = load_published_vertex_colors(
        _string(reconstructed_asset.get("glb_path"), "reconstructed GLB path"),
        expected_vertex_count=reconstruction_mesh.vertices.shape[0],
        expected_rgba_sha256=expected_color_sha256,
    )
    test_scene = load_scene_frames(
        args.dataset_root / "lego",
        "test",
        range(EXPECTED_SPLIT_COUNTS["test"]),
        image_size=EVALUATION_IMAGE_SIZE,
    )
    style = load_ggx_style(PROJECT_ROOT / "configs" / "material.yaml")
    appearance_started = time.perf_counter()
    appearance_report = evaluate_published_vertex_colors(
        reconstruction_sdf,
        reconstruction_mesh,
        published_colors,
        test_scene,
        style.material,
        device,
    )
    appearance_runtime = {"elapsed_seconds": time.perf_counter() - appearance_started}
    reconstruction_views, reconstruction_runtime = _render_silhouettes(
        "reconstructed", reconstruction_sdf, test_scene, device
    )
    edited_views, edited_runtime = _render_silhouettes(
        "edited", edited_sdf, test_scene, device
    )
    reconstruction_summary = asdict(
        summarize_silhouette_views(
            reconstruction_views,
            image_height=EVALUATION_IMAGE_SIZE,
            image_width=EVALUATION_IMAGE_SIZE,
            boundary_tolerance_pixels=BOUNDARY_TOLERANCE_PIXELS,
        )
    )
    edited_summary = asdict(
        summarize_silhouette_views(
            edited_views,
            image_height=EVALUATION_IMAGE_SIZE,
            image_width=EVALUATION_IMAGE_SIZE,
            boundary_tolerance_pixels=BOUNDARY_TOLERANCE_PIXELS,
        )
    )
    appearance = asdict(appearance_report)
    gate = final_test_gate(reconstruction_summary, appearance)
    report = {
        "schema_version": 1,
        "evaluation_contract": {
            "appearance_input": "published_glb_quantized_linear_color_0",
            "boundary_tolerance_pixels": BOUNDARY_TOLERANCE_PIXELS,
            "candidate_policy": "frozen_no_selection_no_update",
            "image_size": EVALUATION_IMAGE_SIZE,
            "ray_batch_size": RAY_BATCH_SIZE,
            "scene": "lego",
            "target_split": "test",
            "view_count": EXPECTED_SPLIT_COUNTS["test"],
        },
        "inputs": {
            "checkpoint_sha256": loaded.metadata.tensor_sha256,
            "dataset_manifest_path": str(args.dataset_manifest.resolve()),
            "dataset_manifest_sha256": manifest_sha256,
            "geometry_quality_path": str(quality_path),
            "geometry_quality_sha256": sha256_file(quality_path),
            "release_lineage_path": lineage["report_path"],
            "release_lineage_sha256": lineage["report_sha256"],
            "reconstructed_glb_path": _string(
                reconstructed_asset.get("glb_path"), "reconstructed GLB path"
            ),
            "reconstructed_glb_sha256": _string(
                reconstructed_asset.get("glb_sha256"),
                "reconstructed GLB SHA-256",
            ),
            "reconstructed_glb_vertex_color_sha256": expected_color_sha256,
        },
        "reconstruction": {
            "appearance": appearance,
            "appearance_runtime": appearance_runtime,
            "multiview": reconstruction_summary,
            "per_view": [asdict(metric) for metric in reconstruction_views],
            "runtime": reconstruction_runtime,
        },
        "edited_asset": {
            "metric_semantics": "observation_retention_not_reconstruction_accuracy",
            "multiview_observation_retention": edited_summary,
            "per_view_observation_retention": [
                asdict(metric) for metric in edited_views
            ],
            "runtime": edited_runtime,
        },
        "gate": gate,
        "device": str(device),
        "cuda_device": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "peak_memory_bytes": (
            int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    write_bytes_fsync(temporary, canonical_json_bytes(report))
    os.replace(temporary, output)
    print(
        json.dumps(
            {
                "edited_boundary_f_score_mean": edited_summary[
                    "boundary_f_score_mean"
                ],
                "edited_silhouette_iou_mean": edited_summary[
                    "silhouette_iou_mean"
                ],
                "failed_checks": gate["failed_checks"],
                "peak_memory_bytes": report["peak_memory_bytes"],
                "release_ready": gate["release_ready"],
                "report_path": str(output),
                "rgb_mae_srgb": appearance["rgb_mae_srgb"],
                "rgb_psnr_srgb": appearance["rgb_psnr_srgb"],
                "schema_version": 1,
                "test_boundary_f_score_mean": reconstruction_summary[
                    "boundary_f_score_mean"
                ],
                "test_silhouette_iou_mean": reconstruction_summary[
                    "silhouette_iou_mean"
                ],
                "view_count": EXPECTED_SPLIT_COUNTS["test"],
            },
            sort_keys=True,
        )
    )
    return 0 if gate["release_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
