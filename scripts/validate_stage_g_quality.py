"""Run complete multi-view and mesh-quality validation for one CG asset lineage."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required for stage G quality validation") from exc

from gvls.data.contracts import SceneSplit
from gvls.data.nerf_synthetic import EXPECTED_SPLIT_COUNTS, load_scene_frames
from gvls.data.rays import make_rays
from gvls.engine.appearance import (
    VertexAppearance,
    bake_vertex_appearance,
    evaluate_vertex_appearance,
    linear_rgb_to_srgb_numpy,
    transfer_vertex_appearance,
)
from gvls.engine.multiview import (
    ViewSilhouetteMetrics,
    evaluate_silhouette_view,
    summarize_silhouette_views,
)
from gvls.engine.schedule import scale_spec
from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.geometry.quality import evaluate_mesh_sdf_quality
from gvls.geometry.topology import seal_unresolved_cavities
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync
from gvls.io.checkpoint import CheckpointStore
from gvls.io.export_mesh import (
    MeshData,
    export_mesh_assets,
    export_report_dict,
    extract_mesh,
    extract_preview_mesh,
)
from gvls.io.sdf import load_dense_sdf, save_dense_sdf
from gvls.render.contracts import TorchRayBundle
from gvls.render.ggx import (
    GGXStyle,
    load_ggx_style,
)
from gvls.render.neus import NeuSSilhouetteRenderer

EVALUATION_IMAGE_SIZE = 200
BOUNDARY_TOLERANCE_PIXELS = 2.0
RAY_BATCH_SIZE = 8192
PREVIEW_VIEW_IDS = (0, 12, 25, 37, 50, 62, 75, 87)
PRESENTATION_INVERSE_SCALE = 128.0
MIN_RECONSTRUCTION_IOU_MEAN = 0.95
MIN_RECONSTRUCTION_BOUNDARY_F_MEAN = 0.92
MAX_SURFACE_RESIDUAL_VOXELS = 0.25
MIN_NORMAL_ALIGNMENT_MEAN = 0.95
MAX_EIKONAL_ABS_ERROR_MEAN = 0.15
MIN_APPEARANCE_OBSERVED_VERTEX_FRACTION = 0.68
MIN_APPEARANCE_OBSERVED_SURFACE_AREA_FRACTION = 0.66
MAX_APPEARANCE_HELD_OUT_RGB_MAE = 0.11
MIN_APPEARANCE_HELD_OUT_RGB_PSNR = 15.5
MIN_APPEARANCE_PSNR_GAIN_OVER_FIXED = 5.0


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RuntimeError(f"duplicate edit-audit key: {key}")
        result[key] = value
    return result


def _verify_lineage(
    audit_path: Path,
    checkpoint_sha256: str,
    edited_sdf_path: Path,
) -> dict[str, Any]:
    try:
        raw = audit_path.read_text(encoding="utf-8")
        audit = json.loads(raw, object_pairs_hook=_reject_duplicate_pairs)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("cannot decode edit audit JSON") from exc
    if not isinstance(audit, dict) or audit.get("schema_version") != 1:
        raise RuntimeError("edit audit schema_version is incompatible")
    checkpoint = audit.get("checkpoint")
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("tensor_sha256") != checkpoint_sha256
    ):
        raise RuntimeError("edited SDF was not derived from the supplied checkpoint")
    if (
        audit.get("edited_sdf_file") != edited_sdf_path.name
        or audit.get("edited_sdf_sha256") != sha256_file(edited_sdf_path)
    ):
        raise RuntimeError("edited SDF does not match its hash-linked audit")
    return audit


def _mesh_for_sdf(sdf: DenseSDF) -> MeshData:
    return (
        extract_mesh(sdf)
        if sdf.spec.resolution == 192
        else extract_preview_mesh(sdf)
    )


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


def _render_multiview(
    label: str,
    sdf: DenseSDF,
    scene: SceneSplit,
    style: GGXStyle,
    output_dir: Path,
    device: torch.device,
    mesh: MeshData,
    appearance: VertexAppearance,
) -> tuple[tuple[ViewSilhouetteMetrics, ...], dict[str, Any]]:
    image_size = EVALUATION_IMAGE_SIZE
    v, u = np.meshgrid(
        np.arange(image_size, dtype=np.int64),
        np.arange(image_size, dtype=np.int64),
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
    presentation_renderer = (
        renderer
        if renderer.inverse_scale == PRESENTATION_INVERSE_SCALE
        else NeuSSilhouetteRenderer(
            inverse_scale=PRESENTATION_INVERSE_SCALE
        )
        .to(device)
        .eval()
    )
    if appearance.vertex_count != mesh.vertices.shape[0]:
        raise RuntimeError("preview appearance and mesh vertex counts differ")
    appearance_tree = cKDTree(mesh.vertices)
    preview_dir = output_dir / "previews" / label
    preview_dir.mkdir(parents=True, exist_ok=True)
    metrics: list[ViewSilhouetteMetrics] = []
    start_time = time.perf_counter()
    with torch.inference_mode():
        for view_index in range(scene.cameras.view_count):
            silhouette_parts: list[np.ndarray] = []
            rgb_parts: list[np.ndarray] = []
            is_preview = view_index in PREVIEW_VIEW_IDS
            for start in range(0, pixels.shape[0], RAY_BATCH_SIZE):
                stop = min(start + RAY_BATCH_SIZE, pixels.shape[0])
                ray_numpy = make_rays(
                    scene.cameras,
                    np.full(stop - start, view_index, dtype=np.int64),
                    np.ascontiguousarray(pixels[start:stop], dtype=np.int64),
                )
                rays = TorchRayBundle.from_numpy(ray_numpy, device)
                render = renderer(phi, bounds, rays)
                silhouette_parts.append(render.silhouette.cpu().numpy())
                if is_preview:
                    presentation_render = (
                        render
                        if presentation_renderer is renderer
                        else presentation_renderer(phi, bounds, rays)
                    )
                    alpha = presentation_render.silhouette[:, 0].cpu().numpy()
                    conditional_depth = (
                        presentation_render.depth[:, 0]
                        / presentation_render.silhouette[:, 0].clamp_min(1e-6)
                    )
                    hit_points = (
                        rays.origin
                        + rays.direction * conditional_depth[:, None]
                    ).cpu().numpy()
                    hit = alpha > 1e-4
                    surface_linear = np.zeros(
                        (stop - start, 3),
                        dtype=np.float32,
                    )
                    if bool(np.any(hit)):
                        _, nearest = appearance_tree.query(
                            hit_points[hit],
                            k=1,
                            workers=1,
                        )
                        surface_linear[hit] = appearance.linear_rgb[nearest]
                    surface_srgb = linear_rgb_to_srgb_numpy(surface_linear)
                    background = np.asarray(
                        style.background_color,
                        dtype=np.float32,
                    )[None, :]
                    rgb_parts.append(
                        surface_srgb * alpha[:, None]
                        + background * (1.0 - alpha[:, None])
                    )
            probability = np.ascontiguousarray(
                np.concatenate(silhouette_parts, axis=0).reshape(
                    image_size,
                    image_size,
                ),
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
            if is_preview:
                rgb = np.concatenate(rgb_parts, axis=0).reshape(
                    image_size,
                    image_size,
                    3,
                )
                rgb_uint8 = np.clip(np.rint(rgb * 255.0), 0.0, 255.0).astype(
                    np.uint8
                )
                _atomic_png(preview_dir / f"view_{view_id:03d}.png", rgb_uint8)
            if (view_index + 1) % 10 == 0:
                print(
                    f"{label}: rendered "
                    f"{view_index + 1}/{scene.cameras.view_count} views",
                    file=sys.stderr,
                    flush=True,
                )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return tuple(metrics), {
        "elapsed_seconds": time.perf_counter() - start_time,
        "preview_directory": str(preview_dir.resolve()),
        "preview_mode": "unlit_vertex_color_nearest_surface",
        "preview_view_ids": list(PREVIEW_VIEW_IDS),
    }


def _asset_report(
    label: str,
    sdf: DenseSDF,
    mesh: MeshData,
    appearance: VertexAppearance,
    output_dir: Path,
    style: GGXStyle,
) -> tuple[MeshData, dict[str, Any]]:
    if appearance.vertex_count != mesh.vertices.shape[0]:
        raise RuntimeError("asset appearance and mesh vertex counts differ")
    export = export_mesh_assets(
        mesh,
        sdf.spec.bounds,
        output_dir / "assets",
        stem=f"lego_{label}"
        if sdf.spec.resolution == 192
        else f"lego_{label}_preview",
        material=style.material,
        light=style.light,
        vertex_colors_linear=appearance.linear_rgb,
    )
    mesh_sdf = evaluate_mesh_sdf_quality(
        sdf,
        mesh.vertices,
        mesh.faces,
        mesh.vertex_normals,
    )
    return mesh, {
        "export": export_report_dict(export),
        "mesh_sdf_quality": asdict(mesh_sdf),
    }


def _gate(
    reconstruction_summary: dict[str, Any],
    reconstruction_asset: dict[str, Any],
    edited_asset: dict[str, Any],
    appearance_bake: dict[str, Any],
    appearance_validation: dict[str, Any],
    resolution: int,
    stage_iteration: int,
) -> dict[str, Any]:
    required_stage_iterations = scale_spec(resolution).iterations
    reconstruction_quality = reconstruction_asset["mesh_sdf_quality"]
    reconstruction_topology = reconstruction_asset["export"]["topology"]
    edited_quality = edited_asset["mesh_sdf_quality"]
    edited_topology = edited_asset["export"]["topology"]
    checks = {
        "appearance_asset_encoding": (
            reconstruction_asset["export"]["vertex_color_mode"]
            == "multi_view_linear"
            and edited_asset["export"]["vertex_color_mode"]
            == "multi_view_linear"
            and reconstruction_asset["export"]["glb_vertex_color_sha256"]
            is not None
            and edited_asset["export"]["glb_vertex_color_sha256"] is not None
        ),
        "appearance_held_out_rgb_mae": (
            appearance_validation["rgb_mae_srgb"]
            <= MAX_APPEARANCE_HELD_OUT_RGB_MAE
        ),
        "appearance_held_out_rgb_psnr": (
            appearance_validation["rgb_psnr_srgb"]
            >= MIN_APPEARANCE_HELD_OUT_RGB_PSNR
        ),
        "appearance_observed_surface_area": (
            appearance_bake["observed_surface_area_fraction"]
            >= MIN_APPEARANCE_OBSERVED_SURFACE_AREA_FRACTION
        ),
        "appearance_observed_vertices": (
            appearance_bake["observed_vertex_fraction"]
            >= MIN_APPEARANCE_OBSERVED_VERTEX_FRACTION
        ),
        "appearance_psnr_gain_over_fixed": (
            appearance_validation["psnr_gain_over_fixed_material"]
            >= MIN_APPEARANCE_PSNR_GAIN_OVER_FIXED
        ),
        "appearance_view_contract": (
            appearance_bake["source_view_count"]
            == EXPECTED_SPLIT_COUNTS["train"]
            and appearance_validation["target_view_count"]
            == EXPECTED_SPLIT_COUNTS["val"]
        ),
        "boundary_f_score_mean": (
            reconstruction_summary["boundary_f_score_mean"]
            >= MIN_RECONSTRUCTION_BOUNDARY_F_MEAN
        ),
        "edited_eikonal_abs_error_mean": (
            edited_quality["eikonal_abs_error_mean"]
            <= MAX_EIKONAL_ABS_ERROR_MEAN
        ),
        "edited_normal_alignment_mean": (
            edited_quality["normal_alignment_mean"] >= MIN_NORMAL_ALIGNMENT_MEAN
        ),
        "edited_surface_residual_voxels": (
            edited_quality["surface_vertex_abs_sdf_max_voxels"]
            <= MAX_SURFACE_RESIDUAL_VOXELS
        ),
        "edited_topology": (
            edited_topology["watertight"]
            and edited_topology["winding_consistent"]
            and edited_topology["outward"]
            and edited_topology["cavity_shells"] == 0
        ),
        "reconstruction_eikonal_abs_error_mean": (
            reconstruction_quality["eikonal_abs_error_mean"]
            <= MAX_EIKONAL_ABS_ERROR_MEAN
        ),
        "reconstruction_normal_alignment_mean": (
            reconstruction_quality["normal_alignment_mean"]
            >= MIN_NORMAL_ALIGNMENT_MEAN
        ),
        "resolution_192": resolution == 192,
        "silhouette_iou_mean": (
            reconstruction_summary["silhouette_iou_mean"]
            >= MIN_RECONSTRUCTION_IOU_MEAN
        ),
        "training_stage_complete": (
            stage_iteration == required_stage_iterations
        ),
        "reconstruction_surface_residual_voxels": (
            reconstruction_quality["surface_vertex_abs_sdf_max_voxels"]
            <= MAX_SURFACE_RESIDUAL_VOXELS
        ),
        "reconstruction_topology": (
            reconstruction_topology["watertight"]
            and reconstruction_topology["winding_consistent"]
            and reconstruction_topology["outward"]
            and reconstruction_topology["cavity_shells"] == 0
        ),
    }
    return {
        "checks": checks,
        "failed_checks": sorted(
            name for name, passed in checks.items() if not passed
        ),
        "release_ready": all(checks.values()),
        "thresholds": {
            "maximum_appearance_held_out_rgb_mae": (
                MAX_APPEARANCE_HELD_OUT_RGB_MAE
            ),
            "maximum_eikonal_abs_error_mean": MAX_EIKONAL_ABS_ERROR_MEAN,
            "maximum_surface_residual_voxels": MAX_SURFACE_RESIDUAL_VOXELS,
            "minimum_appearance_held_out_rgb_psnr": (
                MIN_APPEARANCE_HELD_OUT_RGB_PSNR
            ),
            "minimum_appearance_observed_surface_area_fraction": (
                MIN_APPEARANCE_OBSERVED_SURFACE_AREA_FRACTION
            ),
            "minimum_appearance_observed_vertex_fraction": (
                MIN_APPEARANCE_OBSERVED_VERTEX_FRACTION
            ),
            "minimum_appearance_psnr_gain_over_fixed": (
                MIN_APPEARANCE_PSNR_GAIN_OVER_FIXED
            ),
            "minimum_boundary_f_score_mean": MIN_RECONSTRUCTION_BOUNDARY_F_MEAN,
            "minimum_normal_alignment_mean": MIN_NORMAL_ALIGNMENT_MEAN,
            "minimum_silhouette_iou_mean": MIN_RECONSTRUCTION_IOU_MEAN,
            "required_resolution": 192,
            "required_stage_iterations": required_stage_iterations,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts"
        / "training_smoke"
        / "lego"
        / "latest.safetensors",
    )
    parser.add_argument(
        "--edited-sdf",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "stage_f" / "lego_edited_64.npz",
    )
    parser.add_argument("--edit-audit", type=Path)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "stage_g_quality",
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
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    config_hash = sha256_file(PROJECT_ROOT / "configs" / "base.yaml")
    manifest_hash = sha256_file(
        PROJECT_ROOT / "data" / "manifests" / "nerf_synthetic.sha256.json"
    )
    loaded = CheckpointStore().load(
        args.checkpoint,
        device="cpu",
        expected_config_sha256=config_hash,
        expected_dataset_manifest_sha256=manifest_hash,
    )
    audit_path = (
        args.edit_audit
        if args.edit_audit is not None
        else args.edited_sdf.parent / "lego_edit_audit.json"
    )
    audit = _verify_lineage(
        audit_path,
        loaded.metadata.tensor_sha256,
        args.edited_sdf,
    )
    bounds_numpy = np.array(
        [[-1.2, -1.2, -1.2], [1.2, 1.2, 1.2]],
        dtype=np.float32,
    )
    reconstruction_source = DenseSDF(
        phi=np.ascontiguousarray(loaded.payload.phi.cpu().numpy()),
        spec=GridSpec(
            resolution=loaded.metadata.grid_resolution,
            bounds=bounds_numpy,
        ),
    )
    edited_source = load_dense_sdf(args.edited_sdf)
    if edited_source.spec.resolution != reconstruction_source.spec.resolution:
        raise RuntimeError("edited SDF resolution does not match its checkpoint")
    reconstruction, reconstruction_sanitization = seal_unresolved_cavities(
        reconstruction_source
    )
    edited, edited_sanitization = seal_unresolved_cavities(edited_source)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reconstruction_sdf_path = (
        args.output_dir
        / f"lego_reconstructed_sanitized_{reconstruction.spec.resolution}.npz"
    )
    edited_sdf_path = (
        args.output_dir / f"lego_edited_sanitized_{edited.spec.resolution}.npz"
    )
    save_dense_sdf(reconstruction_sdf_path, reconstruction)
    save_dense_sdf(edited_sdf_path, edited)
    style = load_ggx_style(PROJECT_ROOT / "configs" / "material.yaml")
    reconstruction_mesh = _mesh_for_sdf(reconstruction)
    edited_mesh = _mesh_for_sdf(edited)
    training_scene = load_scene_frames(
        args.dataset_root / "lego",
        "train",
        range(EXPECTED_SPLIT_COUNTS["train"]),
        image_size=EVALUATION_IMAGE_SIZE,
    )
    appearance_start = time.perf_counter()
    reconstruction_appearance, appearance_bake_report = bake_vertex_appearance(
        reconstruction,
        reconstruction_mesh,
        training_scene,
        device,
    )
    edited_appearance, appearance_transfer_report = transfer_vertex_appearance(
        reconstruction,
        reconstruction_mesh,
        reconstruction_appearance,
        edited_mesh,
        style.material,
    )
    print(
        "appearance: fused "
        f"{appearance_bake_report.source_view_count} training views; "
        f"observed={appearance_bake_report.observed_vertex_fraction:.4f}",
        file=sys.stderr,
        flush=True,
    )
    _, reconstruction_asset = _asset_report(
        "reconstructed",
        reconstruction,
        reconstruction_mesh,
        reconstruction_appearance,
        args.output_dir,
        style,
    )
    _, edited_asset = _asset_report(
        "edited",
        edited,
        edited_mesh,
        edited_appearance,
        args.output_dir,
        style,
    )

    validation_scene = load_scene_frames(
        args.dataset_root / "lego",
        "val",
        range(EXPECTED_SPLIT_COUNTS["val"]),
        image_size=EVALUATION_IMAGE_SIZE,
    )
    appearance_validation_report = evaluate_vertex_appearance(
        reconstruction,
        reconstruction_mesh,
        reconstruction_appearance,
        validation_scene,
        style.material,
        device,
    )
    appearance_runtime = {
        "elapsed_seconds": time.perf_counter() - appearance_start,
    }
    print(
        "appearance: held-out "
        f"MAE={appearance_validation_report.rgb_mae_srgb:.5f}, "
        f"PSNR={appearance_validation_report.rgb_psnr_srgb:.3f} dB",
        file=sys.stderr,
        flush=True,
    )
    reconstruction_views, reconstruction_runtime = _render_multiview(
        "reconstructed",
        reconstruction,
        validation_scene,
        style,
        args.output_dir,
        device,
        reconstruction_mesh,
        reconstruction_appearance,
    )
    edited_views, edited_runtime = _render_multiview(
        "edited",
        edited,
        validation_scene,
        style,
        args.output_dir,
        device,
        edited_mesh,
        edited_appearance,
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
    current_scale = scale_spec(reconstruction.spec.resolution)
    appearance_bake = asdict(appearance_bake_report)
    appearance_validation = asdict(appearance_validation_report)
    gate = _gate(
        reconstruction_summary,
        reconstruction_asset,
        edited_asset,
        appearance_bake,
        appearance_validation,
        reconstruction.spec.resolution,
        loaded.metadata.stage_iteration,
    )
    training_diagnosis = {
        "remaining_stage_iterations": (
            current_scale.iterations - loaded.metadata.stage_iteration
        ),
        "stage_budget_iterations": current_scale.iterations,
        "stage_completion_fraction": (
            loaded.metadata.stage_iteration / current_scale.iterations
        ),
    }
    report = {
        "schema_version": 1,
        "evaluation_contract": {
            "boundary_tolerance_pixels": BOUNDARY_TOLERANCE_PIXELS,
            "image_size": EVALUATION_IMAGE_SIZE,
            "ray_batch_size": RAY_BATCH_SIZE,
            "presentation_inverse_scale": PRESENTATION_INVERSE_SCALE,
            "target_split": "val",
            "view_count": EXPECTED_SPLIT_COUNTS["val"],
            "appearance_source_split": "train",
            "appearance_target_split": "val",
        },
        "inputs": {
            "checkpoint_path": str(args.checkpoint.resolve()),
            "checkpoint_sha256": loaded.metadata.tensor_sha256,
            "checkpoint_global_iteration": loaded.metadata.global_iteration,
            "checkpoint_stage_iteration": loaded.metadata.stage_iteration,
            "edited_sdf_path": str(args.edited_sdf.resolve()),
            "edited_sdf_sha256": sha256_file(args.edited_sdf),
            "edit_audit_path": str(audit_path.resolve()),
            "edit_audit_checkpoint_sha256": audit["checkpoint"]["tensor_sha256"],
            "material_config_sha256": sha256_file(
                PROJECT_ROOT / "configs" / "material.yaml"
            ),
        },
        "reconstruction": {
            "asset": reconstruction_asset,
            "appearance_bake": appearance_bake,
            "appearance_held_out_validation": appearance_validation,
            "appearance_runtime": appearance_runtime,
            "evaluated_sdf_path": str(reconstruction_sdf_path.resolve()),
            "evaluated_sdf_sha256": sha256_file(reconstruction_sdf_path),
            "multiview": reconstruction_summary,
            "per_view": [asdict(metric) for metric in reconstruction_views],
            "runtime": reconstruction_runtime,
            "topology_sanitization": asdict(reconstruction_sanitization),
        },
        "edited_asset": {
            "asset": edited_asset,
            "appearance_transfer": asdict(appearance_transfer_report),
            "evaluated_sdf_path": str(edited_sdf_path.resolve()),
            "evaluated_sdf_sha256": sha256_file(edited_sdf_path),
            "multiview_observation_retention": edited_summary,
            "per_view_observation_retention": [
                asdict(metric) for metric in edited_views
            ],
            "runtime": edited_runtime,
            "topology_sanitization": asdict(edited_sanitization),
        },
        "edit_observation_delta": {
            "boundary_f_score_mean": (
                edited_summary["boundary_f_score_mean"]
                - reconstruction_summary["boundary_f_score_mean"]
            ),
            "silhouette_iou_mean": (
                edited_summary["silhouette_iou_mean"]
                - reconstruction_summary["silhouette_iou_mean"]
            ),
        },
        "training_diagnosis": training_diagnosis,
        "gate": gate,
        "device": str(device),
        "cuda_device": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "peak_memory_bytes": (
            int(torch.cuda.max_memory_allocated())
            if device.type == "cuda"
            else 0
        ),
    }
    report_path = args.output_dir / "geometry_quality.json"
    temporary = report_path.with_name(f".{report_path.name}.{os.getpid()}.tmp")
    write_bytes_fsync(temporary, canonical_json_bytes(report))
    os.replace(temporary, report_path)
    output = {
        "checkpoint_global_iteration": loaded.metadata.global_iteration,
        "device": str(device),
        "edit_iou_mean_delta": report["edit_observation_delta"][
            "silhouette_iou_mean"
        ],
        "edited_boundary_f_score_mean": edited_summary["boundary_f_score_mean"],
        "edited_silhouette_iou_mean": edited_summary["silhouette_iou_mean"],
        "held_out_rgb_mae_srgb": appearance_validation_report.rgb_mae_srgb,
        "held_out_rgb_psnr_srgb": appearance_validation_report.rgb_psnr_srgb,
        "failed_checks": gate["failed_checks"],
        "peak_memory_bytes": report["peak_memory_bytes"],
        "reconstruction_boundary_f_score_mean": reconstruction_summary[
            "boundary_f_score_mean"
        ],
        "reconstruction_silhouette_iou_mean": reconstruction_summary[
            "silhouette_iou_mean"
        ],
        "release_ready": gate["release_ready"],
        "remaining_stage_iterations": training_diagnosis[
            "remaining_stage_iterations"
        ],
        "report_path": str(report_path.resolve()),
        "resolution": reconstruction.spec.resolution,
        "view_count": EXPECTED_SPLIT_COUNTS["val"],
    }
    print(json.dumps(output, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
