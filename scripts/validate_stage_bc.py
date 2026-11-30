"""Run the phase B/C acceptance checks on one real NeRF Synthetic scene."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.data.nerf_synthetic import EXPECTED_SCENES, load_scene_split
from gvls.data.rays import make_rays, project_world_points, ray_aabb_intersection
from gvls.engine.initialize import initialize_visual_hull
from gvls.geometry.grid import GridSpec


def _evaluation_pixels(height: int, width: int, stride: int) -> np.ndarray:
    coordinates_u: NDArray[np.int64] = np.arange(
        stride // 2,
        width,
        stride,
        dtype=np.int64,
    )
    coordinates_v: NDArray[np.int64] = np.arange(
        stride // 2,
        height,
        stride,
        dtype=np.int64,
    )
    u, v = np.meshgrid(coordinates_u, coordinates_v, indexing="xy")
    return np.ascontiguousarray(np.stack((u.ravel(), v.ravel()), axis=1))


def _render_occupancy(
    occupancy: np.ndarray,
    spec: GridSpec,
    origins: np.ndarray,
    directions: np.ndarray,
    near: np.ndarray,
    far: np.ndarray,
    valid: np.ndarray,
    *,
    sample_count: int,
) -> np.ndarray:
    predicted = np.zeros(origins.shape[0], dtype=np.bool_)
    active = np.flatnonzero(valid & (far > near))
    if active.size == 0:
        return predicted
    fractions = np.linspace(0.0, 1.0, sample_count, dtype=np.float32)
    distance = near[active, None] + (far[active] - near[active])[:, None] * fractions
    points = (
        origins[active, None, :]
        + directions[active, None, :] * distance[:, :, None]
    )
    xyz = np.rint((points - spec.bounds[0]) / spec.spacing).astype(np.int64)
    xyz = np.clip(xyz, 0, spec.resolution - 1)
    hit = occupancy[xyz[:, :, 2], xyz[:, :, 1], xyz[:, :, 0]].any(axis=1)
    predicted[active] = hit
    return predicted


def _write_json_atomic(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=EXPECTED_SCENES, default="lego")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "stage_bc",
    )
    parser.add_argument("--evaluation-stride", type=int, default=4)
    parser.add_argument("--ray-samples", type=int, default=160)
    parser.add_argument(
        "--subvoxel-factor",
        type=int,
        choices=(1, 4),
        default=1,
    )
    args = parser.parse_args()
    if args.evaluation_stride <= 0 or args.ray_samples < 2:
        parser.error("evaluation-stride must be positive and ray-samples must be >=2")

    started = time.perf_counter()
    scene = load_scene_split(args.dataset_root / args.scene, "train")
    loaded_at = time.perf_counter()
    dense_sdf = initialize_visual_hull(
        scene,
        subvoxel_factor=args.subvoxel_factor,
    )
    initialized_at = time.perf_counter()
    occupancy = dense_sdf.phi[0, 0] < 0.0

    diagnostic_pixels = np.array(
        [
            [0, 0],
            [scene.cameras.width - 1, 0],
            [0, scene.cameras.height - 1],
            [scene.cameras.width - 1, scene.cameras.height - 1],
            [scene.cameras.width // 2, scene.cameras.height // 2],
        ],
        dtype=np.int64,
    )
    all_pixels = np.tile(diagnostic_pixels, (scene.cameras.view_count, 1))
    all_views: NDArray[np.int64] = np.repeat(
        np.arange(scene.cameras.view_count, dtype=np.int64),
        diagnostic_pixels.shape[0],
    )
    diagnostic_rays = make_rays(scene.cameras, all_views, all_pixels)
    diagnostic_points = (
        diagnostic_rays.origin + np.float32(2.0) * diagnostic_rays.direction
    )
    reprojection_errors: list[float] = []
    for view_index in range(scene.cameras.view_count):
        selection = all_views == view_index
        projected, depth = project_world_points(
            scene.cameras,
            view_index,
            diagnostic_points[selection],
        )
        if np.any(depth <= 0.0):
            raise RuntimeError("a generated forward ray projected behind its camera")
        reprojection_errors.append(
            float(np.max(np.abs(projected - diagnostic_pixels)))
        )

    evaluation_pixels = _evaluation_pixels(
        scene.cameras.height,
        scene.cameras.width,
        args.evaluation_stride,
    )
    iou_by_view: list[float] = []
    bounds = dense_sdf.spec.bounds
    for view_index in range(scene.cameras.view_count):
        view_indices = np.full(
            evaluation_pixels.shape[0],
            view_index,
            dtype=np.int64,
        )
        rays = make_rays(scene.cameras, view_indices, evaluation_pixels)
        near, far, valid = ray_aabb_intersection(rays, bounds)
        predicted = _render_occupancy(
            occupancy,
            dense_sdf.spec,
            rays.origin,
            rays.direction,
            near,
            far,
            valid,
            sample_count=args.ray_samples,
        )
        target = scene.silhouettes.mask[
            view_index,
            evaluation_pixels[:, 1],
            evaluation_pixels[:, 0],
        ]
        union = np.count_nonzero(predicted | target)
        intersection = np.count_nonzero(predicted & target)
        iou_by_view.append(float(intersection / union) if union else 1.0)

    boundary_positive = bool(
        np.all(dense_sdf.phi[0, 0, [0, -1], :, :] > 0.0)
        and np.all(dense_sdf.phi[0, 0, :, [0, -1], :] > 0.0)
        and np.all(dense_sdf.phi[0, 0, :, :, [0, -1]] > 0.0)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.subvoxel_factor == 1 else "_subvoxel4"
    sdf_path = args.output_dir / f"{args.scene}_initial_sdf_64{suffix}.npz"
    np.savez_compressed(
        sdf_path,
        phi=dense_sdf.phi,
        bounds=dense_sdf.spec.bounds,
        spacing=dense_sdf.spec.spacing,
        sign_convention=np.array("negative_inside"),
        schema_version=np.array(1, dtype=np.int64),
    )
    metrics: dict[str, object] = {
        "boundary_positive": boundary_positive,
        "foreground_ratio_max": float(
            scene.silhouettes.mask.reshape(scene.cameras.view_count, -1)
            .mean(axis=1)
            .max()
        ),
        "foreground_ratio_min": float(
            scene.silhouettes.mask.reshape(scene.cameras.view_count, -1)
            .mean(axis=1)
            .min()
        ),
        "initialization_seconds": initialized_at - loaded_at,
        "input_silhouette_iou_mean": float(np.mean(iou_by_view)),
        "input_silhouette_iou_min": float(np.min(iou_by_view)),
        "load_seconds": loaded_at - started,
        "occupied_voxel_count": int(np.count_nonzero(occupancy)),
        "occupied_voxel_ratio": float(np.mean(occupancy)),
        "phi_max": float(dense_sdf.phi.max()),
        "phi_min": float(dense_sdf.phi.min()),
        "ray_reprojection_error_px_max": float(max(reprojection_errors)),
        "resolution": dense_sdf.spec.resolution,
        "scene": args.scene,
        "sdf_path": str(sdf_path.resolve()),
        "subvoxel_factor": args.subvoxel_factor,
        "training_views": scene.cameras.view_count,
    }
    _write_json_atomic(
        metrics,
        args.output_dir / f"{args.scene}_metrics{suffix}.json",
    )
    print(json.dumps(metrics, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
