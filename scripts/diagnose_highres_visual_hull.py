"""Evaluate a direct 192-cubed visual hull as a representation diagnostic."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required for visual-hull diagnostics") from exc

from validate_multiscene_reconstruction import _render_split, _split_report

from gvls.data.nerf_synthetic import EXPECTED_SPLIT_COUNTS, load_scene_frames, load_scene_split
from gvls.engine.multiscene_acceptance import BATCH_SCENES, prepare_frozen_geometry
from gvls.errors import NumericalError, TopologyError
from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.geometry.visual_hull import occupancy_to_sdf, visual_hull_occupancy
from gvls.io.atomic import canonical_json_bytes, write_bytes_fsync

RESOLUTION = 192
BOUNDS = np.asarray(
    [[-1.2, -1.2, -1.2], [1.2, 1.2, 1.2]],
    dtype=np.float32,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=BATCH_SCENES, required=True)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda:0"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    dataset_root = args.dataset_root.resolve(strict=True)
    training_scene = load_scene_split(dataset_root / args.scene, "train")
    spec = GridSpec(resolution=RESOLUTION, bounds=BOUNDS.copy())
    started = time.perf_counter()
    occupancy = visual_hull_occupancy(
        training_scene.cameras,
        training_scene.silhouettes,
        spec,
    )
    occupancy_seconds = time.perf_counter() - started
    phi_3d = occupancy_to_sdf(occupancy, spec.spacing)
    phi = np.ascontiguousarray(phi_3d[None, None], dtype=np.float32)
    source_sdf = DenseSDF(phi=phi, spec=spec)
    geometry: dict[str, Any] | None = None
    geometry_error: str | None = None
    try:
        frozen = prepare_frozen_geometry(
            torch.from_numpy(np.array(phi, copy=True)),
            RESOLUTION,
        )
        render_sdf = frozen.sdf
        geometry = frozen.evidence
    except (NumericalError, TopologyError) as exc:
        render_sdf = source_sdf
        geometry_error = str(exc)

    splits: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "val"):
        scene = load_scene_frames(
            dataset_root / args.scene,
            split_name,
            range(EXPECTED_SPLIT_COUNTS[split_name]),
            image_size=200,
        )
        metrics, runtime = _render_split(
            f"{args.scene}/visual-hull/{split_name}",
            render_sdf,
            scene,
            device,
        )
        splits[split_name] = _split_report(metrics, runtime)

    archive = io.BytesIO()
    np.savez_compressed(
        archive,
        bounds=render_sdf.spec.bounds,
        phi=render_sdf.phi,
    )
    report = {
        "device": str(device),
        "geometry": geometry,
        "geometry_error": geometry_error,
        "occupied_voxel_count": int(np.count_nonzero(occupancy)),
        "occupied_voxel_fraction": float(occupancy.mean(dtype=np.float64)),
        "occupancy_seconds": occupancy_seconds,
        "resolution": RESOLUTION,
        "scene": args.scene,
        "train": splits["train"],
        "validation": splits["val"],
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    sdf_path = output_dir / f"{args.scene}_visual_hull_192.npz"
    report_path = output_dir / "visual_hull_diagnostic.json"
    write_bytes_fsync(sdf_path, archive.getvalue())
    write_bytes_fsync(report_path, canonical_json_bytes(report))
    train_summary = splits["train"]["summary"]
    validation_summary = splits["val"]["summary"]
    print(
        json.dumps(
            {
                "eikonal_abs_error_mean": (
                    geometry["mesh"]["quality"]["eikonal_abs_error_mean"]
                    if geometry is not None
                    else None
                ),
                "geometry_error": geometry_error,
                "occupancy_seconds": occupancy_seconds,
                "report_path": str(report_path),
                "scene": args.scene,
                "train_iou_mean": train_summary["silhouette_iou_mean"],
                "validation_boundary_f_score_mean": validation_summary[
                    "boundary_f_score_mean"
                ],
                "validation_iou_mean": validation_summary["silhouette_iou_mean"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
