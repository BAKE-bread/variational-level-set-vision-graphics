"""Run the frozen full-view evaluator for one diagnostic scene candidate."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required for scene candidate validation") from exc

from validate_multiscene_reconstruction import _render_split, _split_report

from gvls.data.nerf_synthetic import EXPECTED_SPLIT_COUNTS, load_scene_frames
from gvls.engine.multiscene_acceptance import (
    BATCH_SCENES,
    MAX_EIKONAL_ABS_ERROR_MEAN,
    MIN_TRAIN_IOU_MEAN,
    MIN_VALIDATION_BOUNDARY_F_MEAN,
    MIN_VALIDATION_IOU_MEAN,
    prepare_frozen_geometry,
    scene_geometry_gate,
)
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync
from gvls.io.checkpoint import CheckpointStore
from gvls.io.multiscene_report import audit_derived_training_lineage

SUMMARY_FIELDS = (
    "silhouette_iou_mean",
    "silhouette_iou_p05",
    "silhouette_iou_min",
    "boundary_f_score_mean",
    "boundary_f_score_p05",
    "boundary_f_score_min",
    "silhouette_bce_mean",
)


def _summary_delta(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, float]:
    return {
        field: float(candidate[field]) - float(baseline[field])
        for field in SUMMARY_FIELDS
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=BATCH_SCENES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--baseline-report",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "multiscene_geometry_latest_v2_local_20260802.json",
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda:0"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    checkpoint = args.checkpoint.resolve(strict=True)
    config = args.config.resolve(strict=True)
    manifest = args.dataset_manifest.resolve(strict=True)
    dataset_root = args.dataset_root.resolve(strict=True)
    baseline_path = args.baseline_report.resolve(strict=True)
    try:
        baseline_report = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline_scene = baseline_report["scenes"][args.scene]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RuntimeError("baseline report lacks the requested scene") from exc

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
    candidate_splits: dict[str, Any] = {}
    deltas: dict[str, dict[str, float]] = {}
    for split_name in ("train", "val"):
        scene = load_scene_frames(
            dataset_root / args.scene,
            split_name,
            range(EXPECTED_SPLIT_COUNTS[split_name]),
            image_size=200,
        )
        metrics, runtime = _render_split(
            f"{args.scene}/candidate/{split_name}",
            frozen.sdf,
            scene,
            device,
        )
        candidate_splits[split_name] = _split_report(metrics, runtime)
        baseline_key = "validation" if split_name == "val" else split_name
        deltas[split_name] = _summary_delta(
            candidate_splits[split_name]["summary"],
            baseline_scene[baseline_key]["summary"],
        )

    train_summary = candidate_splits["train"]["summary"]
    validation_summary = candidate_splits["val"]["summary"]
    eikonal = frozen.evidence["mesh"]["quality"]["eikonal_abs_error_mean"]
    checks = {
        "eikonal_abs_error_mean": eikonal <= MAX_EIKONAL_ABS_ERROR_MEAN,
        "train_silhouette_iou_mean": (
            train_summary["silhouette_iou_mean"] >= MIN_TRAIN_IOU_MEAN
        ),
        "validation_boundary_f_score_mean": (
            validation_summary["boundary_f_score_mean"]
            >= MIN_VALIDATION_BOUNDARY_F_MEAN
        ),
        "validation_silhouette_iou_mean": (
            validation_summary["silhouette_iou_mean"] >= MIN_VALIDATION_IOU_MEAN
        ),
    }
    lineage: dict[str, Any] | None = None
    gate: dict[str, Any] | None = None
    transfer_path = checkpoint.parent / "configuration_transfer.json"
    if transfer_path.is_file():
        lineage = audit_derived_training_lineage(
            checkpoint.parent,
            manifest_sha256=sha256_file(manifest),
        )
        gate = scene_geometry_gate(
            train_summary,
            validation_summary,
            frozen.evidence,
            lineage,
        )
        failed_checks = list(gate["failed_checks"])
    else:
        failed_checks = sorted(
            name for name, passed in checks.items() if not passed
        )
    report = {
        "baseline_report_path": str(baseline_path),
        "baseline_report_sha256": sha256_file(baseline_path),
        "candidate": {
            "checkpoint_metadata": asdict(loaded.metadata),
            "checkpoint_path": str(checkpoint),
            "geometry": frozen.evidence,
            "train": candidate_splits["train"],
            "validation": candidate_splits["val"],
        },
        "checks": checks,
        "config_path": str(config),
        "config_sha256": sha256_file(config),
        "delta_from_baseline": deltas,
        "device": str(device),
        "failed_checks": failed_checks,
        "gate": gate,
        "training_lineage": lineage,
        "peak_memory_bytes": (
            int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
        ),
        "scene": args.scene,
        "schema_version": 1,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_fsync(output, canonical_json_bytes(report))
    print(
        json.dumps(
            {
                "failed_checks": failed_checks,
                "lineage_audited": lineage is not None,
                "output": str(output),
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
