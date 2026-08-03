"""Execute the fixed checkpoint-to-edited-assets-to-quality CG validation flow."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot decode JSON: {path}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON root must be an object: {path}")
    return value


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
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "cg_complete_flow",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    args = parser.parse_args()
    metadata = _load_json_object(args.checkpoint.with_suffix(".json"))
    resolution = metadata.get("grid_resolution")
    if resolution not in {64, 128, 192}:
        raise RuntimeError("checkpoint metadata has an unsupported grid_resolution")

    edit_dir = args.output_root / "edit"
    quality_dir = args.output_root / "quality"
    edited_sdf = edit_dir / f"lego_edited_{resolution}.npz"
    edit_audit = edit_dir / "lego_edit_audit.json"
    commands = (
        (
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "validate_stage_f.py"),
            "--checkpoint",
            str(args.checkpoint),
            "--output-dir",
            str(edit_dir),
            "--device",
            args.device,
        ),
        (
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "validate_stage_g_quality.py"),
            "--checkpoint",
            str(args.checkpoint),
            "--edited-sdf",
            str(edited_sdf),
            "--edit-audit",
            str(edit_audit),
            "--dataset-root",
            str(args.dataset_root),
            "--output-dir",
            str(quality_dir),
            "--device",
            args.device,
        ),
    )
    for command in commands:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    quality_path = quality_dir / "geometry_quality.json"
    quality = _load_json_object(quality_path)
    reconstruction = quality["reconstruction"]["multiview"]
    edited = quality["edited_asset"]["multiview_observation_retention"]
    appearance = quality["reconstruction"]["appearance_held_out_validation"]
    result = {
        "asset_directory": str((quality_dir / "assets").resolve()),
        "checkpoint_global_iteration": quality["inputs"][
            "checkpoint_global_iteration"
        ],
        "edited_boundary_f_score_mean": edited["boundary_f_score_mean"],
        "edited_silhouette_iou_mean": edited["silhouette_iou_mean"],
        "failed_checks": quality["gate"]["failed_checks"],
        "held_out_rgb_mae_srgb": appearance["rgb_mae_srgb"],
        "held_out_rgb_psnr_srgb": appearance["rgb_psnr_srgb"],
        "preview_directory": str((quality_dir / "previews").resolve()),
        "quality_report_path": str(quality_path.resolve()),
        "reconstruction_boundary_f_score_mean": reconstruction[
            "boundary_f_score_mean"
        ],
        "reconstruction_silhouette_iou_mean": reconstruction[
            "silhouette_iou_mean"
        ],
        "release_ready": quality["gate"]["release_ready"],
        "remaining_stage_iterations": quality["training_diagnosis"][
            "remaining_stage_iterations"
        ],
        "resolution": resolution,
        "view_count": quality["evaluation_contract"]["view_count"],
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
