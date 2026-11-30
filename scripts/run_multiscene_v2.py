"""Run gvls_next training, evaluation, watertight export, and Blender 4.1 studio rendering across scenes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BLENDER_DEFAULT = Path(r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run gvls_next reconstruction and optional Blender Cycles rendering across multiple NeRF Synthetic scenes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["ship", "drums", "mic", "ficus"],
        help="List of NeRF Synthetic scene names to run",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "gvls_next_v2",
        help="Directory where per-scene outputs and multiscene_summary.json are written",
    )
    parser.add_argument("--iterations", type=int, default=5500, help="Optimization steps per scene")
    parser.add_argument("--ray-batch-size", type=int, default=1024, help="Rays sampled per iteration")
    parser.add_argument("--mesh-resolution", type=int, default=256, help="Marching Cubes resolution")
    parser.add_argument("--eval-views", type=int, default=25, help="Held-out validation views per scene")
    parser.add_argument("--blender", type=Path, default=BLENDER_DEFAULT, help="Path to Blender 4.1 executable")
    args = parser.parse_args()

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    for scene in args.scenes:
        scene_dir = out_root / scene
        print(f"\n================ SCENE: {scene} ================", flush=True)
        train_cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "train_neural_sdf.py"),
            "--scene",
            scene,
            "--output-dir",
            str(scene_dir),
            "--iterations",
            str(args.iterations),
            "--ray-batch-size",
            str(args.ray_batch_size),
            "--train-image-size",
            "800",
            "--mesh-resolution",
            str(args.mesh_resolution),
            "--eval-views",
            str(args.eval_views),
            "--device",
            "cuda",
        ]
        subprocess.run(train_cmd, cwd=PROJECT_ROOT, check=True)

        glb = scene_dir / "assets" / f"{scene}_reconstructed.glb"
        if args.blender.is_file() and glb.is_file():
            render_cmd = [
                str(args.blender),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(PROJECT_ROOT / "scripts" / "render_blender_v2.py"),
                "--",
                "--asset",
                str(glb),
                "--output-dir",
                str(scene_dir / "presentation_v2" / "reconstructed"),
                "--resolution",
                "1024",
                "--samples",
                "64",
                "--engine",
                "CYCLES",
            ]
            subprocess.run(render_cmd, cwd=PROJECT_ROOT, check=True)

        report_path = scene_dir / "pipeline_report.json"
        if report_path.is_file():
            summary[scene] = json.loads(report_path.read_text(encoding="utf-8"))

    (out_root / "multiscene_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n================ ALL SCENES COMPLETE ================", flush=True)
    for name, rec in summary.items():
        val = rec.get("val_evaluation", {})
        qual = rec.get("reconstructed_asset", {}).get("quality", {})
        topo = rec.get("reconstructed_asset", {}).get("topology", {})
        print(
            f"{name:10s} | PSNR={val.get('psnr_mean', 0):.2f} dB | "
            f"valIoU={val.get('silhouette_iou_mean', 0):.4f} | "
            f"BF@2px={val.get('boundary_f_score_2px_mean', 0):.4f} | "
            f"eik={qual.get('eikonal_abs_error_mean', 0):.4f} | "
            f"res={qual.get('surface_vertex_abs_sdf_max_voxels', 0):.3f}h | "
            f"watertight={topo.get('watertight')} faces={topo.get('face_count')}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
