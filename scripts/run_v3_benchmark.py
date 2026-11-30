"""Run v3 Precision + Inverse PBR + Smooth-Boolean CSG + Real-World DTU benchmark suite."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe")
OUT_ROOT = PROJECT_ROOT / "artifacts" / "gvls_next_v3"


def _run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    jobs: list[dict[str, Any]] = [
        # 1. Lego v3: Patch NCC + Free-Space + Orientation + Inverse PBR + Newton + Smooth-Boolean CSG + Relighting
        {
            "name": "lego_v3_pbr",
            "scene": "lego",
            "dataset_type": "nerf",
            "dataset_root": PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
            "iterations": 6000,
            "enable_pbr": True,
            "smooth_csg": True,
            "relight": True,
        },
        # 2. Materials v3: Ultimate specular/metallic Inverse PBR + Relighting stress test
        {
            "name": "materials_v3_pbr",
            "scene": "materials",
            "dataset_type": "nerf",
            "dataset_root": PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
            "iterations": 5500,
            "enable_pbr": True,
            "smooth_csg": False,
            "relight": True,
        },
        # 3. Real-World DTU scan65 (Skull): Real DSLR photos, specular bone, deep cavities
        {
            "name": "dtu_scan65_skull",
            "scene": "scan65",
            "dataset_type": "dtu",
            "dataset_root": PROJECT_ROOT / "data" / "raw" / "dtu",
            "iterations": 5500,
            "enable_pbr": True,
            "smooth_csg": False,
            "relight": True,
        },
        # 4. Real-World DTU scan122 (Stone Owl): Intricate carved feathers & open book pages
        {
            "name": "dtu_scan122_owl",
            "scene": "scan122",
            "dataset_type": "dtu",
            "dataset_root": PROJECT_ROOT / "data" / "raw" / "dtu",
            "iterations": 5500,
            "enable_pbr": True,
            "smooth_csg": False,
            "relight": True,
        },
    ]

    summary: dict[str, Any] = {}
    for job in jobs:
        job_dir = OUT_ROOT / job["name"]
        print(f"\n==================== JOB: {job['name']} ====================", flush=True)
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "train_neural_sdf.py"),
            "--scene",
            job["scene"],
            "--dataset-type",
            job["dataset_type"],
            "--dataset-root",
            str(job["dataset_root"]),
            "--output-dir",
            str(job_dir),
            "--iterations",
            str(job["iterations"]),
            "--ray-batch-size",
            "1024",
            "--train-image-size",
            "800",
            "--mesh-resolution",
            "256",
            "--newton-steps",
            "3",
            "--eval-views",
            "15" if job["dataset_type"] == "nerf" else "6",
            "--device",
            "cuda",
        ]
        if job["enable_pbr"]:
            cmd.append("--enable-pbr")
        if job["smooth_csg"]:
            cmd.append("--with-smooth-csg")
        _run(cmd)

        recon_glb = job_dir / "assets" / f"{job['scene']}_reconstructed.glb"
        if BLENDER.is_file() and recon_glb.is_file():
            # Studio Color + Clay + Multiview
            _run(
                [
                    str(BLENDER),
                    "--background",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(PROJECT_ROOT / "scripts" / "render_blender_v2.py"),
                    "--",
                    "--asset",
                    str(recon_glb),
                    "--output-dir",
                    str(job_dir / "presentation" / "reconstructed"),
                    "--resolution",
                    "1024",
                    "--samples",
                    "64",
                    "--engine",
                    "CYCLES",
                ]
            )
            # True PBR 3-Rig Relighting Showcase
            if job["relight"]:
                _run(
                    [
                        str(BLENDER),
                        "--background",
                        "--factory-startup",
                        "--python-exit-code",
                        "1",
                        "--python",
                        str(PROJECT_ROOT / "scripts" / "render_blender_relight.py"),
                        "--",
                        "--asset",
                        str(recon_glb),
                        "--output-dir",
                        str(job_dir / "relighting"),
                        "--resolution",
                        "768",
                        "--samples",
                        "64",
                    ]
                )
        edited_glb = job_dir / "assets" / f"{job['scene']}_edited.glb"
        if BLENDER.is_file() and edited_glb.is_file():
            _run(
                [
                    str(BLENDER),
                    "--background",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(PROJECT_ROOT / "scripts" / "render_blender_v2.py"),
                    "--",
                    "--asset",
                    str(edited_glb),
                    "--output-dir",
                    str(job_dir / "presentation" / "edited"),
                    "--resolution",
                    "1024",
                    "--samples",
                    "64",
                    "--engine",
                    "CYCLES",
                ]
            )

        rep_path = job_dir / "pipeline_report.json"
        if rep_path.is_file():
            summary[job["name"]] = json.loads(rep_path.read_text(encoding="utf-8"))

    (OUT_ROOT / "v3_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n==================== V3 BENCHMARK COMPLETE ====================", flush=True)
    for name, rec in summary.items():
        val = rec.get("val_evaluation", {})
        qual = rec.get("reconstructed_asset", {}).get("quality", {})
        topo = rec.get("reconstructed_asset", {}).get("topology", {})
        print(
            f"{name:18s} | PSNR={val.get('psnr_mean', 0):.2f} dB | "
            f"valIoU={val.get('silhouette_iou_mean', 0):.4f} | "
            f"BF@2px={val.get('boundary_f_score_2px_mean', 0):.4f} | "
            f"eik={qual.get('eikonal_abs_error_mean', 0):.4f} | "
            f"zero_before={qual.get('neural_zero_residual_before', 0):.5f} -> "
            f"after={qual.get('neural_zero_residual_after', 0):.5f} | "
            f"watertight={topo.get('watertight')}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
