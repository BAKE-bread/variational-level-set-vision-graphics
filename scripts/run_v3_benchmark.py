"""Run the gvls_next Inverse PBR + Smooth-Boolean CSG + Real-World DTU + Mic benchmark suite."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BLENDER_DEFAULT = Path(r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe")
OUT_ROOT_DEFAULT = PROJECT_ROOT / "artifacts" / "gvls_next_v4_final"


def _default_jobs() -> list[dict[str, Any]]:
    return [
        # 1. Mic: Pinhole-aware wire-mesh grille + 2048^3 hash + 320^3 mesh + calibrated Inverse PBR
        {
            "name": "mic_final",
            "scene": "mic",
            "dataset_type": "nerf",
            "dataset_root": PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
            "iterations": 6000,
            "hash_max_res": 2048,
            "mesh_resolution": 320,
            "enable_pbr": True,
            "smooth_csg": False,
            "relight": True,
        },
        # 2. Materials: Ultimate specular/metallic/roughness diversity Inverse PBR stress test
        {
            "name": "materials_final",
            "scene": "materials",
            "dataset_type": "nerf",
            "dataset_root": PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
            "iterations": 5500,
            "hash_max_res": 1024,
            "mesh_resolution": 256,
            "enable_pbr": True,
            "smooth_csg": False,
            "relight": True,
        },
        # 3. Lego: Patch NCC + Calibrated Inverse PBR + Newton + Smooth-Boolean CSG + Relighting
        {
            "name": "lego_final",
            "scene": "lego",
            "dataset_type": "nerf",
            "dataset_root": PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
            "iterations": 6000,
            "hash_max_res": 1024,
            "mesh_resolution": 256,
            "enable_pbr": True,
            "smooth_csg": True,
            "relight": True,
        },
        # 4. Real-World DTU scan122 (Stone Owl): Level upright alignment + floater pruning + matte PBR
        {
            "name": "dtu_scan122_owl_final",
            "scene": "scan122",
            "dataset_type": "dtu",
            "dataset_root": PROJECT_ROOT / "data" / "raw" / "dtu",
            "iterations": 5500,
            "hash_max_res": 1024,
            "mesh_resolution": 256,
            "enable_pbr": True,
            "smooth_csg": False,
            "relight": True,
        },
        # 5. Real-World DTU scan65 (Skull): Real DSLR scan + level upright + floater pruning + PBR
        {
            "name": "dtu_scan65_skull_final",
            "scene": "scan65",
            "dataset_type": "dtu",
            "dataset_root": PROJECT_ROOT / "data" / "raw" / "dtu",
            "iterations": 5500,
            "hash_max_res": 1024,
            "mesh_resolution": 256,
            "enable_pbr": True,
            "smooth_csg": False,
            "relight": True,
        },
    ]


def _run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main() -> int:
    all_jobs = _default_jobs()
    job_names = [j["name"] for j in all_jobs]
    parser = argparse.ArgumentParser(
        description=(
            "Run the gvls_next benchmark suite (Mic wire-mesh grille, Materials PBR, "
            "Lego PBR + Smooth CSG, and Real-World DTU scans) with optional Blender Cycles rendering."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--jobs",
        nargs="+",
        choices=job_names,
        default=job_names,
        help="Subset of benchmark jobs to execute",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUT_ROOT_DEFAULT,
        help="Root directory for benchmark outputs and summary JSON",
    )
    parser.add_argument(
        "--blender",
        type=Path,
        default=BLENDER_DEFAULT,
        help="Path to Blender 4.1 executable for Cycles studio and PBR relighting renders",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Optional iteration count override applied to all selected jobs",
    )
    parser.add_argument(
        "--skip-render",
        action="store_true",
        help="Skip Blender studio and relighting renders even if Blender is installed",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Torch execution device",
    )
    args = parser.parse_args()

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    selected = [j for j in all_jobs if j["name"] in set(args.jobs)]
    blender = args.blender

    summary: dict[str, Any] = {}
    for job in selected:
        job_dir = out_root / job["name"]
        iters = args.iterations if args.iterations is not None else int(job["iterations"])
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
            str(iters),
            "--ray-batch-size",
            "1024",
            "--train-image-size",
            "800",
            "--hash-max-res",
            str(job["hash_max_res"]),
            "--mesh-resolution",
            str(job["mesh_resolution"]),
            "--newton-steps",
            "3",
            "--min-component-area",
            "0.005",
            "--eval-views",
            "15" if job["dataset_type"] == "nerf" else "6",
            "--device",
            args.device,
        ]
        if job["enable_pbr"]:
            cmd.append("--enable-pbr")
        if job["smooth_csg"]:
            cmd.append("--with-smooth-csg")
        _run(cmd)

        recon_glb = job_dir / "assets" / f"{job['scene']}_reconstructed.glb"
        if not args.skip_render and blender.is_file() and recon_glb.is_file():
            _run(
                [
                    str(blender),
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
            if job["relight"]:
                _run(
                    [
                        str(blender),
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
        if not args.skip_render and blender.is_file() and edited_glb.is_file():
            _run(
                [
                    str(blender),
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

    (out_root / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n==================== BENCHMARK COMPLETE ====================", flush=True)
    for name, rec in summary.items():
        val = rec.get("val_evaluation", {})
        qual = rec.get("reconstructed_asset", {}).get("quality", {})
        topo = rec.get("reconstructed_asset", {}).get("topology", {})
        print(
            f"{name:22s} | PSNR={val.get('psnr_mean', 0):.2f} dB | "
            f"valIoU={val.get('silhouette_iou_mean', 0):.4f} | "
            f"BF@2px={val.get('boundary_f_score_2px_mean', 0):.4f} | "
            f"eik={qual.get('eikonal_abs_error_mean', 0):.4f} | "
            f"nrmAlign={qual.get('normal_alignment_mean', 0):.4f} | "
            f"comps={topo.get('connected_components')} | "
            f"watertight={topo.get('watertight')}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
