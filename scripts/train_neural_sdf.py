"""Train, evaluate, extract watertight mesh, CSG-edit, and export one scene with gvls_next."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.atomic import canonical_json_bytes, write_bytes_fsync  # noqa: E402
from gvls_next.csg_v2 import (  # noqa: E402
    CylinderPrimitive,
    SmoothCSGCommand,
    SpherePrimitiveV2,
    TorusPrimitive,
)
from gvls_next.hash_grid import HashGridConfig  # noqa: E402
from gvls_next.mesh_cg import (  # noqa: E402
    apply_csg_edit_on_asset,
    apply_smooth_csg_on_asset,
    default_csg_commands_for_scene,
    export_asset_bundle,
    extract_colored_asset,
    linear_to_srgb_np,
)
from gvls_next.model import NeuralSDFConfig  # noqa: E402
from gvls_next.occupancy import OccupancyGrid  # noqa: E402
from gvls_next.renderer import NeuralNeuSRenderer  # noqa: E402
from gvls_next.trainer import (  # noqa: E402
    NeuralSDFTrainer,
    TrainConfig,
    compute_view_metrics,
    load_neural_checkpoint,
)


def _save_u8_png(path: Path, array_01: np.ndarray) -> None:
    arr = np.clip(np.rint(array_01 * 255.0), 0.0, 255.0).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


@torch.no_grad()
def evaluate_and_render_comparisons(
    trainer: NeuralSDFTrainer,
    output_dir: Path,
    *,
    num_visual_views: int = 4,
    eval_split_views: int = 25,
    eval_stride: int = 2,
) -> dict[str, Any]:
    """Evaluate held-out val views and save GT | Pred RGB | Normal | Error comparison strips."""

    model = trainer.model
    model.eval()
    renderer = trainer.renderer
    occupancy = trainer.occupancy
    val_data = trainer.val_data
    fd_eps = 2.0 * model.half_extent / 512.0

    view_ids = np.linspace(
        0,
        val_data.view_count - 1,
        min(eval_split_views, val_data.view_count),
        dtype=np.int64,
    ).tolist()

    per_view: list[dict[str, Any]] = []
    visual_indices = set(
        np.linspace(0, len(view_ids) - 1, min(num_visual_views, len(view_ids)), dtype=np.int64).tolist()
    )
    panels: list[np.ndarray] = []
    pbr_panels: list[np.ndarray] = []

    for pos, vid in enumerate(view_ids):
        o, d, gt_rgb, gt_a, h, w = val_data.view_rays(vid, stride=eval_stride)
        out = renderer.render_image(
            model,
            o,
            d,
            h,
            w,
            background_color=(1.0, 1.0, 1.0),
            occupancy=occupancy,
            fd_epsilon=fd_eps,
            chunk_size=4096,
        )
        pred_rgb = out["rgb"].cpu().numpy()
        pred_sil = out["silhouette"].cpu().numpy()
        pred_nrm = out["normal"].cpu().numpy()
        gt_rgb_np = gt_rgb.reshape(h, w, 3).cpu().numpy()
        gt_a_np = gt_a.reshape(h, w, 1).cpu().numpy()

        metrics = compute_view_metrics(
            pred_rgb,
            pred_sil,
            gt_rgb_np,
            gt_a_np,
            background=1.0,
            tolerance_px=2.0 / float(eval_stride),
        )
        if "pbr_rgb" in out:
            pbr_m = compute_view_metrics(
                out["pbr_rgb"].cpu().numpy(),
                pred_sil,
                gt_rgb_np,
                gt_a_np,
                background=1.0,
                tolerance_px=2.0 / float(eval_stride),
            )
            metrics["pbr_psnr"] = pbr_m["psnr"]
        per_view.append({"view_id": int(vid), **metrics})

        if pos in visual_indices:
            gt_comp = gt_rgb_np * gt_a_np + 1.0 * (1.0 - gt_a_np)
            nrm_vis = (0.5 * pred_nrm + 0.5) * pred_sil + 1.0 * (1.0 - pred_sil)
            pm = pred_sil[..., 0] >= 0.5
            gm = gt_a_np[..., 0] >= 0.5
            err_vis = np.ones((h, w, 3), dtype=np.float32) * 0.94
            err_vis[pm & gm] = np.array([0.75, 0.78, 0.82], dtype=np.float32)
            err_vis[pm & ~gm] = np.array([0.92, 0.22, 0.22], dtype=np.float32)
            err_vis[~pm & gm] = np.array([0.18, 0.42, 0.92], dtype=np.float32)
            strip = np.concatenate((gt_comp, pred_rgb, nrm_vis, err_vis), axis=1)
            panels.append(strip)

            if "pbr_rgb" in out:
                pbr_rgb_np = out["pbr_rgb"].cpu().numpy()
                alb_srgb = (
                    linear_to_srgb_np(out["pbr_albedo"].cpu().numpy()) * pred_sil
                    + 1.0 * (1.0 - pred_sil)
                )
                rgh_vis = (
                    np.repeat(out["pbr_roughness"].cpu().numpy(), 3, axis=-1) * pred_sil
                    + 1.0 * (1.0 - pred_sil)
                )
                mtl_vis = (
                    np.repeat(out["pbr_metallic"].cpu().numpy(), 3, axis=-1) * pred_sil
                    + 1.0 * (1.0 - pred_sil)
                )
                pbr_panels.append(
                    np.concatenate(
                        (gt_comp, pbr_rgb_np, alb_srgb, rgh_vis, mtl_vis),
                        axis=1,
                    )
                )

    if panels:
        grid = np.concatenate(panels, axis=0)
        _save_u8_png(output_dir / "val_comparison_grid.png", grid)
    if pbr_panels:
        _save_u8_png(
            output_dir / "pbr_decomposition_grid.png",
            np.concatenate(pbr_panels, axis=0),
        )
    if model.pbr_field is not None:
        env = model.pbr_field.render_env_map(128, 256).cpu().numpy()
        _save_u8_png(output_dir / "learned_env_map.png", env)

    summary = {
        "evaluated_view_count": len(per_view),
        "eval_resolution": val_data.height // eval_stride,
        "psnr_mean": float(np.mean([r["psnr"] for r in per_view])),
        "psnr_median": float(np.median([r["psnr"] for r in per_view])),
        "silhouette_iou_mean": float(np.mean([r["silhouette_iou"] for r in per_view])),
        "silhouette_iou_min": float(np.min([r["silhouette_iou"] for r in per_view])),
        "boundary_f_score_2px_mean": float(
            np.mean([r["boundary_f_score_2px"] for r in per_view])
        ),
        "per_view": per_view,
    }
    write_bytes_fsync(
        output_dir / "val_evaluation.json",
        canonical_json_bytes(summary),
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Train a neural variational SDF (gvls_next), evaluate held-out views, "
            "extract a watertight upright GLB/PLY asset, and optionally run CSG editing."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--scene", required=True, help="Scene folder name under --dataset-root (or output stem when using --resume-export-only)")
    parser.add_argument(
        "--dataset-type",
        choices=("nerf", "dtu"),
        default="nerf",
        help="Input multi-view dataset format",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
        help="Directory containing scene subfolders",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where checkpoints, evaluation grids, and exported assets are written",
    )
    parser.add_argument("--iterations", type=int, default=6000, help="Number of Adam optimization steps")
    parser.add_argument("--ray-batch-size", type=int, default=1024, help="Rays sampled per training iteration")
    parser.add_argument("--train-image-size", type=int, default=800, help="Square training resolution (px) for NeRF Synthetic scenes")
    parser.add_argument("--hash-max-res", type=int, default=1024, help="Finest multi-resolution hash grid resolution (e.g. 2048 for fine wire-mesh screens)")
    parser.add_argument("--mesh-resolution", type=int, default=256, help="Cubic Marching Cubes grid resolution for watertight extraction")
    parser.add_argument("--newton-steps", type=int, default=3, help="Sub-voxel Newton-Raphson projection steps onto phi_theta(x)=0")
    parser.add_argument("--min-component-area", type=float, default=0.005, help="Prune disconnected components below this surface-area fraction (0 disables pruning)")
    parser.add_argument("--eval-views", type=int, default=25, help="Number of held-out validation views to evaluate")
    parser.add_argument("--enable-pbr", action="store_true", help="Jointly optimize inverse PBR (albedo, roughness, metallic) + 16-lobe SG lighting")
    parser.add_argument("--disable-patch-ncc", action="store_true", help="Disable differentiable 5x5 homography Patch NCC supervision")
    parser.add_argument("--with-csg-edit", action="store_true", help="Apply standard hard-boolean CSG + DRLSE repair demo after extraction")
    parser.add_argument("--with-smooth-csg", action="store_true", help="Apply polynomial smooth-boolean CSG (Cylinder/Torus fillet) + DRLSE repair")
    parser.add_argument("--resume-export-only", type=Path, default=None, help="Reload an existing .safetensors checkpoint and export meshes without retraining")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Torch execution device")
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.resume_export_only is not None:
        ckpt_path = args.resume_export_only.resolve(strict=True)
        model, meta = load_neural_checkpoint(ckpt_path, device=args.device)
        train_summary: dict[str, Any] = {"reloaded_from": str(ckpt_path), "meta": meta}
        val_summary: dict[str, Any] = {}
        occ = OccupancyGrid(model.bounds, resolution=96)
        occ.update_from_model(model)
        _ = NeuralNeuSRenderer()
    else:
        scene_dir = (args.dataset_root / args.scene).resolve(strict=True)
        cfg = TrainConfig(
            iterations=args.iterations,
            ray_batch_size=args.ray_batch_size,
            train_image_size=args.train_image_size,
            eval_interval=max(1000, args.iterations // 5),
            enable_patch_ncc=not args.disable_patch_ncc,
            dataset_type=args.dataset_type,
            model_config=NeuralSDFConfig(
                hash_grid=HashGridConfig(max_resolution=args.hash_max_res),
                enable_pbr=args.enable_pbr,
            ),
        )
        trainer = NeuralSDFTrainer(
            scene_dir,
            out_dir,
            config=cfg,
            device=args.device,
        )
        print(
            f"=== Training gvls_next ({args.dataset_type}, pbr={args.enable_pbr}, "
            f"ncc={not args.disable_patch_ncc}, hash_max={args.hash_max_res}) on '{args.scene}' | "
            f"bounds=[-{trainer.bounds_info.half_extent:.2f}, +{trainer.bounds_info.half_extent:.2f}]^3 ===",
            flush=True,
        )
        train_summary = trainer.train(log_interval=500)
        val_summary = evaluate_and_render_comparisons(
            trainer,
            out_dir,
            eval_split_views=args.eval_views,
            eval_stride=2,
        )
        best_ckpt = out_dir / "best.safetensors"
        if best_ckpt.is_file():
            model, _ = load_neural_checkpoint(best_ckpt, device=args.device)
        else:
            model = trainer.model

    print(
        f"=== Extracting watertight {args.mesh_resolution}^3 mesh "
        f"(newton_steps={args.newton_steps}, min_comp_area={args.min_component_area}, "
        f"pbr={model.pbr_field is not None}) ===",
        flush=True,
    )
    asset = extract_colored_asset(
        model,
        resolution=args.mesh_resolution,
        seal_small_cavities=True,
        newton_refine_steps=args.newton_steps,
        min_component_area_fraction=args.min_component_area,
    )
    assets_dir = out_dir / "assets"
    recon_report = export_asset_bundle(
        asset,
        assets_dir,
        stem=f"{args.scene}_reconstructed",
    )

    edit_report: dict[str, Any] | None = None
    if args.with_smooth_csg:
        print("=== Applying smooth-boolean CG CSG (fillet cylinder/torus) + DRLSE ===", flush=True)
        vmin = asset.mesh.vertices.min(axis=0)
        vmax = asset.mesh.vertices.max(axis=0)
        ctr = 0.5 * (vmin + vmax)
        ext = vmax - vmin
        px = float(ctr[0])
        py = float(vmin[1] + 0.22 * ext[1])
        pz = float(vmin[2] + 0.08 * ext[2])
        smooth_cmds = (
            SmoothCSGCommand(
                operation="smooth_union",
                primitive=CylinderPrimitive(
                    center=(px, py, pz + 0.11),
                    radius=0.20,
                    half_height=0.11,
                ),
                smooth_k=0.04,
            ),
            SmoothCSGCommand(
                operation="smooth_union",
                primitive=TorusPrimitive(
                    center=(px, py, pz + 0.21),
                    major_radius=0.16,
                    minor_radius=0.045,
                ),
                smooth_k=0.025,
            ),
            SmoothCSGCommand(
                operation="smooth_difference",
                primitive=SpherePrimitiveV2(
                    center=(px, py, pz + 0.25),
                    radius=0.14,
                ),
                smooth_k=0.02,
            ),
        )
        edited_asset, edit_audit = apply_smooth_csg_on_asset(
            asset,
            smooth_cmds,
            device=args.device,
        )
        edit_report = export_asset_bundle(
            edited_asset,
            assets_dir,
            stem=f"{args.scene}_edited",
            extra_report={"csg_edit_audit": edit_audit},
        )
    elif args.with_csg_edit:
        print("=== Applying audited high-res CSG + DRLSE repair ===", flush=True)
        commands = default_csg_commands_for_scene(args.scene, asset.mesh)
        edited_asset, edit_audit = apply_csg_edit_on_asset(
            asset,
            commands,
            device=args.device,
        )
        edit_report = export_asset_bundle(
            edited_asset,
            assets_dir,
            stem=f"{args.scene}_edited",
            extra_report={"csg_edit_audit": edit_audit},
        )

    final_payload = {
        "scene": args.scene,
        "train_summary": train_summary,
        "val_evaluation": {
            k: v for k, v in val_summary.items() if k != "per_view"
        },
        "reconstructed_asset": {
            "glb_path": recon_report["glb_path"],
            "ply_path": recon_report["ply_path"],
            "topology": recon_report["topology"],
            "quality": recon_report["quality"],
        },
        "edited_asset": (
            {
                "glb_path": edit_report["glb_path"],
                "ply_path": edit_report["ply_path"],
                "topology": edit_report["topology"],
                "quality": edit_report["quality"],
                "csg_edit_audit": edit_report["csg_edit_audit"],
            }
            if edit_report is not None
            else None
        ),
    }
    write_bytes_fsync(
        out_dir / "pipeline_report.json",
        canonical_json_bytes(final_payload),
    )
    print(json.dumps(final_payload, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
