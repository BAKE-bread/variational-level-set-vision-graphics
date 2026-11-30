"""Training loop, progressive annealing, evaluation, and checkpointing for gvls_next."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from gvls.errors import ContractError
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync
from gvls_next.bounds import AdaptiveSceneBounds, estimate_adaptive_bounds
from gvls_next.dataset import RGBASceneDataset
from gvls_next.dtu_dataset import DTUSceneDataset
from gvls_next.hash_grid import HashGridConfig
from gvls_next.losses import VariationalLossWeights, compute_variational_loss
from gvls_next.model import NeuralSDFConfig, NeuralVariationalSDF
from gvls_next.occupancy import OccupancyGrid
from gvls_next.patch_ncc import compute_patch_ncc_loss
from gvls_next.renderer import NeuralNeuSRenderer


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Hyperparameters for fast, high-fidelity Neural Variational SDF training."""

    iterations: int = 12000
    ray_batch_size: int = 2048
    train_image_size: int = 800
    lr_hash: float = 1e-2
    lr_mlp: float = 1e-3
    lr_deviation: float = 1e-3
    lr_pbr: float = 2e-3
    lr_final_factor: float = 0.05
    warmup_iterations: int = 300
    initial_active_levels: float = 4.0
    level_ramp_end_fraction: float = 0.45
    fd_eps_initial_fraction: float = 1.0 / 32.0
    fd_eps_final_fraction: float = 1.0 / 512.0
    occupancy_resolution: int = 96
    occupancy_update_interval: int = 250
    eval_interval: int = 2000
    eval_views: int = 5
    eval_stride: int = 2
    seed: int = 3407
    boundary_ray_fraction: float = 0.20
    fg_ray_fraction: float = 0.35
    enable_patch_ncc: bool = True
    patch_ncc_start_fraction: float = 0.20
    dataset_type: str = "nerf"
    loss_weights: VariationalLossWeights = VariationalLossWeights()
    model_config: NeuralSDFConfig = NeuralSDFConfig()


@dataclass(frozen=True, slots=True)
class ValidationSummary:
    iteration: int
    psnr: float
    silhouette_iou: float
    boundary_f_score_2px: float
    inv_s: float
    active_levels: float
    elapsed_seconds: float


def _boundary_f_score(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    *,
    tolerance_px: float = 2.0,
) -> float:
    """Compute silhouette boundary F-score at tolerance_px pixels."""

    from scipy.ndimage import (  # type: ignore[import-untyped]
        binary_erosion,
        distance_transform_edt,
    )

    pred_b = pred_mask & ~binary_erosion(pred_mask, border_value=0)
    gt_b = gt_mask & ~binary_erosion(gt_mask, border_value=0)
    if not pred_b.any() and not gt_b.any():
        return 1.0
    if not pred_b.any() or not gt_b.any():
        return 0.0
    dist_to_gt = distance_transform_edt(~gt_b)
    dist_to_pred = distance_transform_edt(~pred_b)
    precision = float(np.mean(dist_to_gt[pred_b] <= tolerance_px))
    recall = float(np.mean(dist_to_pred[gt_b] <= tolerance_px))
    if precision + recall <= 1e-12:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def compute_view_metrics(
    pred_rgb: np.ndarray,
    pred_sil: np.ndarray,
    gt_rgb: np.ndarray,
    gt_alpha: np.ndarray,
    *,
    background: float = 1.0,
    tolerance_px: float = 2.0,
) -> dict[str, float]:
    """Compute PSNR, silhouette IoU, and boundary F@2px for one rendered view."""

    gt_comp = gt_rgb * gt_alpha + background * (1.0 - gt_alpha)
    mse = float(np.mean(np.square(pred_rgb - gt_comp)))
    psnr = 100.0 if mse <= 1e-12 else -10.0 * math.log10(mse)
    pred_m = pred_sil[..., 0] >= 0.5
    gt_m = gt_alpha[..., 0] >= 0.5
    inter = float(np.count_nonzero(pred_m & gt_m))
    union = float(np.count_nonzero(pred_m | gt_m))
    iou = 1.0 if union == 0.0 else inter / union
    bf = _boundary_f_score(pred_m, gt_m, tolerance_px=tolerance_px)
    return {"psnr": psnr, "silhouette_iou": iou, "boundary_f_score_2px": bf}


def save_neural_checkpoint(
    model: NeuralVariationalSDF,
    bounds_info: AdaptiveSceneBounds | None,
    output_dir: Path,
    *,
    name: str = "model",
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Save weights as safetensors + deterministic JSON sidecar."""

    output_dir.mkdir(parents=True, exist_ok=True)
    tensor_path = output_dir / f"{name}.safetensors"
    meta_path = output_dir / f"{name}.json"
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_safetensors(state, str(tensor_path))
    meta: dict[str, Any] = {
        "schema_version": 2,
        "implementation": "gvls_next_neural_variational_sdf_v1",
        "sign_convention": "negative_inside",
        "bounds": model.bounds.detach().cpu().tolist(),
        "inv_s": float(model.inverse_scale().detach().cpu()),
        "active_levels": model.encoder.active_levels,
        "model_config": asdict(model.config),
        "tensor_file": tensor_path.name,
        "tensor_sha256": sha256_file(tensor_path),
    }
    if bounds_info is not None:
        meta["adaptive_bounds"] = {
            "object_min": bounds_info.object_min.tolist(),
            "object_max": bounds_info.object_max.tolist(),
            "half_extent": bounds_info.half_extent,
        }
    if extra_metadata:
        meta.update(extra_metadata)
    write_bytes_fsync(meta_path, canonical_json_bytes(meta))
    return tensor_path, meta_path


def load_neural_checkpoint(
    checkpoint_path: Path | str,
    *,
    device: torch.device | str = "cuda",
) -> tuple[NeuralVariationalSDF, dict[str, Any]]:
    """Reload a saved NeuralVariationalSDF from safetensors + JSON sidecar."""

    tensor_path = Path(checkpoint_path).resolve(strict=True)
    meta_path = tensor_path.with_suffix(".json")
    if not meta_path.is_file():
        raise ContractError(f"missing checkpoint metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if sha256_file(tensor_path) != meta.get("tensor_sha256"):
        raise ContractError("checkpoint tensor SHA-256 mismatch")

    mc_raw = meta["model_config"]
    hg_raw = mc_raw["hash_grid"]
    cfg = NeuralSDFConfig(
        hash_grid=HashGridConfig(**hg_raw),
        sdf_hidden_dim=int(mc_raw["sdf_hidden_dim"]),
        sdf_num_layers=int(mc_raw["sdf_num_layers"]),
        geo_feature_dim=int(mc_raw["geo_feature_dim"]),
        color_hidden_dim=int(mc_raw["color_hidden_dim"]),
        color_num_layers=int(mc_raw["color_num_layers"]),
        init_sphere_radius=float(mc_raw["init_sphere_radius"]),
        init_deviation=float(mc_raw["init_deviation"]),
        max_inv_s=float(mc_raw["max_inv_s"]),
        enable_pbr=bool(mc_raw.get("enable_pbr", False)),
        pbr_num_sg_lobes=int(mc_raw.get("pbr_num_sg_lobes", 16)),
    )
    torch_device = torch.device(device)
    bounds = torch.tensor(meta["bounds"], dtype=torch.float32, device=torch_device)
    model = NeuralVariationalSDF(bounds, cfg).to(torch_device)
    state = load_safetensors(str(tensor_path), device=str(torch_device))
    model.load_state_dict(state, strict=True)
    model.encoder.set_active_levels(float(meta.get("active_levels", cfg.hash_grid.num_levels)))
    model.eval()
    return model, meta


class NeuralSDFTrainer:
    """End-to-end trainer for NeuralVariationalSDF on one calibrated scene."""

    def __init__(
        self,
        scene_dir: Path | str,
        output_dir: Path | str,
        *,
        config: TrainConfig | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        self.scene_dir = Path(scene_dir).resolve(strict=True)
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config if config is not None else TrainConfig()
        self.device = torch.device(device)

        torch.manual_seed(self.config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.config.seed)

        self.train_data: RGBASceneDataset | DTUSceneDataset
        self.val_data: RGBASceneDataset | DTUSceneDataset
        if self.config.dataset_type == "dtu":
            self.train_data = DTUSceneDataset(
                self.scene_dir,
                "train",
                target_width=self.config.train_image_size,
                device=self.device,
            )
            self.val_data = DTUSceneDataset(
                self.scene_dir,
                "val",
                target_width=self.config.train_image_size,
                device=self.device,
            )
            half_ext = 1.15
            occ_np, vh_sdf_np = self.train_data.visual_hull_occupancy(
                bounds_half_extent=half_ext,
                resolution=self.config.occupancy_resolution,
            )
            bounds_np = np.array(
                [[-half_ext, -half_ext, -half_ext], [half_ext, half_ext, half_ext]],
                dtype=np.float32,
            )
            self.bounds_info = AdaptiveSceneBounds(
                bounds=bounds_np,
                object_min=np.array([-0.9, -0.9, -0.9], dtype=np.float32),
                object_max=np.array([0.9, 0.9, 0.9], dtype=np.float32),
                center=np.zeros(3, dtype=np.float32),
                half_extent=half_ext,
                visual_hull_occupancy=occ_np,
                visual_hull_sdf=vh_sdf_np,
            )
        else:
            self.train_data = RGBASceneDataset(
                self.scene_dir,
                "train",
                image_size=self.config.train_image_size,
                device=self.device,
            )
            self.val_data = RGBASceneDataset(
                self.scene_dir,
                "val",
                image_size=self.config.train_image_size,
                device=self.device,
            )
            self.bounds_info = estimate_adaptive_bounds(
                self.train_data.as_scene_split(),
                device=self.device,
                occupancy_resolution=self.config.occupancy_resolution,
            )

        bounds_t = self.bounds_info.to_tensor(self.device)
        self.model = NeuralVariationalSDF(bounds_t, self.config.model_config).to(
            self.device
        )
        self.occupancy = OccupancyGrid(
            bounds_t,
            resolution=self.config.occupancy_resolution,
            initial_occupancy=self.bounds_info.visual_hull_occupancy,
        )
        self.renderer = NeuralNeuSRenderer()

        # Pre-fit the SDF coarsely to the visual hull SDF for 150 fast steps
        self._warmstart_visual_hull(steps=150)

        param_groups: list[dict[str, Any]] = [
            {"params": self.model.encoder.parameters(), "lr": self.config.lr_hash},
            {
                "params": list(self.model.sdf_layers.parameters())
                + list(self.model.color_layers.parameters()),
                "lr": self.config.lr_mlp,
            },
            {"params": [self.model.deviation], "lr": self.config.lr_deviation},
        ]
        self._base_lrs = [
            self.config.lr_hash,
            self.config.lr_mlp,
            self.config.lr_deviation,
        ]
        if self.model.pbr_field is not None:
            param_groups.append(
                {"params": self.model.pbr_field.parameters(), "lr": self.config.lr_pbr}
            )
            self._base_lrs.append(self.config.lr_pbr)

        self.optimizer = torch.optim.Adam(
            param_groups,
            betas=(0.9, 0.99),
            eps=1e-15,
        )
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(self.config.seed)

    def _warmstart_visual_hull(self, *, steps: int = 150) -> None:
        """Fit initial coarse hash levels + SDF MLP to the visual-hull SDF."""

        self.model.encoder.set_active_levels(self.config.initial_active_levels)
        vh_sdf = torch.from_numpy(
            np.array(self.bounds_info.visual_hull_sdf, copy=True)
        ).to(self.device)
        res = vh_sdf.shape[0]
        bmin = self.model.bounds[0]
        bmax = self.model.bounds[1]
        axes = [
            torch.linspace(
                float(bmin[a].item()),
                float(bmax[a].item()),
                res,
                device=self.device,
            )
            for a in range(3)
        ]
        zz, yy, xx = torch.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
        all_pts = torch.stack((xx, yy, zz), dim=-1).reshape(-1, 3)
        all_target = vh_sdf.reshape(-1, 1)

        opt = torch.optim.Adam(
            [
                {"params": self.model.encoder.parameters(), "lr": 5e-3},
                {"params": self.model.sdf_layers.parameters(), "lr": 2e-3},
            ]
        )
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.config.seed + 17)
        for _ in range(steps):
            idx = torch.randint(
                0, all_pts.shape[0], (8192,), device=self.device, generator=gen
            )
            pred = self.model.forward_sdf(all_pts[idx])
            loss = torch.nn.functional.smooth_l1_loss(pred, all_target[idx], beta=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    def _schedule_for_step(self, step: int) -> tuple[float, float, float, float]:
        """Return (lr_mult, active_levels, fd_epsilon, curvature_scale)."""

        total = max(self.config.iterations, 1)
        progress = float(step) / float(total)

        if step < self.config.warmup_iterations:
            lr_mult = max(0.05, float(step + 1) / float(self.config.warmup_iterations))
        else:
            cos_p = (step - self.config.warmup_iterations) / max(
                1, total - self.config.warmup_iterations
            )
            lr_mult = self.config.lr_final_factor + 0.5 * (
                1.0 - self.config.lr_final_factor
            ) * (1.0 + math.cos(math.pi * min(1.0, cos_p)))

        max_lvl = float(self.config.model_config.hash_grid.num_levels)
        ramp_p = min(1.0, progress / max(1e-6, self.config.level_ramp_end_fraction))
        active_levels = (
            self.config.initial_active_levels
            + (max_lvl - self.config.initial_active_levels) * ramp_p
        )

        # Log-linear annealing of finite-difference epsilon from coarse to fine
        extent = 2.0 * self.model.half_extent
        eps_start = extent * self.config.fd_eps_initial_fraction
        eps_end = extent * self.config.fd_eps_final_fraction
        fd_eps = math.exp(
            math.log(eps_start) * (1.0 - progress) + math.log(eps_end) * progress
        )

        # Gentle curvature annealing: stronger early to smooth baseplates, lighter late for sharp edges
        curv_scale = max(0.15, 1.0 - 0.85 * progress)
        return lr_mult, active_levels, fd_eps, curv_scale

    @torch.no_grad()
    def evaluate_subset(self, step: int, elapsed: float) -> ValidationSummary:
        self.model.eval()
        _, _, fd_eps, _ = self._schedule_for_step(step)
        view_ids = np.linspace(
            0,
            self.val_data.view_count - 1,
            self.config.eval_views,
            dtype=np.int64,
        )
        psnrs: list[float] = []
        ious: list[float] = []
        bfs: list[float] = []
        for vid in view_ids.tolist():
            o, d, gt_rgb, gt_a, h, w = self.val_data.view_rays(
                vid,
                stride=self.config.eval_stride,
            )
            out = self.renderer.render_image(
                self.model,
                o,
                d,
                h,
                w,
                background_color=(1.0, 1.0, 1.0),
                occupancy=self.occupancy,
                fd_epsilon=fd_eps,
                chunk_size=4096,
            )
            metrics = compute_view_metrics(
                out["rgb"].cpu().numpy(),
                out["silhouette"].cpu().numpy(),
                gt_rgb.reshape(h, w, 3).cpu().numpy(),
                gt_a.reshape(h, w, 1).cpu().numpy(),
                background=1.0,
                tolerance_px=2.0 / float(self.config.eval_stride),
            )
            psnrs.append(metrics["psnr"])
            ious.append(metrics["silhouette_iou"])
            bfs.append(metrics["boundary_f_score_2px"])
        self.model.train()
        return ValidationSummary(
            iteration=step,
            psnr=float(np.mean(psnrs)),
            silhouette_iou=float(np.mean(ious)),
            boundary_f_score_2px=float(np.mean(bfs)),
            inv_s=float(self.model.inverse_scale().detach().cpu()),
            active_levels=self.model.encoder.active_levels,
            elapsed_seconds=elapsed,
        )

    def train(self, *, log_interval: int = 500) -> dict[str, Any]:
        """Run full training, saving periodic metrics and final/best checkpoints."""

        t0 = time.perf_counter()
        history: list[dict[str, Any]] = []
        best_score = -1.0
        best_val: ValidationSummary | None = None
        metrics_file = self.output_dir / "train_metrics.jsonl"

        self.model.train()
        for step in range(1, self.config.iterations + 1):
            lr_mult, active_levels, fd_eps, curv_scale = self._schedule_for_step(step)
            for group, base_lr in zip(
                self.optimizer.param_groups,
                self._base_lrs,
                strict=True,
            ):
                group["lr"] = base_lr * lr_mult
            self.model.encoder.set_active_levels(active_levels)

            batch = self.train_data.sample_batch(
                self.config.ray_batch_size,
                boundary_fraction=self.config.boundary_ray_fraction,
                fg_fraction=self.config.fg_ray_fraction,
                generator=self._generator,
            )
            bg = torch.rand(
                (batch.origin.shape[0], 3),
                device=self.device,
                dtype=torch.float32,
                generator=self._generator,
            )

            render = self.renderer.render_rays(
                self.model,
                batch.origin,
                batch.direction,
                background=bg,
                occupancy=self.occupancy,
                fd_epsilon=fd_eps,
                perturb=True,
                generator=self._generator,
            )

            # Differentiable Multi-View Patch NCC once coarse geometry settles
            ncc_loss = None
            ncc_start = int(self.config.iterations * self.config.patch_ncc_start_fraction)
            if (
                self.config.enable_patch_ncc
                and self.config.loss_weights.patch_ncc > 0.0
                and step >= ncc_start
                and batch.view_ids is not None
                and batch.ys is not None
                and batch.xs is not None
            ):
                surf_pts = batch.origin + batch.direction * render.depth
                fg_hit = (batch.alpha[:, 0] > 0.9) & (render.silhouette[:, 0] > 0.85)
                ncc_loss = compute_patch_ncc_loss(
                    view_ids=batch.view_ids,
                    ys=batch.ys,
                    xs=batch.xs,
                    surface_points=surf_pts,
                    surface_normals=render.normal,
                    valid_mask=fg_hit,
                    c2w=self.train_data.c2w,
                    intrinsics=self.train_data.intrinsics,
                    gray_images=self.train_data.gray_images,
                    neighbor_table=self.train_data.neighbor_views,
                    patch_radius=2,
                    max_patches=384,
                    generator=self._generator,
                )

            loss_res = compute_variational_loss(
                self.model,
                render,
                batch.rgb,
                batch.alpha,
                bg,
                weights=self.config.loss_weights,
                fd_epsilon=fd_eps,
                curvature_scale=curv_scale,
                patch_ncc_loss=ncc_loss,
                is_pinhole=batch.is_pinhole,
                generator=self._generator,
            )

            self.optimizer.zero_grad(set_to_none=True)
            loss_res.total.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            if step % self.config.occupancy_update_interval == 0:
                self.occupancy.update_from_model(self.model, band_voxels=3.0)

            if step % log_interval == 0 or step == 1:
                elapsed = time.perf_counter() - t0
                floats = loss_res.as_floats()
                inv_s = float(self.model.inverse_scale().detach().cpu())
                rec = {
                    "step": step,
                    "elapsed_s": round(elapsed, 2),
                    "inv_s": round(inv_s, 2),
                    "active_levels": round(active_levels, 2),
                    "fd_eps": round(fd_eps, 5),
                    **{k: round(v, 5) for k, v in floats.items()},
                }
                with metrics_file.open("ab") as fh:
                    fh.write(canonical_json_bytes(rec))
                print(
                    f"[step {step:5d}/{self.config.iterations}] "
                    f"tot={floats['total']:.4f} rgb={floats['rgb']:.4f} "
                    f"sil={floats['silhouette_bce']:.4f} eik={floats['eikonal']:.4f} "
                    f"s={inv_s:.1f} lvl={active_levels:.1f} t={elapsed:.1f}s",
                    flush=True,
                )

            if step % self.config.eval_interval == 0 or step == self.config.iterations:
                elapsed = time.perf_counter() - t0
                val = self.evaluate_subset(step, elapsed)
                history.append(asdict(val))
                print(
                    f"  --> VAL@{step}: PSNR={val.psnr:.2f} dB  "
                    f"IoU={val.silhouette_iou:.4f}  BF@2px={val.boundary_f_score_2px:.4f}  "
                    f"inv_s={val.inv_s:.1f}  t={elapsed:.1f}s",
                    flush=True,
                )
                score = val.silhouette_iou + 0.01 * val.psnr
                if score > best_score:
                    best_score = score
                    best_val = val
                    save_neural_checkpoint(
                        self.model,
                        self.bounds_info,
                        self.output_dir,
                        name="best",
                        extra_metadata={"validation": asdict(val)},
                    )

        elapsed_total = time.perf_counter() - t0
        latest_path, _ = save_neural_checkpoint(
            self.model,
            self.bounds_info,
            self.output_dir,
            name="latest",
            extra_metadata={
                "elapsed_seconds": elapsed_total,
                "best_validation": asdict(best_val) if best_val else None,
                "validation_history": history,
            },
        )
        summary = {
            "scene": self.scene_dir.name,
            "checkpoint": str(latest_path),
            "bounds": self.bounds_info.bounds.tolist(),
            "half_extent": self.bounds_info.half_extent,
            "elapsed_seconds": elapsed_total,
            "best_validation": asdict(best_val) if best_val else None,
            "validation_history": history,
        }
        write_bytes_fsync(
            self.output_dir / "training_summary.json",
            canonical_json_bytes(summary),
        )
        return summary
