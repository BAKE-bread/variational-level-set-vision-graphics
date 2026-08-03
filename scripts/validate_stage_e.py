"""Run a short real-data 64^3 variational optimization smoke test on CUDA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required for stage E validation") from exc

from gvls.data.nerf_synthetic import EXPECTED_SCENES, load_scene_split
from gvls.data.training import NaturalStratifiedRaySampler
from gvls.data.validation import build_fixed_validation_batch
from gvls.engine.evaluate import evaluate_fixed_validation
from gvls.engine.initialize import initialize_visual_hull
from gvls.engine.reconstruct import (
    checkpoint_payload_from_trainer,
    restore_single_scale_trainer,
)
from gvls.engine.schedule import scale_spec
from gvls.engine.trainer import SingleScaleTrainer
from gvls.io.atomic import sha256_file
from gvls.io.checkpoint import CheckpointRecord, CheckpointStore
from gvls.loss.variational import VariationalEnergy
from gvls.render.contracts import TorchRayBundle
from gvls.render.neus import NeuSSilhouetteRenderer


def _load_initial_sdf(scene_name: str, scene: object) -> tuple[np.ndarray, np.ndarray]:
    artifact = (
        PROJECT_ROOT
        / "artifacts"
        / "stage_bc"
        / f"{scene_name}_initial_sdf_64.npz"
    )
    if artifact.is_file():
        with np.load(artifact, allow_pickle=False) as archive:
            phi = np.ascontiguousarray(archive["phi"], dtype=np.float32)
            bounds = np.ascontiguousarray(archive["bounds"], dtype=np.float32)
        return phi, bounds
    initialized = initialize_visual_hull(scene)
    return initialized.phi.copy(), initialized.spec.bounds.copy()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=EXPECTED_SCENES, default="lego")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "nerf_synthetic",
    )
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("steps must be >=2 so loss movement can be observed")
    if torch.__version__.split("+", maxsplit=1)[0] != "2.5.1":
        raise SystemExit(f"expected torch 2.5.1, got {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")

    torch.manual_seed(3407)
    torch.cuda.manual_seed_all(3407)
    device = torch.device("cuda:0")
    scene = load_scene_split(args.dataset_root / args.scene, "train")
    initial_phi, initial_bounds = _load_initial_sdf(args.scene, scene)
    phi = torch.nn.Parameter(
        torch.from_numpy(np.array(initial_phi, copy=True)).to(device)
    )
    bounds = torch.from_numpy(np.array(initial_bounds, copy=True)).to(device)
    batch = NaturalStratifiedRaySampler(scene, seed=3407).sample(8192)
    rays = TorchRayBundle.from_numpy(batch.rays, device)
    target = torch.from_numpy(np.array(batch.target, copy=True)).to(device)
    distance = torch.from_numpy(np.array(batch.boundary_distance, copy=True)).to(device)

    stage = scale_spec(64)
    trainer = SingleScaleTrainer(
        phi,
        bounds,
        NeuSSilhouetteRenderer(inverse_scale=stage.inverse_scale).to(device).eval(),
        VariationalEnergy().to(device),
        learning_rate=stage.learning_rate,
    )
    before = phi.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    reports = []
    for _ in range(args.steps):
        metrics = trainer.step(rays, target, distance)
        reports.append(
            {
                "boundary_distance": metrics.boundary_distance,
                "box_boundary": metrics.box_boundary,
                "drlse": metrics.drlse,
                "eikonal": metrics.eikonal,
                "gradient_norm": metrics.gradient_norm,
                "iteration": metrics.iteration,
                "silhouette_bce": metrics.silhouette_bce,
                "surface_area": metrics.surface_area,
                "total": metrics.total,
            }
        )
    torch.cuda.synchronize(device)
    phi_delta_max = float(torch.max(torch.abs(phi.detach() - before)).cpu())
    if phi_delta_max <= 0.0:
        raise RuntimeError("the SDF did not change")
    if reports[-1]["total"] > reports[0]["total"]:
        raise RuntimeError("fixed-batch total loss increased during the smoke test")

    validation_scene = load_scene_split(
        args.dataset_root / args.scene,
        "val",
    )
    validation_batch = build_fixed_validation_batch(validation_scene)
    validation = evaluate_fixed_validation(
        trainer.renderer,
        trainer.phi,
        trainer.bounds,
        validation_batch,
    )
    config_hash = sha256_file(PROJECT_ROOT / "configs" / "base.yaml")
    manifest_path = (
        PROJECT_ROOT / "data" / "manifests" / "nerf_synthetic.sha256.json"
    )
    if not manifest_path.is_file():
        raise RuntimeError("dataset manifest is missing; run scripts/build_manifest.py")
    manifest_hash = sha256_file(manifest_path)
    checkpoint_path = (
        PROJECT_ROOT
        / "artifacts"
        / "stage_e"
        / f"{args.scene}_smoke.safetensors"
    )
    checkpoint_store = CheckpointStore()
    checkpoint_metadata = checkpoint_store.save(
        checkpoint_path,
        checkpoint_payload_from_trainer(trainer),
        CheckpointRecord(
            grid_resolution=64,
            stage_iteration=trainer.iteration,
            global_iteration=trainer.iteration,
            validation_iou=validation.silhouette_iou,
            seed=3407,
            config_sha256=config_hash,
            dataset_manifest_sha256=manifest_hash,
        ),
    )
    loaded = checkpoint_store.load(
        checkpoint_path,
        device="cpu",
        expected_config_sha256=config_hash,
        expected_dataset_manifest_sha256=manifest_hash,
    )
    restored = restore_single_scale_trainer(
        loaded,
        bounds.detach().cpu(),
    )
    if not torch.equal(restored.phi.detach(), phi.detach().cpu()):
        raise RuntimeError("checkpoint SDF round trip is not exact")
    payload = {
        "checkpoint_tensor_sha256": checkpoint_metadata.tensor_sha256,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "cuda_device": torch.cuda.get_device_name(0),
        "inverse_scale": stage.inverse_scale,
        "learning_rate": stage.learning_rate,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "phi_delta_max": phi_delta_max,
        "ray_batch": rays.ray_count,
        "reports": reports,
        "resolution": int(phi.shape[2]),
        "scene": args.scene,
        "torch_version": torch.__version__,
        "validation": {
            "foreground_fraction": validation.foreground_fraction,
            "ray_count": validation.ray_count,
            "silhouette_bce": validation.silhouette_bce,
            "silhouette_iou": validation.silhouette_iou,
            "valid_fraction": validation.valid_fraction,
        },
    }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
