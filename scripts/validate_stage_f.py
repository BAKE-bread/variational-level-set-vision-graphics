"""Apply real-checkpoint CSG edits and the mandatory 16-step DRLSE repair."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required for stage F validation") from exc

from gvls.engine.edit import SDFEditor
from gvls.geometry.csg import parse_edit_commands
from gvls.geometry.topology import evaluate_added_material_attachment
from gvls.io.atomic import canonical_json_bytes, sha256_file, write_bytes_fsync
from gvls.io.checkpoint import CheckpointStore

MINIMUM_ATTACHMENT_FRACTION = 0.99
MINIMUM_NORMALIZED_ATTACHMENT_AREA = 2.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts"
        / "stage_e"
        / "lego_smoke.safetensors",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "stage_f",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="cpu",
    )
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda:0"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    config_hash = sha256_file(PROJECT_ROOT / "configs" / "base.yaml")
    manifest_hash = sha256_file(
        PROJECT_ROOT / "data" / "manifests" / "nerf_synthetic.sha256.json"
    )
    loaded = CheckpointStore().load(
        args.checkpoint,
        device=device,
        expected_config_sha256=config_hash,
        expected_dataset_manifest_sha256=manifest_hash,
    )
    bounds = torch.tensor(
        [[-1.2, -1.2, -1.2], [1.2, 1.2, 1.2]],
        dtype=torch.float32,
        device=device,
    )
    commands = parse_edit_commands(
        [
            {
                "operation": "union",
                "primitive": "sphere",
                "center": [0.54, 0.0, 0.0],
                "radius": 0.25,
            },
            {
                "operation": "difference",
                "primitive": "sphere",
                "center": [0.74, 0.0, 0.0],
                "radius": 0.2,
            },
        ]
    )
    before = loaded.payload.phi
    result = SDFEditor().apply(before, bounds, commands)
    if result.command_audit[0].negative_voxels_after <= result.command_audit[
        0
    ].negative_voxels_before:
        raise RuntimeError("union did not increase negative volume")
    if result.command_audit[1].negative_voxels_after >= result.command_audit[
        1
    ].negative_voxels_before:
        raise RuntimeError("difference did not decrease negative volume")
    source_negative = np.ascontiguousarray(
        before.detach().cpu().numpy()[0, 0] < 0.0,
        dtype=np.bool_,
    )
    exact_attachment = evaluate_added_material_attachment(
        source_negative,
        np.ascontiguousarray(
            result.exact_phi.detach().cpu().numpy()[0, 0] < 0.0,
            dtype=np.bool_,
        ),
    )
    attachment = evaluate_added_material_attachment(
        source_negative,
        np.ascontiguousarray(
            result.phi.detach().cpu().numpy()[0, 0] < 0.0,
            dtype=np.bool_,
        ),
    )
    minimum_attachment = min(
        exact_attachment.attachment_fraction,
        attachment.attachment_fraction,
    )
    if minimum_attachment < MINIMUM_ATTACHMENT_FRACTION:
        raise RuntimeError(
            "edited material is detached from the source main component: "
            f"{minimum_attachment:.6f} "
            f"< {MINIMUM_ATTACHMENT_FRACTION:.6f}"
        )
    minimum_attachment_area = min(
        exact_attachment.normalized_attachment_area,
        attachment.normalized_attachment_area,
    )
    if minimum_attachment_area < MINIMUM_NORMALIZED_ATTACHMENT_AREA:
        raise RuntimeError(
            "edited material has an under-resolved source interface: "
            f"{minimum_attachment_area:.6f} "
            f"< {MINIMUM_NORMALIZED_ATTACHMENT_AREA:.6f}"
        )
    if exact_attachment.removed_source_voxels != 0:
        raise RuntimeError("the fixed additive edit eroded source material")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    resolution = int(result.phi.shape[2])
    sdf_path = args.output_dir / f"lego_edited_{resolution}.npz"
    temporary_sdf = sdf_path.with_name(f".{sdf_path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        temporary_sdf,
        phi=result.phi.detach().cpu().numpy(),
        bounds=bounds.detach().cpu().numpy(),
        sign_convention=np.array("negative_inside"),
        schema_version=np.array(1, dtype=np.int64),
    )
    os.replace(temporary_sdf, sdf_path)
    audit_path = args.output_dir / "lego_edit_audit.json"
    audit_payload = {
        "checkpoint": {
            "global_iteration": loaded.metadata.global_iteration,
            "grid_resolution": loaded.metadata.grid_resolution,
            "path": str(args.checkpoint.resolve()),
            "stage_iteration": loaded.metadata.stage_iteration,
            "tensor_sha256": loaded.metadata.tensor_sha256,
            "validation_iou": loaded.metadata.validation_iou,
        },
        "commands": [asdict(record) for record in result.command_audit],
        "edited_sdf_file": sdf_path.name,
        "edited_sdf_sha256": sha256_file(sdf_path),
        "exact_material_attachment": asdict(exact_attachment),
        "material_attachment": asdict(attachment),
        "minimum_normalized_attachment_area": (
            MINIMUM_NORMALIZED_ATTACHMENT_AREA
        ),
        "post_repair_sha256": result.post_repair_sha256,
        "pre_repair_sha256": result.pre_repair_sha256,
        "repair": asdict(result.repair_audit),
        "repair_iterations": 16,
        "schema_version": 1,
    }
    temporary_audit = audit_path.with_name(f".{audit_path.name}.{os.getpid()}.tmp")
    write_bytes_fsync(temporary_audit, canonical_json_bytes(audit_payload))
    os.replace(temporary_audit, audit_path)
    payload = {
        "audit_path": str(audit_path.resolve()),
        "boundary_min": float(
            torch.minimum(
                torch.minimum(
                    result.phi[:, :, [0, -1]].min(),
                    result.phi[:, :, :, [0, -1]].min(),
                ),
                result.phi[:, :, :, :, [0, -1]].min(),
            )
        ),
        "changed_voxels": [
            record.changed_voxel_count for record in result.command_audit
        ],
        "cuda_device": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "device": str(device),
        "exact_material_attachment": asdict(exact_attachment),
        "material_attachment": asdict(attachment),
        "minimum_normalized_attachment_area": (
            MINIMUM_NORMALIZED_ATTACHMENT_AREA
        ),
        "negative_voxels_after_repair": int(
            torch.count_nonzero(result.phi < 0.0)
        ),
        "negative_voxels_before": int(torch.count_nonzero(before < 0.0)),
        "post_repair_sha256": result.post_repair_sha256,
        "pre_repair_sha256": result.pre_repair_sha256,
        "repair": asdict(result.repair_audit),
        "peak_memory_bytes": (
            int(torch.cuda.max_memory_allocated())
            if device.type == "cuda"
            else 0
        ),
        "repair_iterations": 16,
        "resolution": resolution,
        "source_checkpoint_sha256": loaded.metadata.tensor_sha256,
        "sdf_path": str(sdf_path.resolve()),
    }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
