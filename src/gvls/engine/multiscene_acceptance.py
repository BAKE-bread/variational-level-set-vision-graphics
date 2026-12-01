"""Frozen geometry preparation and acceptance checks for the seven-scene batch."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from torch import Tensor

from gvls.errors import ContractError
from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.geometry.quality import evaluate_mesh_sdf_quality
from gvls.geometry.topology import seal_unresolved_cavities
from gvls.io.export_mesh import MeshData, extract_mesh, validate_mesh

BATCH_SCENES = (
    "chair",
    "drums",
    "ficus",
    "hotdog",
    "materials",
    "mic",
    "ship",
)
MIN_TRAIN_IOU_MEAN = 0.98
MIN_VALIDATION_IOU_MEAN = 0.95
MIN_VALIDATION_BOUNDARY_F_MEAN = 0.92
MAX_SURFACE_RESIDUAL_VOXELS = 0.25
MIN_NORMAL_ALIGNMENT_MEAN = 0.95
MAX_EIKONAL_ABS_ERROR_MEAN = 0.15
REQUIRED_RESOLUTION = 192
REQUIRED_STAGE_ITERATION = 8000
REQUIRED_GLOBAL_ITERATION = 14000
REQUIRED_VIEW_COUNT = 100
REQUIRED_BOUNDARY_MARGIN_VOXELS = 2.0


@dataclass(frozen=True, slots=True)
class FrozenGeometry:
    sdf: DenseSDF
    mesh: MeshData
    evidence: dict[str, Any]


def _finite(value: object, name: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ContractError(f"{name} must be finite")
    return float(value)


def _boundary_minimum(phi: np.ndarray) -> float:
    volume = phi[0, 0]
    return float(
        min(
            volume[0].min(),
            volume[-1].min(),
            volume[:, 0].min(),
            volume[:, -1].min(),
            volume[:, :, 0].min(),
            volume[:, :, -1].min(),
        )
    )


def prepare_frozen_geometry(phi: Tensor, resolution: int) -> FrozenGeometry:
    """Sanitize only sub-voxel cavities, then extract and evaluate one mesh."""

    if resolution != REQUIRED_RESOLUTION:
        raise ContractError("batch acceptance requires a 192-cubed checkpoint")
    expected_shape = (1, 1, resolution, resolution, resolution)
    if phi.shape != expected_shape or phi.dtype.is_floating_point is False:
        raise ContractError("checkpoint phi shape or dtype is incompatible")
    bounds = np.asarray(
        [[-1.2, -1.2, -1.2], [1.2, 1.2, 1.2]],
        dtype=np.float32,
    )
    source = DenseSDF(
        phi=np.ascontiguousarray(phi.detach().cpu().numpy(), dtype=np.float32),
        spec=GridSpec(resolution=resolution, bounds=bounds),
    )
    sdf, sanitization = seal_unresolved_cavities(source)
    mesh = extract_mesh(sdf)
    topology = validate_mesh(mesh, sdf.spec.bounds)
    quality = evaluate_mesh_sdf_quality(
        sdf,
        mesh.vertices,
        mesh.faces,
        mesh.vertex_normals,
    )
    quality_evidence = asdict(quality)
    quality_evidence["component_surface_fractions"] = list(
        quality.component_surface_fractions
    )
    spacing = float(sdf.spec.spacing[0])
    boundary_minimum = _boundary_minimum(sdf.phi)
    evidence = {
        "boundary_minimum": boundary_minimum,
        "boundary_minimum_voxels": boundary_minimum / spacing,
        "mesh": {
            "face_count": int(mesh.faces.shape[0]),
            "vertex_count": int(mesh.vertices.shape[0]),
            "quality": quality_evidence,
            "topology": asdict(topology),
        },
        "sanitization": asdict(sanitization),
    }
    return FrozenGeometry(sdf=sdf, mesh=mesh, evidence=evidence)


def scene_geometry_gate(
    train_summary: dict[str, Any],
    validation_summary: dict[str, Any],
    geometry: dict[str, Any],
    training_lineage: dict[str, Any],
) -> dict[str, Any]:
    """Apply the predeclared complete-view and mesh acceptance thresholds."""

    candidate = training_lineage.get("candidate_checkpoint")
    selected = training_lineage.get("validation_selected_checkpoint")
    if not isinstance(candidate, dict) or not isinstance(selected, dict):
        raise ContractError("training lineage lacks checkpoint metadata")
    candidate_metadata = candidate.get("metadata")
    selected_metadata = selected.get("metadata")
    if not isinstance(candidate_metadata, dict) or not isinstance(
        selected_metadata, dict
    ):
        raise ContractError("training lineage checkpoint metadata is invalid")
    mesh = geometry.get("mesh")
    if not isinstance(mesh, dict):
        raise ContractError("geometry evidence lacks mesh metrics")
    quality = mesh.get("quality")
    topology = mesh.get("topology")
    sanitization = geometry.get("sanitization")
    if not all(isinstance(value, dict) for value in (quality, topology, sanitization)):
        raise ContractError("geometry evidence fields are invalid")
    assert isinstance(quality, dict)
    assert isinstance(topology, dict)
    assert isinstance(sanitization, dict)
    derived_completion = training_lineage.get("derived_completion_valid") is True
    transfer = training_lineage.get("configuration_transfer")
    transfer_record = (
        transfer.get("record")
        if derived_completion and isinstance(transfer, dict)
        else None
    )
    transfer_source = (
        transfer_record.get("source")
        if isinstance(transfer_record, dict)
        else None
    )

    checks = {
        "boundary_margin": (
            _finite(
                geometry.get("boundary_minimum_voxels"),
                "boundary_minimum_voxels",
            )
            >= REQUIRED_BOUNDARY_MARGIN_VOXELS - 1e-5
        ),
        "candidate_is_completed_latest": (
            candidate.get("role") == "latest"
            and candidate_metadata.get("grid_resolution") == REQUIRED_RESOLUTION
            and (
                (
                    candidate_metadata.get("stage_iteration")
                    == REQUIRED_STAGE_ITERATION
                    and candidate_metadata.get("global_iteration")
                    == REQUIRED_GLOBAL_ITERATION
                )
                or derived_completion
            )
        ),
        "complete_training_lineage": (
            training_lineage.get("history_contract_valid") is True
        ),
        "validation_selection_provenance": (
            selected.get("role") == "best"
            and selected_metadata.get("grid_resolution") == REQUIRED_RESOLUTION
            and isinstance(selected_metadata.get("stage_iteration"), int)
            and 0 < selected_metadata["stage_iteration"]
            <= candidate_metadata.get("stage_iteration", -1)
            and isinstance(selected_metadata.get("global_iteration"), int)
            and (
                (
                    6000 < selected_metadata["global_iteration"]
                    <= REQUIRED_GLOBAL_ITERATION
                )
                or (
                    derived_completion
                    and isinstance(transfer_source, dict)
                    and selected_metadata["global_iteration"]
                    > transfer_source.get("checkpoint_metadata", {}).get(
                        "global_iteration",
                        -1,
                    )
                    and selected_metadata["global_iteration"]
                    <= candidate_metadata.get("global_iteration", -1)
                )
            )
        ),
        "eikonal_abs_error_mean": (
            _finite(
                quality.get("eikonal_abs_error_mean"),
                "eikonal_abs_error_mean",
            )
            <= MAX_EIKONAL_ABS_ERROR_MEAN
        ),
        "normal_alignment_mean": (
            _finite(
                quality.get("normal_alignment_mean"),
                "normal_alignment_mean",
            )
            >= MIN_NORMAL_ALIGNMENT_MEAN
        ),
        "surface_residual_voxels": (
            _finite(
                quality.get("surface_vertex_abs_sdf_max_voxels"),
                "surface_vertex_abs_sdf_max_voxels",
            )
            <= MAX_SURFACE_RESIDUAL_VOXELS
        ),
        "topology": (
            topology.get("watertight") is True
            and topology.get("winding_consistent") is True
            and topology.get("outward") is True
            and topology.get("cavity_shells") == 0
        ),
        "train_silhouette_iou_mean": (
            _finite(
                train_summary.get("silhouette_iou_mean"),
                "train silhouette_iou_mean",
            )
            >= MIN_TRAIN_IOU_MEAN
        ),
        "train_view_contract": (
            train_summary.get("view_count") == REQUIRED_VIEW_COUNT
        ),
        "validation_boundary_f_score_mean": (
            _finite(
                validation_summary.get("boundary_f_score_mean"),
                "validation boundary_f_score_mean",
            )
            >= MIN_VALIDATION_BOUNDARY_F_MEAN
        ),
        "validation_silhouette_iou_mean": (
            _finite(
                validation_summary.get("silhouette_iou_mean"),
                "validation silhouette_iou_mean",
            )
            >= MIN_VALIDATION_IOU_MEAN
        ),
        "validation_view_contract": (
            validation_summary.get("view_count") == REQUIRED_VIEW_COUNT
        ),
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    return {
        "checks": checks,
        "failed_checks": failed,
        "geometry_acceptance_ready": not failed,
        "thresholds": {
            "maximum_eikonal_abs_error_mean": MAX_EIKONAL_ABS_ERROR_MEAN,
            "maximum_surface_residual_voxels": MAX_SURFACE_RESIDUAL_VOXELS,
            "minimum_boundary_margin_voxels": REQUIRED_BOUNDARY_MARGIN_VOXELS,
            "minimum_normal_alignment_mean": MIN_NORMAL_ALIGNMENT_MEAN,
            "minimum_train_silhouette_iou_mean": MIN_TRAIN_IOU_MEAN,
            "minimum_validation_boundary_f_score_mean": (
                MIN_VALIDATION_BOUNDARY_F_MEAN
            ),
            "minimum_validation_silhouette_iou_mean": (
                MIN_VALIDATION_IOU_MEAN
            ),
            "required_global_iteration": REQUIRED_GLOBAL_ITERATION,
            "required_resolution": REQUIRED_RESOLUTION,
            "required_stage_iteration": REQUIRED_STAGE_ITERATION,
            "required_view_count_per_split": REQUIRED_VIEW_COUNT,
        },
    }


def batch_geometry_gate(scene_gates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if tuple(sorted(scene_gates)) != tuple(sorted(BATCH_SCENES)):
        raise ContractError("batch gate requires exactly the seven remaining scenes")
    failed_scenes = sorted(
        scene
        for scene, gate in scene_gates.items()
        if gate.get("geometry_acceptance_ready") is not True
    )
    return {
        "failed_scenes": failed_scenes,
        "geometry_acceptance_ready": not failed_scenes,
        "passed_scene_count": len(BATCH_SCENES) - len(failed_scenes),
        "required_scene_count": len(BATCH_SCENES),
    }
