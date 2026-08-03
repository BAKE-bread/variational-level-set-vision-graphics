from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gvls.engine.edit import (
    SDFEditor,
    _constrain_repair_displacement,
    _measure_repair_displacement,
)
from gvls.errors import ContractError
from gvls.geometry.csg import (
    EditCommand,
    SpherePrimitive,
    apply_exact_csg,
    parse_edit_commands,
    tensor_sha256,
)


def _sphere(resolution: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    axis = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    phi = (torch.sqrt(x * x + y * y + z * z) - 0.55)[None, None]
    bounds = torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float32)
    return phi, bounds


def test_exact_union_increases_and_difference_decreases_volume() -> None:
    phi, bounds = _sphere()
    original_hash = tensor_sha256(phi)
    commands = (
        EditCommand("union", SpherePrimitive((0.65, 0.0, 0.0), 0.3)),
        EditCommand("difference", SpherePrimitive((0.0, 0.0, 0.0), 0.2)),
    )
    edited, audit = apply_exact_csg(phi, bounds, commands)
    assert tensor_sha256(phi) == original_hash
    assert audit[0].negative_voxels_after > audit[0].negative_voxels_before
    assert audit[1].negative_voxels_after < audit[1].negative_voxels_before
    assert all(record.changed_voxel_count > 0 for record in audit)
    assert torch.isfinite(edited).all()


def test_tangent_primitive_is_allowed_but_crossing_is_atomic_rejection() -> None:
    phi, bounds = _sphere()
    before = tensor_sha256(phi)
    tangent = (EditCommand("union", SpherePrimitive((0.8, 0.0, 0.0), 0.2)),)
    result, _ = apply_exact_csg(phi, bounds, tangent)
    assert torch.isfinite(result).all()
    crossing = (EditCommand("union", SpherePrimitive((0.81, 0.0, 0.0), 0.2)),)
    with pytest.raises(ContractError, match="crosses"):
        apply_exact_csg(phi, bounds, crossing)
    assert tensor_sha256(phi) == before


def test_json_command_schema_and_mandatory_repair() -> None:
    phi, bounds = _sphere()
    commands = parse_edit_commands(
        [
            {
                "operation": "union",
                "primitive": "box",
                "center": [0.6, 0.0, 0.0],
                "half_extent": [0.2, 0.2, 0.2],
            }
        ]
    )
    result = SDFEditor().apply(phi, bounds, commands)
    assert result.pre_repair_sha256 != result.post_repair_sha256
    assert result.repair_audit.active_voxels > 0
    assert result.repair_audit.changed_voxels > 0
    assert result.repair_audit.changed_voxels_outside_active == 0
    assert result.repair_audit.sign_changed_voxels_outside_active == 0
    assert result.repair_audit.repair_metric_version == 2
    assert result.repair_audit.repair_blend_factor == 1.0
    assert result.repair_audit.repair_projection_steps == 0
    assert result.repair_audit.maximum_sign_change_distance_voxels <= 0.75
    assert result.repair_audit.maximum_common_edge_zero_shift_voxels <= 0.75
    assert result.repair_audit.maximum_sign_change_scalar_voxels >= 0.0
    assert torch.isfinite(result.phi).all()
    assert torch.any(result.phi < 0.0) and torch.any(result.phi > 0.0)
    with pytest.raises(ContractError, match="fields"):
        parse_edit_commands(
            [
                {
                    "operation": "union",
                    "primitive": "sphere",
                    "center": [0.0, 0.0, 0.0],
                    "radius": 0.2,
                    "unexpected": True,
                }
            ]
        )


def test_editor_repair_does_not_modify_the_unedited_side_of_a_scaled_sdf() -> None:
    phi, bounds = _sphere()
    phi = 1.4 * phi
    command = (
        EditCommand("union", SpherePrimitive((0.65, 0.0, 0.0), 0.3)),
    )
    exact, _ = apply_exact_csg(phi, bounds, command)
    result = SDFEditor().apply(phi, bounds, command)
    assert torch.equal(result.exact_phi, exact)
    axis = torch.linspace(-1.0, 1.0, phi.shape[4], dtype=torch.float32)
    _, _, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    unedited_side = x < -0.1
    assert torch.equal(
        result.phi[0, 0][unedited_side],
        exact[0, 0][unedited_side],
    )
    assert result.repair_audit.changed_voxels > 0


def test_editor_preserves_a_no_op_exact_union() -> None:
    phi, bounds = _sphere()
    command = (
        EditCommand("union", SpherePrimitive((0.0, 0.0, 0.0), 0.1)),
    )
    result = SDFEditor().apply(phi, bounds, command)
    assert torch.equal(result.phi, phi)
    assert result.repair_audit.active_voxels == 0
    assert result.repair_audit.changed_voxels == 0
    assert result.repair_audit.maximum_sign_change_distance_voxels == 0.0
    assert result.repair_audit.maximum_common_edge_zero_shift_voxels == 0.0
    assert result.pre_repair_sha256 == result.post_repair_sha256


def test_repair_displacement_distinguishes_scalar_scale_from_zero_shift() -> None:
    resolution = 10
    h = 2.0 / (resolution - 1)
    spacing = torch.full((3,), h, dtype=torch.float32)
    axis = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32)
    x = axis.view(1, 1, 1, 1, resolution).expand(
        1,
        1,
        resolution,
        resolution,
        resolution,
    )
    exact = 1.8 * x
    accepted = 1.8 * (x - 0.6 * h)
    raw, sign_distance, common_shift, lost, gained = (
        _measure_repair_displacement(exact, accepted, spacing)
    )
    assert raw == pytest.approx(0.9)
    assert sign_distance == pytest.approx(0.6)
    assert common_shift == 0.0
    assert lost == resolution * resolution
    assert gained == resolution * resolution

    rejected = 1.8 * (x - 0.8 * h)
    _, rejected_distance, _, _, _ = _measure_repair_displacement(
        exact,
        rejected,
        spacing,
    )
    assert rejected_distance == pytest.approx(0.8)

    projected, blend, steps, unconstrained, constrained = (
        _constrain_repair_displacement(exact, rejected, spacing)
    )
    assert 0.92 <= blend < 1.0
    assert steps == 8
    assert unconstrained[1] == pytest.approx(0.8)
    assert constrained[1] <= 0.75
    assert constrained[2] <= 0.75
    assert not torch.equal(projected, rejected)

    unchanged, blend, steps, unconstrained, constrained = (
        _constrain_repair_displacement(exact, accepted, spacing)
    )
    assert torch.equal(unchanged, accepted)
    assert blend == 1.0
    assert steps == 0
    assert constrained == unconstrained


def test_editor_rejects_an_input_surface_crossing_the_scene_box() -> None:
    resolution = 48
    axis = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    crossing = (torch.sqrt(x * x + y * y + z * z) - 1.1)[None, None]
    bounds = torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float32)
    command = (
        EditCommand("difference", SpherePrimitive((0.0, 0.0, 0.0), 0.1)),
    )
    with pytest.raises(ContractError, match="input SDF crosses"):
        SDFEditor().apply(crossing, bounds, command)
