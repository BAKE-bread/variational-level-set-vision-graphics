from __future__ import annotations

import numpy as np

from gvls.errors import ContractError
from gvls.geometry.grid import DenseSDF, GridSpec
from gvls.geometry.topology import (
    evaluate_added_material_attachment,
    seal_unresolved_cavities,
)


def _sphere() -> DenseSDF:
    resolution = 64
    bounds = np.array([[-1.0] * 3, [1.0] * 3], dtype=np.float32)
    axis = np.linspace(-1.0, 1.0, resolution, dtype=np.float32)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    phi = (
        np.sqrt(x.astype(np.float64) ** 2 + y**2 + z**2) - 0.6
    ).astype(np.float32)[None, None]
    return DenseSDF(phi=np.ascontiguousarray(phi), spec=GridSpec(resolution, bounds))


def test_single_voxel_internal_cavity_is_sealed_without_mutating_input() -> None:
    source = _sphere()
    phi = np.array(source.phi, copy=True)
    center = source.spec.resolution // 2
    phi[0, 0, center, center, center] = np.float32(0.01)
    cavity = DenseSDF(phi=phi, spec=source.spec)
    before = np.array(cavity.phi, copy=True)
    sanitized, report = seal_unresolved_cavities(cavity)
    assert np.array_equal(cavity.phi, before)
    assert not cavity.phi.flags.writeable
    assert sanitized.phi[0, 0, center, center, center] < 0.0
    assert report.enclosed_cavities_before == 1
    assert report.enclosed_cavities_after == 0
    assert report.sealed_cavities == 1
    assert report.changed_voxels == 1
    assert report.phi_sha256_before != report.phi_sha256_after


def test_resolvable_internal_cavity_is_preserved() -> None:
    source = _sphere()
    phi = np.array(source.phi, copy=True)
    center = source.spec.resolution // 2
    phi[
        0,
        0,
        center - 1 : center + 2,
        center - 1 : center + 2,
        center - 1 : center + 2,
    ] = np.float32(0.01)
    cavity = DenseSDF(phi=phi, spec=source.spec)
    sanitized, report = seal_unresolved_cavities(cavity)
    assert sanitized is cavity
    assert report.enclosed_cavities_before == 1
    assert report.enclosed_cavities_after == 1
    assert report.sealed_cavities == 0
    assert report.changed_voxels == 0
    assert report.phi_sha256_before == report.phi_sha256_after


def test_added_material_attachment_distinguishes_joined_and_detached_voxels() -> None:
    source = np.zeros((12, 12, 12), dtype=np.bool_)
    source[3:8, 3:8, 3:8] = True
    joined = source.copy()
    joined[7:10, 4:7, 4:7] = True
    joined_report = evaluate_added_material_attachment(source, joined)
    assert joined_report.source_main_voxels == 125
    assert joined_report.added_voxels == 18
    assert joined_report.removed_source_voxels == 0
    assert joined_report.attached_added_voxels == 18
    assert joined_report.detached_added_voxels == 0
    assert joined_report.attachment_fraction == 1.0
    assert joined_report.attachment_face_count == 9
    assert joined_report.normalized_attachment_area == (
        9 / (18 ** (2.0 / 3.0))
    )

    detached = joined.copy()
    detached[0:2, 0:2, 0:2] = True
    detached_report = evaluate_added_material_attachment(source, detached)
    assert detached_report.added_voxels == 26
    assert detached_report.removed_source_voxels == 0
    assert detached_report.attached_added_voxels == 18
    assert detached_report.detached_added_voxels == 8
    assert detached_report.attachment_fraction == 18 / 26
    assert detached_report.attachment_face_count == 9
    assert detached_report.normalized_attachment_area == (
        9 / (26 ** (2.0 / 3.0))
    )


def test_added_material_attachment_rejects_invalid_contracts() -> None:
    source = np.zeros((6, 6, 6), dtype=np.bool_)
    edited = source.copy()
    edited[2:4, 2:4, 2:4] = True
    with np.testing.assert_raises_regex(ContractError, "no material"):
        evaluate_added_material_attachment(source, edited)
    with np.testing.assert_raises_regex(ContractError, "same shape"):
        evaluate_added_material_attachment(
            np.ones((6, 6, 6), dtype=np.bool_),
            np.ones((7, 6, 6), dtype=np.bool_),
        )
