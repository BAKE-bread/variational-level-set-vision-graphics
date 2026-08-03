"""Explicit frozen-SDF cleanup for topology below the resolvable voxel scale."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage  # type: ignore[import-untyped]

from gvls.errors import ContractError, NumericalError
from gvls.geometry.grid import DenseSDF

CONNECTIVITY = 6
MAX_UNRESOLVED_CAVITY_VOXELS = 8


@dataclass(frozen=True, slots=True)
class TopologySanitizationReport:
    connectivity: int
    maximum_unresolved_cavity_voxels: int
    enclosed_cavities_before: int
    enclosed_cavities_after: int
    sealed_cavities: int
    changed_voxels: int
    largest_sealed_cavity: int
    max_abs_delta: float
    phi_sha256_before: str
    phi_sha256_after: str


@dataclass(frozen=True, slots=True)
class MaterialAttachmentReport:
    connectivity: int
    source_main_voxels: int
    added_voxels: int
    removed_source_voxels: int
    attached_added_voxels: int
    detached_added_voxels: int
    attachment_fraction: float
    attachment_face_count: int
    normalized_attachment_area: float


def evaluate_added_material_attachment(
    source_negative: np.ndarray,
    edited_negative: np.ndarray,
) -> MaterialAttachmentReport:
    """Measure whether newly negative voxels join the source main component."""

    for value, name in (
        (source_negative, "source_negative"),
        (edited_negative, "edited_negative"),
    ):
        if (
            not isinstance(value, np.ndarray)
            or value.dtype != np.bool_
            or value.ndim != 3
            or min(value.shape) < 3
        ):
            raise ContractError(f"{name} must be bool[D,H,W] with dimensions >=3")
    if edited_negative.shape != source_negative.shape:
        raise ContractError("source and edited masks must have the same shape")

    structure = ndimage.generate_binary_structure(3, 1)
    source_labels, source_count = ndimage.label(
        source_negative,
        structure=structure,
    )
    if source_count == 0:
        raise ContractError("source mask contains no material")
    source_sizes = np.bincount(
        source_labels.reshape(-1),
        minlength=source_count + 1,
    )
    source_main_label = int(np.argmax(source_sizes[1:]) + 1)
    source_main = source_labels == source_main_label

    edited_labels, edited_count = ndimage.label(
        edited_negative,
        structure=structure,
    )
    if edited_count == 0:
        raise ContractError("edited mask contains no material")
    surviving_labels = edited_labels[source_main & edited_negative]
    surviving_labels = surviving_labels[surviving_labels > 0]
    if surviving_labels.size == 0:
        raise ContractError("edit removed the source main component")
    overlap_sizes = np.bincount(
        surviving_labels,
        minlength=edited_count + 1,
    )
    edited_main_label = int(np.argmax(overlap_sizes[1:]) + 1)

    added = edited_negative & ~source_negative
    added_voxels = int(np.count_nonzero(added))
    if added_voxels == 0:
        raise ContractError("edited mask contains no added material")
    removed_source_voxels = int(
        np.count_nonzero(source_negative & ~edited_negative)
    )
    attached_added_voxels = int(
        np.count_nonzero(added & (edited_labels == edited_main_label))
    )
    detached_added_voxels = added_voxels - attached_added_voxels
    edited_main = edited_labels == edited_main_label
    attached_added = added & edited_main
    surviving_source_main = source_main & edited_negative & edited_main
    attachment_face_count = 0
    for dimension in range(3):
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[dimension] = slice(None, -1)
        upper[dimension] = slice(1, None)
        lower_index = tuple(lower)
        upper_index = tuple(upper)
        attachment_face_count += int(
            np.count_nonzero(
                attached_added[lower_index]
                & surviving_source_main[upper_index]
            )
        )
        attachment_face_count += int(
            np.count_nonzero(
                surviving_source_main[lower_index]
                & attached_added[upper_index]
            )
        )
    normalized_attachment_area = attachment_face_count / (
        added_voxels ** (2.0 / 3.0)
    )
    return MaterialAttachmentReport(
        connectivity=CONNECTIVITY,
        source_main_voxels=int(source_sizes[source_main_label]),
        added_voxels=added_voxels,
        removed_source_voxels=removed_source_voxels,
        attached_added_voxels=attached_added_voxels,
        detached_added_voxels=detached_added_voxels,
        attachment_fraction=attached_added_voxels / added_voxels,
        attachment_face_count=attachment_face_count,
        normalized_attachment_area=normalized_attachment_area,
    )


def _sdf_sha256(sdf: DenseSDF) -> str:
    digest = hashlib.sha256()
    digest.update(b"gvls-dense-sdf-v1\0")
    digest.update(str(sdf.phi.dtype).encode("ascii"))
    digest.update(np.asarray(sdf.phi.shape, dtype="<i8").tobytes())
    digest.update(sdf.spec.bounds.astype("<f4", copy=False).tobytes(order="C"))
    digest.update(sdf.phi.astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def _enclosed_components(
    non_negative: np.ndarray,
) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    structure = ndimage.generate_binary_structure(3, 1)
    labels, count = ndimage.label(non_negative, structure=structure)
    if count == 0:
        return labels, ()
    boundary_labels = set(
        np.unique(
            np.concatenate(
                (
                    labels[[0, -1], :, :].reshape(-1),
                    labels[:, [0, -1], :].reshape(-1),
                    labels[:, :, [0, -1]].reshape(-1),
                )
            )
        ).tolist()
    )
    sizes = np.bincount(labels.reshape(-1), minlength=count + 1)
    enclosed = tuple(
        (label, int(sizes[label]))
        for label in range(1, count + 1)
        if label not in boundary_labels
    )
    return labels, enclosed


def seal_unresolved_cavities(
    sdf: DenseSDF,
) -> tuple[DenseSDF, TopologySanitizationReport]:
    """Seal only enclosed non-negative components of at most eight voxels."""

    spacing = sdf.spec.spacing
    if not np.allclose(spacing, spacing[0], atol=1e-7, rtol=0.0):
        raise ContractError("topology sanitization requires isotropic voxel spacing")
    before_hash = _sdf_sha256(sdf)
    volume = sdf.phi[0, 0]
    labels, enclosed = _enclosed_components(volume >= 0.0)
    sealed = tuple(
        (label, size)
        for label, size in enclosed
        if size <= MAX_UNRESOLVED_CAVITY_VOXELS
    )
    if not sealed:
        report = TopologySanitizationReport(
            connectivity=CONNECTIVITY,
            maximum_unresolved_cavity_voxels=MAX_UNRESOLVED_CAVITY_VOXELS,
            enclosed_cavities_before=len(enclosed),
            enclosed_cavities_after=len(enclosed),
            sealed_cavities=0,
            changed_voxels=0,
            largest_sealed_cavity=0,
            max_abs_delta=0.0,
            phi_sha256_before=before_hash,
            phi_sha256_after=before_hash,
        )
        return sdf, report

    updated = np.array(sdf.phi, copy=True)
    updated_volume = updated[0, 0]
    minimum_magnitude = np.float32(0.25 * float(spacing[0]))
    changed_mask = np.zeros(volume.shape, dtype=np.bool_)
    for label, _ in sealed:
        changed_mask |= labels == label
    old_values = updated_volume[changed_mask].copy()
    updated_volume[changed_mask] = -np.maximum(
        np.abs(old_values),
        minimum_magnitude,
    )
    if not np.isfinite(updated).all():
        raise NumericalError("topology sanitization produced NaN or Inf")
    sanitized = DenseSDF(phi=np.ascontiguousarray(updated), spec=sdf.spec)
    _, remaining = _enclosed_components(sanitized.phi[0, 0] >= 0.0)
    if any(size <= MAX_UNRESOLVED_CAVITY_VOXELS for _, size in remaining):
        raise NumericalError("topology sanitization left an unresolved cavity")
    max_abs_delta = float(
        np.max(np.abs(sanitized.phi[0, 0][changed_mask] - old_values))
    )
    if not math.isfinite(max_abs_delta):
        raise NumericalError("topology sanitization delta is non-finite")
    after_hash = _sdf_sha256(sanitized)
    report = TopologySanitizationReport(
        connectivity=CONNECTIVITY,
        maximum_unresolved_cavity_voxels=MAX_UNRESOLVED_CAVITY_VOXELS,
        enclosed_cavities_before=len(enclosed),
        enclosed_cavities_after=len(remaining),
        sealed_cavities=len(sealed),
        changed_voxels=int(np.count_nonzero(changed_mask)),
        largest_sealed_cavity=max(size for _, size in sealed),
        max_abs_delta=max_abs_delta,
        phi_sha256_before=before_hash,
        phi_sha256_after=after_hash,
    )
    return sanitized, report
