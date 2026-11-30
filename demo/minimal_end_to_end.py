"""Synthetic multi-view reconstruction, SDF evolution, editing, and rendering.

The demo deliberately uses NumPy/SciPy instead of the production PyTorch path so
that it remains a small, CPU-runnable acceptance artifact.  It exercises the
same sign convention and discrete geometric operators specified by the project
solution: phi < 0 is inside and phi > 0 is outside.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np
from scipy import ndimage  # type: ignore[import-untyped]

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class View:
    """Orthographic camera represented by object rotations in degrees."""

    azimuth: float
    elevation: float


TRAIN_VIEWS = (
    View(0.0, 0.0),
    View(45.0, 18.0),
    View(90.0, -18.0),
    View(135.0, 22.0),
    View(180.0, 0.0),
    View(270.0, -22.0),
)
HELD_OUT_VIEW = View(32.0, -11.0)


def make_grid(resolution: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a cell-centred xyz grid in the normalized cube [-1, 1]^3."""
    if resolution < 24:
        raise ValueError("resolution must be at least 24")
    axis = np.linspace(-1.0, 1.0, resolution, dtype=np.float64)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    return x, y, z


def sphere_sdf(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    center: tuple[float, float, float],
    radius: float,
) -> np.ndarray:
    """Evaluate an exact sphere signed distance field."""
    cx, cy, cz = center
    return np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) - radius


def smooth_union(a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
    """Stable log-sum-exp smooth minimum for two SDFs."""
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    return -radius * np.logaddexp(-a / radius, -b / radius)


def build_reference_sdf(resolution: int) -> np.ndarray:
    """Create a non-convex closed reference object."""
    x, y, z = make_grid(resolution)
    body = sphere_sdf(x, y, z, (-0.16, -0.03, 0.0), 0.53)
    lobe = sphere_sdf(x, y, z, (0.34, 0.17, 0.06), 0.31)
    lower = sphere_sdf(x, y, z, (0.22, -0.30, -0.12), 0.24)
    return smooth_union(smooth_union(body, lobe, 0.055), lower, 0.045)


def rotate_to_camera(volume: np.ndarray, view: View, order: int) -> np.ndarray:
    """Rotate a z-y-x volume into an orthographic camera frame."""
    rotated = ndimage.rotate(
        volume,
        view.azimuth,
        axes=(1, 2),
        reshape=False,
        order=order,
        mode="constant",
        cval=0.0,
        prefilter=order > 1,
    )
    return ndimage.rotate(
        rotated,
        view.elevation,
        axes=(0, 1),
        reshape=False,
        order=order,
        mode="constant",
        cval=0.0,
        prefilter=order > 1,
    )


def rotate_from_camera(volume: np.ndarray, view: View, order: int) -> np.ndarray:
    """Apply the inverse of :func:`rotate_to_camera`."""
    rotated = ndimage.rotate(
        volume,
        -view.elevation,
        axes=(0, 1),
        reshape=False,
        order=order,
        mode="constant",
        cval=0.0,
        prefilter=order > 1,
    )
    return ndimage.rotate(
        rotated,
        -view.azimuth,
        axes=(1, 2),
        reshape=False,
        order=order,
        mode="constant",
        cval=0.0,
        prefilter=order > 1,
    )


def render_mask(occupancy: np.ndarray, view: View) -> np.ndarray:
    """Render an orthographic binary silhouette."""
    camera_volume = rotate_to_camera(occupancy.astype(np.float64), view, order=1)
    return camera_volume.max(axis=0) >= 0.35


def reconstruct_visual_hull(
    masks: Iterable[np.ndarray],
    views: Iterable[View],
) -> np.ndarray:
    """Intersect the silhouette cones of all orthographic views."""
    mask_list = list(masks)
    view_list = list(views)
    if not mask_list or len(mask_list) != len(view_list):
        raise ValueError("masks and views must be non-empty and have equal length")
    shape = mask_list[0].shape
    if any(mask.shape != shape for mask in mask_list):
        raise ValueError("all masks must have the same shape")

    resolution = shape[0]
    hull_score = np.ones((resolution, resolution, resolution), dtype=np.float64)
    for mask, view in zip(mask_list, view_list, strict=True):
        cone = np.repeat(mask[np.newaxis, :, :], resolution, axis=0)
        world_cone = rotate_from_camera(cone.astype(np.float64), view, order=1)
        hull_score = np.minimum(hull_score, world_cone)
    return hull_score >= 0.56


def occupancy_to_sdf(occupancy: np.ndarray) -> np.ndarray:
    """Convert occupancy to a signed distance field measured in voxel units."""
    if occupancy.ndim != 3 or occupancy.dtype != np.bool_:
        raise TypeError("occupancy must be a 3-D boolean array")
    if not occupancy.any() or occupancy.all():
        raise ValueError("occupancy must contain both inside and outside voxels")
    outside_distance = ndimage.distance_transform_edt(~occupancy)
    inside_distance = ndimage.distance_transform_edt(occupancy)
    return outside_distance - inside_distance


def divergence(vector: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Central-difference divergence in z-y-x order with unit grid spacing."""
    return sum(
        np.gradient(component, axis=axis, edge_order=1)
        for axis, component in enumerate(vector)
    )


def drlse_step(
    phi: np.ndarray,
    *,
    time_step: float = 0.08,
    distance_weight: float = 0.18,
    area_weight: float = 0.015,
    epsilon: float = 1.5,
    band_width: float = 5.0,
) -> np.ndarray:
    """One explicit double-well DRLSE and mean-curvature step."""
    if phi.ndim != 3 or not np.isfinite(phi).all():
        raise ValueError("phi must be a finite 3-D array")
    gz, gy, gx = np.gradient(phi, edge_order=1)
    magnitude = np.sqrt(gz * gz + gy * gy + gx * gx + 1.0e-12)

    small = magnitude <= 1.0
    dp = np.empty_like(magnitude)
    dp[small] = np.sinc(2.0 * magnitude[small])
    dp[~small] = 1.0 - 1.0 / magnitude[~small]
    distance_flow = divergence((dp * gz, dp * gy, dp * gx))

    nz, ny, nx = gz / magnitude, gy / magnitude, gx / magnitude
    curvature = divergence((nz, ny, nx))
    delta = np.zeros_like(phi)
    near = np.abs(phi) <= epsilon
    delta[near] = (
        1.0 + np.cos(math.pi * phi[near] / epsilon)
    ) / (2.0 * epsilon)
    update = distance_weight * distance_flow + area_weight * delta * curvature

    result = phi.copy()
    band = np.abs(phi) <= band_width
    result[band] += time_step * np.clip(update[band], -0.75, 0.75)
    return result


def evolve_sdf(phi: np.ndarray, steps: int) -> np.ndarray:
    """Run the small reference evolution used by this demo."""
    if steps < 0:
        raise ValueError("steps must be non-negative")
    result = phi.copy()
    for _ in range(steps):
        result = drlse_step(result)
    return result


def edit_sdf(phi_voxels: np.ndarray) -> np.ndarray:
    """Smooth-union a procedural spherical handle into a reconstructed SDF."""
    resolution = phi_voxels.shape[0]
    spacing = 2.0 / (resolution - 1)
    phi_world = phi_voxels * spacing
    x, y, z = make_grid(resolution)
    handle = sphere_sdf(x, y, z, (0.46, -0.40, 0.10), 0.24)
    return smooth_union(phi_world, handle, 0.035) / spacing


def render_shaded(phi: np.ndarray, view: View) -> tuple[np.ndarray, np.ndarray]:
    """Render a deterministic Lambertian preview and its silhouette."""
    camera_phi = rotate_to_camera(phi, view, order=1)
    inside = camera_phi < 0.0
    hit = np.asarray(inside.any(axis=0), dtype=np.bool_)
    first = np.argmax(inside, axis=0)

    gz, gy, gx = np.gradient(camera_phi, edge_order=1)
    yy, xx = np.indices(hit.shape)
    normal = np.stack(
        (gx[first, yy, xx], gy[first, yy, xx], gz[first, yy, xx]), axis=-1
    )
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1.0e-12
    light = np.asarray((-0.35, -0.25, -0.90), dtype=np.float64)
    light /= np.linalg.norm(light)
    diffuse = np.maximum(np.einsum("...i,i->...", normal, light), 0.0)
    shaded = np.ones(hit.shape, dtype=np.float64)
    shaded[hit] = 0.18 + 0.72 * diffuse[hit]
    return np.asarray(shaded), hit


def silhouette_iou(prediction: np.ndarray, target: np.ndarray) -> float:
    """Return binary intersection-over-union."""
    union = np.logical_or(prediction, target).sum()
    if union == 0:
        raise ValueError("IoU is undefined for two empty masks")
    return float(np.logical_and(prediction, target).sum() / union)


def _face_corners(
    z: int,
    y: int,
    x: int,
    axis: int,
    positive: bool,
) -> tuple[tuple[int, int, int], ...]:
    """Return lattice corners for one voxel face in z-y-x order."""
    if axis == 0:
        zz = z + int(positive)
        return ((zz, y, x), (zz, y + 1, x), (zz, y + 1, x + 1), (zz, y, x + 1))
    if axis == 1:
        yy = y + int(positive)
        return ((z, yy, x), (z, yy, x + 1), (z + 1, yy, x + 1), (z + 1, yy, x))
    xx = x + int(positive)
    return ((z, y, xx), (z + 1, y, xx), (z + 1, y + 1, xx), (z, y + 1, xx))


def export_voxel_obj(occupancy: np.ndarray, path: Path) -> tuple[int, int]:
    """Export the boundary of a binary voxel solid as a watertight OBJ."""
    resolution = occupancy.shape[0]
    vertices: list[tuple[float, float, float]] = []
    vertex_ids: dict[tuple[int, int, int], int] = {}
    faces: list[tuple[int, int, int]] = []

    def vertex_id(corner: tuple[int, int, int]) -> int:
        if corner not in vertex_ids:
            z, y, x = corner
            scale = 2.0 / resolution
            vertices.append((-1.0 + x * scale, -1.0 + y * scale, -1.0 + z * scale))
            vertex_ids[corner] = len(vertices)
        return vertex_ids[corner]

    for z, y, x in np.argwhere(occupancy):
        for axis in range(3):
            for positive in (False, True):
                neighbour = [z, y, x]
                neighbour[axis] += 1 if positive else -1
                exposed = (
                    neighbour[axis] < 0
                    or neighbour[axis] >= resolution
                    or not occupancy[tuple(neighbour)]
                )
                if not exposed:
                    continue
                corners = _face_corners(int(z), int(y), int(x), axis, positive)
                ids = tuple(vertex_id(corner) for corner in corners)
                if positive:
                    faces.extend(((ids[0], ids[1], ids[2]), (ids[0], ids[2], ids[3])))
                else:
                    faces.extend(((ids[0], ids[2], ids[1]), (ids[0], ids[3], ids[2])))

    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("# GVLS minimal demo voxel-surface export\n")
        for x, y, z in vertices:
            stream.write(f"v {x:.7f} {y:.7f} {z:.7f}\n")
        for a, b, c in faces:
            stream.write(f"f {a} {b} {c}\n")
    return len(vertices), len(faces)


def save_mask_sheet(masks: list[np.ndarray], output_path: Path) -> None:
    """Save the six synthetic input silhouettes."""
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), constrained_layout=True)
    for index, (axis, mask) in enumerate(zip(axes.flat, masks, strict=True)):
        axis.imshow(mask, cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(f"input view {index}")
        axis.axis("off")
    figure.savefig(output_path, dpi=140)
    plt.close(figure)


def save_comparison(
    ground_truth: np.ndarray,
    reconstructed: np.ndarray,
    edited: np.ndarray,
    output_path: Path,
) -> None:
    """Save held-out ground-truth, reconstructed, and edited previews."""
    figure, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), constrained_layout=True)
    panels = (
        ("held-out target", ground_truth),
        ("reconstruction", reconstructed),
        ("after SDF edit", edited),
    )
    for axis, (title, image) in zip(axes, panels, strict=True):
        axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(title)
        axis.axis("off")
    figure.savefig(output_path, dpi=140)
    plt.close(figure)


def run_demo(output_dir: Path, resolution: int = 48, evolution_steps: int = 8) -> dict[str, float | int]:
    """Execute the complete reference pipeline and return acceptance metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_sdf = build_reference_sdf(resolution)
    reference_occupancy = reference_sdf < 0.0
    input_masks = [render_mask(reference_occupancy, view) for view in TRAIN_VIEWS]

    hull = reconstruct_visual_hull(input_masks, TRAIN_VIEWS)
    reconstructed_sdf = evolve_sdf(occupancy_to_sdf(hull), evolution_steps)
    edited_sdf = edit_sdf(reconstructed_sdf)

    target_image, target_mask = render_shaded(reference_sdf, HELD_OUT_VIEW)
    reconstructed_image, reconstructed_mask = render_shaded(
        reconstructed_sdf, HELD_OUT_VIEW
    )
    edited_image, _ = render_shaded(edited_sdf, HELD_OUT_VIEW)

    input_ious = [
        silhouette_iou(render_mask(reconstructed_sdf < 0.0, view), mask)
        for view, mask in zip(TRAIN_VIEWS, input_masks, strict=True)
    ]
    vertices, faces = export_voxel_obj(edited_sdf < 0.0, output_dir / "edited_mesh.obj")
    metrics: dict[str, float | int] = {
        "resolution": resolution,
        "input_silhouette_iou_mean": float(np.mean(input_ious)),
        "held_out_silhouette_iou": silhouette_iou(reconstructed_mask, target_mask),
        "synthetic_volume_iou": silhouette_iou(
            reconstructed_sdf < 0.0, reference_occupancy
        ),
        "edited_voxel_delta": int(
            np.logical_xor(edited_sdf < 0.0, reconstructed_sdf < 0.0).sum()
        ),
        "mesh_vertices": vertices,
        "mesh_faces": faces,
    }

    save_mask_sheet(input_masks, output_dir / "input_silhouettes.png")
    save_comparison(
        target_image,
        reconstructed_image,
        edited_image,
        output_dir / "held_out_comparison.png",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/demo"),
        help="directory for PNG, OBJ, and JSON outputs",
    )
    parser.add_argument("--resolution", type=int, default=48)
    parser.add_argument("--evolution-steps", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    metrics = run_demo(args.output_dir, args.resolution, args.evolution_steps)
    print(json.dumps(metrics, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
