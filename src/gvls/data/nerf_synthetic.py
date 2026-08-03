"""Strict loader for the eight NeRF Synthetic scenes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from gvls.data.contracts import CameraBatch, SceneSplit, SilhouetteBatch
from gvls.errors import ContractError

Split = Literal["train", "val", "test"]
EXPECTED_SCENES = (
    "chair",
    "drums",
    "ficus",
    "hotdog",
    "lego",
    "materials",
    "mic",
    "ship",
)
EXPECTED_SPLIT_COUNTS: dict[Split, int] = {"train": 100, "val": 100, "test": 200}
DEFAULT_IMAGE_SIZE: dict[Split, int] = {"train": 400, "val": 800, "test": 800}


def _read_metadata(scene_dir: Path, split: Split) -> dict[str, Any]:
    metadata_path = scene_dir / f"transforms_{split}.json"
    try:
        raw = metadata_path.read_text(encoding="utf-8")
        metadata = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read valid metadata: {metadata_path}") from exc
    if not isinstance(metadata, dict):
        raise ContractError(f"metadata root must be an object: {metadata_path}")
    if "camera_angle_x" not in metadata or "frames" not in metadata:
        raise ContractError(f"metadata lacks camera_angle_x or frames: {metadata_path}")
    angle = metadata["camera_angle_x"]
    frames = metadata["frames"]
    if not isinstance(angle, (int, float)) or not math.isfinite(float(angle)):
        raise ContractError("camera_angle_x must be finite")
    if not 0.0 < float(angle) < math.pi:
        raise ContractError("camera_angle_x must lie in (0,pi)")
    if not isinstance(frames, list) or not frames:
        raise ContractError("frames must be a non-empty array")
    return metadata


def _resolve_frame_png(scene_dir: Path, file_path: object) -> Path:
    if not isinstance(file_path, str) or not file_path:
        raise ContractError("frame file_path must be a non-empty string")
    relative = Path(file_path)
    if relative.is_absolute():
        raise ContractError("absolute frame paths are forbidden")
    if relative.suffix:
        if relative.suffix.lower() != ".png":
            raise ContractError("only PNG frame paths are accepted")
    else:
        relative = relative.with_suffix(".png")
    scene_root = scene_dir.resolve(strict=True)
    try:
        resolved = (scene_root / relative).resolve(strict=True)
    except OSError as exc:
        raise ContractError(f"frame image does not exist: {relative}") from exc
    if not resolved.is_relative_to(scene_root):
        raise ContractError("frame path escapes the scene directory")
    return resolved


def _parse_transform(frame: object, frame_index: int) -> np.ndarray:
    if not isinstance(frame, dict) or "transform_matrix" not in frame:
        raise ContractError(f"frame {frame_index} lacks transform_matrix")
    try:
        matrix = np.asarray(frame["transform_matrix"], dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"frame {frame_index} transform_matrix is invalid") from exc
    if matrix.shape != (4, 4):
        raise ContractError(f"frame {frame_index} transform_matrix must be 4x4")
    return matrix


def _load_alpha(path: Path, image_size: int) -> np.ndarray:
    try:
        with Image.open(path) as image:
            image.load()
            if image.mode != "RGBA":
                raise ContractError(f"image must be RGBA: {path}")
            alpha = image.getchannel("A")
            if alpha.size != (image_size, image_size):
                alpha = alpha.resize(
                    (image_size, image_size),
                    resample=Image.Resampling.NEAREST,
                )
            mask = np.asarray(alpha, dtype=np.uint8) >= 128
    except (OSError, UnidentifiedImageError) as exc:
        raise ContractError(f"cannot decode PNG: {path}") from exc
    return np.ascontiguousarray(mask, dtype=np.bool_)


def _build_scene_split(
    scene_dir: Path,
    split: Split,
    frame_indices: Sequence[int],
    image_size: int,
) -> SceneSplit:
    if image_size <= 0:
        raise ContractError("image_size must be positive")
    metadata = _read_metadata(scene_dir, split)
    frames = metadata["frames"]
    indices = tuple(frame_indices)
    if not indices:
        raise ContractError("frame_indices must be non-empty")
    if len(set(indices)) != len(indices):
        raise ContractError("frame_indices must be unique")
    if any(not isinstance(index, int) or isinstance(index, bool) for index in indices):
        raise ContractError("frame_indices must contain integers")
    if min(indices) < 0 or max(indices) >= len(frames):
        raise ContractError("frame index is outside metadata")

    paths: list[Path] = []
    transforms: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for index in indices:
        frame = frames[index]
        if not isinstance(frame, dict) or "file_path" not in frame:
            raise ContractError(f"frame {index} lacks file_path")
        path = _resolve_frame_png(scene_dir, frame["file_path"])
        paths.append(path)
        transforms.append(_parse_transform(frame, index))
        masks.append(_load_alpha(path, image_size))

    angle = float(metadata["camera_angle_x"])
    focal = 0.5 * image_size / math.tan(0.5 * angle)
    intrinsics_one = np.array(
        [
            [focal, 0.0, 0.5 * image_size],
            [0.0, focal, 0.5 * image_size],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    c2w = np.ascontiguousarray(np.stack(transforms), dtype=np.float32)
    intrinsics = np.ascontiguousarray(
        np.repeat(intrinsics_one[None, :, :], len(indices), axis=0),
        dtype=np.float32,
    )
    mask = np.ascontiguousarray(np.stack(masks), dtype=np.bool_)
    view_id = np.ascontiguousarray(np.asarray(indices), dtype=np.int64)
    cameras = CameraBatch(c2w=c2w, intrinsics=intrinsics, height=image_size, width=image_size)
    silhouettes = SilhouetteBatch(mask=mask, view_id=view_id)
    return SceneSplit(
        scene_name=scene_dir.name,
        split=split,
        cameras=cameras,
        silhouettes=silhouettes,
        image_paths=tuple(paths),
    )


def load_scene_split(scene_dir: Path | str, split: Split) -> SceneSplit:
    """Load a complete production split at its fixed processing resolution."""

    scene_path = Path(scene_dir)
    metadata = _read_metadata(scene_path, split)
    frames = metadata["frames"]
    expected = EXPECTED_SPLIT_COUNTS[split]
    if len(frames) != expected:
        raise ContractError(
            f"{scene_path.name}/{split} must contain {expected} frames, got {len(frames)}"
        )
    if scene_path.name not in EXPECTED_SCENES:
        raise ContractError(f"unsupported NeRF Synthetic scene: {scene_path.name}")
    return _build_scene_split(
        scene_path,
        split,
        range(len(frames)),
        DEFAULT_IMAGE_SIZE[split],
    )


def load_scene_frames(
    scene_dir: Path | str,
    split: Split,
    frame_indices: Sequence[int],
    *,
    image_size: int,
) -> SceneSplit:
    """Load an explicit diagnostic subset; production code uses load_scene_split."""

    return _build_scene_split(Path(scene_dir), split, frame_indices, image_size)

