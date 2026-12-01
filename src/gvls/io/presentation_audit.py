"""Independent inspection of a completed Blender presentation directory."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, TypedDict

import cv2  # type: ignore[import-not-found]
import numpy as np
from PIL import Image

from gvls.errors import ContractError
from gvls.io.atomic import sha256_file
from gvls.io.presentation import load_presentation_spec

_MANIFEST_KEYS = frozenset(
    {
        "asset_path",
        "asset_sha256",
        "blender_version",
        "camera",
        "config_path",
        "config_sha256",
        "failed_checks",
        "hero_luminance",
        "light_count",
        "mesh",
        "mode",
        "output_hashes",
        "output_paths",
        "release_ready",
        "render",
        "schema_version",
    }
)
_OUTPUT_KEYS = frozenset({"hero_png", "presentation_blend", "turntable_mp4"})
_RENDER_KEYS = frozenset(
    {"codec", "container", "engine", "fps", "frames", "resolution", "samples"}
)
_LUMINANCE_KEYS = frozenset({"mean", "p05", "p50", "p95", "span_p95_p05"})
_MINIMUM_VIDEO_SIZE_BYTES = 100_000
_MINIMUM_QUARTER_MOTION_MAE = 2.0
_MAXIMUM_LOOP_ENDPOINT_MAE = 6.0
_MAXIMUM_LOOP_STEP_RATIO = 1.25


class _ImageMetrics(TypedDict):
    dimensions: list[int]
    mean_linear_luminance: float
    p05_linear_luminance: float
    p50_linear_luminance: float
    p95_linear_luminance: float
    span_p95_p05: float


def _mapping(value: object, name: str, keys: frozenset[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or frozenset(value) != keys:
        raise ContractError(f"{name} fields do not match the fixed schema")
    return value


def _finite_number(value: object, name: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ContractError(f"{name} must be finite")
    return float(value)


def _resolved_file(value: object, name: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise ContractError(f"{name} must be a filesystem path")
    try:
        path = Path(value).resolve(strict=True)
    except OSError as exc:
        raise ContractError(f"{name} does not exist") from exc
    if not path.is_file():
        raise ContractError(f"{name} must be a file")
    return path


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("cannot read presentation manifest") from exc
    manifest = _mapping(value, "presentation manifest", _MANIFEST_KEYS)
    if manifest["schema_version"] not in (1, 2) or isinstance(
        manifest["schema_version"], bool
    ):
        raise ContractError("presentation manifest schema_version must equal 1 or 2")
    _mapping(manifest["output_hashes"], "output hashes", _OUTPUT_KEYS)
    _mapping(manifest["output_paths"], "output paths", _OUTPUT_KEYS)
    _mapping(manifest["render"], "render", _RENDER_KEYS)
    luminance = _mapping(manifest["hero_luminance"], "hero luminance", _LUMINANCE_KEYS)
    for key, item in luminance.items():
        _finite_number(item, f"hero luminance {key}")
    return manifest


def _image_metrics(path: Path) -> _ImageMetrics:
    try:
        srgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    except (OSError, ValueError) as exc:
        raise ContractError("cannot decode hero PNG") from exc
    if srgb.ndim != 3 or srgb.shape[2] != 3:
        raise ContractError("hero PNG must decode to RGB")
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )
    luminance = linear @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
    p05, p50, p95 = (float(np.quantile(luminance, value)) for value in (0.05, 0.5, 0.95))
    return {
        "dimensions": [int(srgb.shape[1]), int(srgb.shape[0])],
        "mean_linear_luminance": float(np.mean(luminance, dtype=np.float64)),
        "p05_linear_luminance": p05,
        "p50_linear_luminance": p50,
        "p95_linear_luminance": p95,
        "span_p95_p05": p95 - p05,
    }


def _video_metrics(path: Path, expected_frames: int) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ContractError("cannot decode turntable MP4")
    declared_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    quarter_indices = [int(index * (expected_frames - 1) / 4) for index in range(5)]
    sample_indices = sorted(set((*quarter_indices, 1, expected_frames - 2)))
    sampled: dict[int, np.ndarray] = {}
    decoded_frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if decoded_frames in sample_indices:
            sampled[decoded_frames] = frame
        decoded_frames += 1
    capture.release()
    quarter_motion = []
    if all(index in sampled for index in sample_indices):
        quarter_motion = [
            float(
                np.mean(
                    np.abs(
                        sampled[right].astype(np.float32)
                        - sampled[left].astype(np.float32)
                    ),
                    dtype=np.float64,
                )
            )
            for left, right in zip(
                quarter_indices[:-1], quarter_indices[1:], strict=True
            )
        ]
        edge_step = [
            float(
                np.mean(
                    np.abs(
                        sampled[right].astype(np.float32)
                        - sampled[left].astype(np.float32)
                    ),
                    dtype=np.float64,
                )
            )
            for left, right in ((0, 1), (expected_frames - 2, expected_frames - 1))
        ]
        loop_endpoint = float(
            np.mean(
                np.abs(
                    sampled[quarter_indices[-1]].astype(np.float32)
                    - sampled[quarter_indices[0]].astype(np.float32)
                ),
                dtype=np.float64,
            )
        )
        loop_step_ratio = loop_endpoint / max(edge_step)
    else:
        edge_step = []
        loop_endpoint = math.inf
        loop_step_ratio = math.inf
    return {
        "declared_frames": declared_frames,
        "decoded_frames": decoded_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "sample_indices": quarter_indices,
        "quarter_motion_mae": quarter_motion,
        "edge_step_mae": edge_step,
        "loop_endpoint_mae": loop_endpoint,
        "loop_step_ratio": loop_step_ratio,
    }


def audit_presentation_directory(directory: Path | str) -> dict[str, Any]:
    """Inspect one complete render without invoking Blender or modifying its outputs."""

    try:
        root = Path(directory).resolve(strict=True)
    except (OSError, TypeError) as exc:
        raise ContractError("presentation directory does not exist") from exc
    if not root.is_dir():
        raise ContractError("presentation directory must be a directory")
    manifest_path = root / "presentation_manifest.json"
    manifest = _read_manifest(manifest_path)
    failed: list[str] = []

    if manifest["mode"] != "complete":
        failed.append("manifest_mode")
    if manifest["release_ready"] is not True or manifest["failed_checks"] != []:
        failed.append("manifest_release_ready")
    if manifest["schema_version"] != 2:
        failed.append("parent_transform_provenance")
    else:
        mesh = manifest["mesh"]
        if not isinstance(mesh, dict):
            raise ContractError("manifest mesh must be an object")
        parent_bounds_delta = _finite_number(
            mesh.get("post_parent_bounds_max_abs_delta"),
            "post-parent bounds delta",
        )
        if parent_bounds_delta > 1e-6:
            failed.append("parent_transform_bounds")

    render = manifest["render"]
    if (
        render["container"] != "MPEG4"
        or render["codec"] != "H264"
        or render["engine"] != "BLENDER_EEVEE"
    ):
        failed.append("render_contract")
    for key in ("fps", "frames", "resolution", "samples"):
        if not isinstance(render[key], int) or isinstance(render[key], bool):
            raise ContractError(f"render {key} must be an integer")

    asset_path = _resolved_file(manifest["asset_path"], "asset path")
    config_path = _resolved_file(manifest["config_path"], "config path")
    spec = load_presentation_spec(config_path)
    if sha256_file(asset_path) != manifest["asset_sha256"]:
        failed.append("asset_sha256")
    if sha256_file(config_path) != manifest["config_sha256"]:
        failed.append("config_sha256")
    if (
        render["fps"] != spec.turntable_fps
        or render["frames"] != spec.turntable_frames
        or render["resolution"] != spec.resolution
        or render["samples"] != spec.samples
    ):
        failed.append("config_render_contract")

    output_paths: dict[str, Path] = {}
    for key, filename in (
        ("hero_png", "hero.png"),
        ("presentation_blend", "presentation.blend"),
        (
            "turntable_mp4",
            f"turntable_{1:04d}-{spec.turntable_frames:04d}.mp4",
        ),
    ):
        recorded = manifest["output_paths"][key]
        if not isinstance(recorded, str):
            raise ContractError(f"output path {key} must be a string")
        path = _resolved_file(recorded, f"output path {key}")
        expected = _resolved_file(root / filename, f"presentation output {key}")
        output_paths[key] = expected
        if path != expected:
            failed.append(f"{key}_path")
        recorded_hash = manifest["output_hashes"][key]
        if not isinstance(recorded_hash, str) or sha256_file(expected) != recorded_hash:
            failed.append(f"{key}_sha256")

    image = _image_metrics(output_paths["hero_png"])
    expected_dimensions = [spec.resolution, spec.resolution]
    if image["dimensions"] != expected_dimensions:
        failed.append("hero_dimensions")
    if not (
        spec.minimum_mean_linear_luminance
        <= image["mean_linear_luminance"]
        <= spec.maximum_mean_linear_luminance
    ):
        failed.append("hero_mean_luminance")
    if image["span_p95_p05"] < spec.minimum_luminance_span:
        failed.append("hero_luminance_span")
    manifest_luminance = manifest["hero_luminance"]
    image_to_manifest = (
        (image["mean_linear_luminance"], manifest_luminance["mean"]),
        (image["p05_linear_luminance"], manifest_luminance["p05"]),
        (image["p50_linear_luminance"], manifest_luminance["p50"]),
        (image["p95_linear_luminance"], manifest_luminance["p95"]),
        (image["span_p95_p05"], manifest_luminance["span_p95_p05"]),
    )
    if any(
        abs(image_value - float(manifest_value)) > 2e-6
        for image_value, manifest_value in image_to_manifest
    ):
        failed.append("hero_luminance_provenance")

    video_path = output_paths["turntable_mp4"]
    video = _video_metrics(video_path, spec.turntable_frames)
    if video_path.stat().st_size < _MINIMUM_VIDEO_SIZE_BYTES:
        failed.append("turntable_size")
    with video_path.open("rb") as stream:
        stream.seek(4)
        if stream.read(4) != b"ftyp":
            failed.append("turntable_container")
    if (
        video["declared_frames"] != spec.turntable_frames
        or video["decoded_frames"] != spec.turntable_frames
    ):
        failed.append("turntable_frame_count")
    if abs(video["fps"] - spec.turntable_fps) > 1e-3:
        failed.append("turntable_fps")
    if [video["width"], video["height"]] != expected_dimensions:
        failed.append("turntable_dimensions")
    if (
        len(video["quarter_motion_mae"]) != 4
        or min(video["quarter_motion_mae"], default=-math.inf)
        < _MINIMUM_QUARTER_MOTION_MAE
    ):
        failed.append("turntable_motion")
    if (
        video["loop_endpoint_mae"] > _MAXIMUM_LOOP_ENDPOINT_MAE
        or video["loop_step_ratio"] > _MAXIMUM_LOOP_STEP_RATIO
    ):
        failed.append("turntable_loop")

    failed = sorted(set(failed))
    return {
        "schema_version": 2,
        "presentation_directory": str(root),
        "presentation_manifest_sha256": sha256_file(manifest_path),
        "asset_sha256": sha256_file(asset_path),
        "config_sha256": sha256_file(config_path),
        "output_hashes": {
            key: sha256_file(path) for key, path in output_paths.items()
        },
        "image": image,
        "video": video,
        "thresholds": {
            "minimum_video_size_bytes": _MINIMUM_VIDEO_SIZE_BYTES,
            "minimum_quarter_motion_mae": _MINIMUM_QUARTER_MOTION_MAE,
            "maximum_loop_endpoint_mae": _MAXIMUM_LOOP_ENDPOINT_MAE,
            "maximum_loop_step_ratio": _MAXIMUM_LOOP_STEP_RATIO,
        },
        "failed_checks": failed,
        "release_ready": not failed,
    }
