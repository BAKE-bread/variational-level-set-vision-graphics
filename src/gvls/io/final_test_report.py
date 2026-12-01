"""Read-only validation for a frozen 200-view final-test report."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gvls.engine.final_test import final_test_gate
from gvls.engine.multiview import (
    ViewSilhouetteMetrics,
    summarize_silhouette_views,
)
from gvls.errors import ContractError
from gvls.io.atomic import canonical_json_bytes, sha256_file
from gvls.io.release_lineage import validate_release_lineage_report

_ROOT_KEYS = frozenset(
    {
        "cuda_device",
        "device",
        "edited_asset",
        "evaluation_contract",
        "gate",
        "inputs",
        "peak_memory_bytes",
        "reconstruction",
        "schema_version",
    }
)
_CONTRACT = {
    "appearance_input": "published_glb_quantized_linear_color_0",
    "boundary_tolerance_pixels": 2.0,
    "candidate_policy": "frozen_no_selection_no_update",
    "image_size": 200,
    "ray_batch_size": 8192,
    "scene": "lego",
    "target_split": "test",
    "view_count": 200,
}
_INPUT_KEYS = frozenset(
    {
        "checkpoint_sha256",
        "dataset_manifest_path",
        "dataset_manifest_sha256",
        "geometry_quality_path",
        "geometry_quality_sha256",
        "release_lineage_path",
        "release_lineage_sha256",
        "reconstructed_glb_path",
        "reconstructed_glb_sha256",
        "reconstructed_glb_vertex_color_sha256",
    }
)
_RECONSTRUCTION_KEYS = frozenset(
    {"appearance", "appearance_runtime", "multiview", "per_view", "runtime"}
)
_EDITED_KEYS = frozenset(
    {
        "metric_semantics",
        "multiview_observation_retention",
        "per_view_observation_retention",
        "runtime",
    }
)


def _object(value: object, name: str, keys: frozenset[str] | None = None) -> dict[str, Any]:
    if not isinstance(value, dict) or (keys is not None and frozenset(value) != keys):
        raise ContractError(f"{name} fields do not match the fixed schema")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{name} must be a non-empty string")
    return value


def _finite(value: object, name: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ContractError(f"{name} must be finite")
    return float(value)


def _read(path: Path | str, name: str) -> tuple[Path, dict[str, Any]]:
    try:
        resolved = Path(path).resolve(strict=True)
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read {name}") from exc
    if not resolved.is_file():
        raise ContractError(f"{name} must be a file")
    return resolved, _object(value, name)


def _resolved_file(value: object, name: str) -> Path:
    try:
        path = Path(_string(value, name)).resolve(strict=True)
    except OSError as exc:
        raise ContractError(f"{name} does not exist") from exc
    if not path.is_file():
        raise ContractError(f"{name} must be a file")
    return path


def _runtime(value: object, name: str) -> None:
    runtime = _object(value, name, frozenset({"elapsed_seconds"}))
    if _finite(runtime.get("elapsed_seconds"), f"{name} elapsed_seconds") < 0.0:
        raise ContractError(f"{name} elapsed_seconds must be non-negative")


def _views(value: object, name: str) -> tuple[ViewSilhouetteMetrics, ...]:
    if not isinstance(value, list) or len(value) != 200:
        raise ContractError(f"{name} must contain exactly 200 views")
    views: list[ViewSilhouetteMetrics] = []
    for index, item in enumerate(value):
        try:
            view = ViewSilhouetteMetrics(**_object(item, f"{name}[{index}]"))
        except TypeError as exc:
            raise ContractError(f"{name}[{index}] fields are invalid") from exc
        for field, field_value in asdict(view).items():
            _finite(field_value, f"{name}[{index}].{field}")
        views.append(view)
    if [view.view_id for view in views] != list(range(200)):
        raise ContractError(f"{name} view_id sequence must equal 0..199")
    return tuple(views)


def _summary(views: tuple[ViewSilhouetteMetrics, ...]) -> dict[str, Any]:
    return asdict(
        summarize_silhouette_views(
            views,
            image_height=200,
            image_width=200,
            boundary_tolerance_pixels=2.0,
        )
    )


def _appearance(value: object) -> dict[str, Any]:
    appearance = _object(value, "test appearance")
    expected = frozenset(
        {
            "fixed_material_rgb_mae_srgb",
            "fixed_material_rgb_psnr_srgb",
            "psnr_gain_over_fixed_material",
            "rgb_mae_srgb",
            "rgb_psnr_srgb",
            "sample_count",
            "schema_version",
            "target_split",
            "target_view_count",
            "visible_vertex_count",
            "visible_vertex_fraction",
        }
    )
    if frozenset(appearance) != expected:
        raise ContractError("test appearance fields do not match the fixed schema")
    if (
        appearance.get("schema_version") != 1
        or appearance.get("target_split") != "test"
        or appearance.get("target_view_count") != 200
        or not isinstance(appearance.get("sample_count"), int)
        or isinstance(appearance.get("sample_count"), bool)
        or int(appearance["sample_count"]) <= 0
        or not isinstance(appearance.get("visible_vertex_count"), int)
        or isinstance(appearance.get("visible_vertex_count"), bool)
        or int(appearance["visible_vertex_count"]) <= 0
    ):
        raise ContractError("test appearance count or split contract is invalid")
    mae = _finite(appearance.get("rgb_mae_srgb"), "test RGB MAE")
    fixed_mae = _finite(
        appearance.get("fixed_material_rgb_mae_srgb"), "fixed RGB MAE"
    )
    psnr = _finite(appearance.get("rgb_psnr_srgb"), "test RGB PSNR")
    fixed_psnr = _finite(
        appearance.get("fixed_material_rgb_psnr_srgb"), "fixed RGB PSNR"
    )
    gain = _finite(
        appearance.get("psnr_gain_over_fixed_material"), "test PSNR gain"
    )
    visible_fraction = _finite(
        appearance.get("visible_vertex_fraction"), "visible vertex fraction"
    )
    if (
        not 0.0 <= mae <= 1.0
        or not 0.0 <= fixed_mae <= 1.0
        or not 0.0 <= visible_fraction <= 1.0
        or not math.isclose(gain, psnr - fixed_psnr, abs_tol=1e-12, rel_tol=0.0)
    ):
        raise ContractError("test appearance metrics are internally inconsistent")
    return appearance


def validate_final_test_report(
    report_path: Path | str,
    lineage_path: Path | str,
) -> dict[str, Any]:
    """Validate report schema, aggregates, check flags, and upstream file hashes."""

    path, report = _read(report_path, "final test report")
    if frozenset(report) != _ROOT_KEYS or report.get("schema_version") != 1:
        raise ContractError("final test report schema is incompatible")
    if report.get("evaluation_contract") != _CONTRACT:
        raise ContractError("final test evaluation contract changed")
    lineage = validate_release_lineage_report(lineage_path)
    inputs = _object(report.get("inputs"), "final test inputs", _INPUT_KEYS)
    if (
        _resolved_file(inputs.get("release_lineage_path"), "lineage path")
        != Path(lineage["report_path"])
        or inputs.get("release_lineage_sha256") != lineage["report_sha256"]
    ):
        raise ContractError("final test report is bound to another release lineage")
    geometry = _object(lineage.get("geometry_quality"), "lineage geometry")
    quality_path = _resolved_file(
        inputs.get("geometry_quality_path"), "geometry quality path"
    )
    if (
        quality_path != Path(_string(geometry.get("path"), "lineage quality path"))
        or inputs.get("geometry_quality_sha256") != sha256_file(quality_path)
        or inputs.get("checkpoint_sha256")
        != _object(geometry.get("checkpoint"), "lineage checkpoint").get("sha256")
    ):
        raise ContractError("final test geometry lineage is inconsistent")
    assets = _object(geometry.get("assets"), "lineage assets")
    reconstructed = _object(assets.get("reconstructed"), "reconstructed asset")
    glb_path = _resolved_file(inputs.get("reconstructed_glb_path"), "GLB path")
    if (
        glb_path != Path(_string(reconstructed.get("glb_path"), "lineage GLB path"))
        or inputs.get("reconstructed_glb_sha256") != sha256_file(glb_path)
    ):
        raise ContractError("final test report is bound to another GLB")
    _, quality = _read(quality_path, "geometry quality")
    export = _object(
        _object(
            _object(quality.get("reconstruction"), "quality reconstruction").get(
                "asset"
            ),
            "quality reconstruction asset",
        ).get("export"),
        "quality reconstruction export",
    )
    if inputs.get("reconstructed_glb_vertex_color_sha256") != export.get(
        "glb_vertex_color_sha256"
    ):
        raise ContractError("final test COLOR_0 evidence is inconsistent")
    manifest = _resolved_file(
        inputs.get("dataset_manifest_path"), "dataset manifest path"
    )
    if inputs.get("dataset_manifest_sha256") != sha256_file(manifest):
        raise ContractError("final test dataset manifest hash changed")

    reconstruction = _object(
        report.get("reconstruction"), "test reconstruction", _RECONSTRUCTION_KEYS
    )
    reconstruction_views = _views(reconstruction.get("per_view"), "reconstruction views")
    reconstruction_summary = _summary(reconstruction_views)
    if canonical_json_bytes(reconstruction_summary) != canonical_json_bytes(
        reconstruction.get("multiview")
    ):
        raise ContractError("reconstruction test summary does not reproduce")
    appearance = _appearance(reconstruction.get("appearance"))
    _runtime(reconstruction.get("appearance_runtime"), "appearance runtime")
    _runtime(reconstruction.get("runtime"), "reconstruction runtime")

    edited = _object(report.get("edited_asset"), "test edited asset", _EDITED_KEYS)
    if (
        edited.get("metric_semantics")
        != "observation_retention_not_reconstruction_accuracy"
    ):
        raise ContractError("edited test metric semantics changed")
    edited_views = _views(
        edited.get("per_view_observation_retention"), "edited views"
    )
    if canonical_json_bytes(_summary(edited_views)) != canonical_json_bytes(
        edited.get("multiview_observation_retention")
    ):
        raise ContractError("edited test summary does not reproduce")
    _runtime(edited.get("runtime"), "edited runtime")

    expected_gate = final_test_gate(reconstruction_summary, appearance)
    if canonical_json_bytes(expected_gate) != canonical_json_bytes(report.get("gate")):
        raise ContractError("final test gate does not reproduce")
    if expected_gate["release_ready"] is not True:
        raise ContractError("final test report is not release-ready")
    if not isinstance(report.get("device"), str):
        raise ContractError("final test device must be a string")
    peak = report.get("peak_memory_bytes")
    if not isinstance(peak, int) or isinstance(peak, bool) or peak < 0:
        raise ContractError("final test peak memory must be a non-negative integer")
    cuda_device = report.get("cuda_device")
    if cuda_device is not None and not isinstance(cuda_device, str):
        raise ContractError("final test cuda_device must be null or a string")
    return {
        **report,
        "report_path": str(path),
        "report_sha256": sha256_file(path),
    }
