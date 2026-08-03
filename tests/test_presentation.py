from __future__ import annotations

import json
from pathlib import Path

import pytest

from gvls.errors import ContractError
from gvls.io.presentation import load_presentation_spec
from gvls.io.presentation_audit import _read_manifest, audit_presentation_directory

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_fixed_presentation_configuration_is_complete() -> None:
    spec = load_presentation_spec(PROJECT_ROOT / "configs" / "presentation.json")
    assert spec.resolution == 768
    assert spec.samples == 64
    assert spec.turntable_frames == 72
    assert spec.turntable_fps == 24
    assert tuple(light.name for light in spec.lights) == (
        "GVLS_Presentation_Key",
        "GVLS_Presentation_Fill",
        "GVLS_Presentation_Rim",
    )
    assert spec.minimum_mean_linear_luminance < spec.maximum_mean_linear_luminance


def test_presentation_configuration_rejects_unknown_fields(tmp_path: Path) -> None:
    source = json.loads(
        (PROJECT_ROOT / "configs" / "presentation.json").read_text(encoding="utf-8")
    )
    source["camera"]["unreviewed_autofocus"] = True
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ContractError, match="camera fields"):
        load_presentation_spec(path)


def test_presentation_configuration_rejects_reordered_rig(tmp_path: Path) -> None:
    source = json.loads(
        (PROJECT_ROOT / "configs" / "presentation.json").read_text(encoding="utf-8")
    )
    source["lights"].reverse()
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ContractError, match="names or order"):
        load_presentation_spec(path)


def test_presentation_manifest_rejects_unknown_fields(tmp_path: Path) -> None:
    source = {
        "asset_path": "asset.glb",
        "asset_sha256": "a" * 64,
        "blender_version": "4.1.0",
        "camera": {},
        "config_path": "presentation.json",
        "config_sha256": "b" * 64,
        "failed_checks": [],
        "hero_luminance": {
            "mean": 0.1,
            "p05": 0.01,
            "p50": 0.1,
            "p95": 0.3,
            "span_p95_p05": 0.29,
        },
        "light_count": 3,
        "mesh": {},
        "mode": "complete",
        "output_hashes": {
            "hero_png": "c" * 64,
            "presentation_blend": "d" * 64,
            "turntable_mp4": "e" * 64,
        },
        "output_paths": {
            "hero_png": "hero.png",
            "presentation_blend": "presentation.blend",
            "turntable_mp4": "turntable.mp4",
        },
        "release_ready": True,
        "render": {
            "codec": "H264",
            "container": "MPEG4",
            "engine": "BLENDER_EEVEE",
            "fps": 24,
            "frames": 72,
            "resolution": 768,
            "samples": 64,
        },
        "schema_version": 1,
        "unreviewed_post_effect": True,
    }
    path = tmp_path / "presentation_manifest.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ContractError, match="manifest fields"):
        _read_manifest(path)

    source.pop("unreviewed_post_effect")
    source["schema_version"] = 3
    path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ContractError, match="schema_version"):
        _read_manifest(path)


def test_presentation_audit_rejects_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="directory does not exist"):
        audit_presentation_directory(tmp_path / "missing")
