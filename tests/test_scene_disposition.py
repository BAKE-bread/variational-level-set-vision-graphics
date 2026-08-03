from __future__ import annotations

import pytest

from gvls.errors import ContractError
from gvls.io import scene_disposition
from gvls.io.atomic import canonical_json_bytes
from gvls.io.scene_disposition import (
    validate_remaining_scene_disposition,
    write_remaining_scene_disposition,
)


def test_scene_disposition_is_immutable_and_recomputed(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    configs = workspace / "configs"
    artifacts.mkdir(parents=True)
    configs.mkdir()
    spec = configs / "spec.json"
    spec.write_bytes(canonical_json_bytes({"schema_version": 1}))
    payload = {
        "aggregate": {
            "disposition_complete": True,
            "geometry_acceptance_ready": False,
            "passed_scene_count": 3,
            "required_scene_count": 7,
            "retained_scene_count": 4,
            "retained_scenes": ["drums", "ficus", "mic", "ship"],
        },
        "schema_version": 1,
        "spec_path": "configs/spec.json",
    }
    monkeypatch.setattr(
        scene_disposition,
        "_build_payload",
        lambda *_args: payload,
    )
    output = artifacts / "disposition.json"
    write_remaining_scene_disposition(
        output,
        spec=spec,
        workspace_root=workspace,
    )
    audited = validate_remaining_scene_disposition(output)
    assert audited["disposition_complete"] is True
    assert audited["retained_scene_count"] == 4
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_remaining_scene_disposition(
            output,
            spec=spec,
            workspace_root=workspace,
        )
    output.write_bytes(canonical_json_bytes({**payload, "schema_version": 2}))
    with pytest.raises(ContractError, match="evidence changed"):
        validate_remaining_scene_disposition(output)
