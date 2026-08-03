from __future__ import annotations

import pytest

from gvls.errors import ContractError
from gvls.io import multiscene_promotion
from gvls.io.multiscene_promotion import (
    validate_multiscene_promotion,
    write_multiscene_promotion,
)


def test_multiscene_promotion_is_hash_linked_and_refuses_overwrite(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    baseline.write_text("baseline\n", encoding="utf-8")
    candidate.write_text("candidate\n", encoding="utf-8")
    gates = {
        scene: {
            "failed_checks": [] if index < 3 else ["quality"],
            "geometry_acceptance_ready": index < 3,
        }
        for index, scene in enumerate(
            ("chair", "drums", "ficus", "hotdog", "materials", "mic", "ship")
        )
    }
    monkeypatch.setattr(
        multiscene_promotion,
        "_inputs",
        lambda *_args: ({"scene": "materials"}, gates),
    )
    output = tmp_path / "promotion.json"
    write_multiscene_promotion(
        output,
        baseline_report=baseline,
        candidate_report=candidate,
    )
    audited = validate_multiscene_promotion(output)
    assert audited["passed_scene_count"] == 3
    assert audited["promoted_scene"] == "materials"
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_multiscene_promotion(
            output,
            baseline_report=baseline,
            candidate_report=candidate,
        )
    candidate.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ContractError, match="input hash changed"):
        validate_multiscene_promotion(output)
