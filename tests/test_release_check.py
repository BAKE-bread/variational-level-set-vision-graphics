from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.release_check import (
    SOLE_ACCEPTED_VULNERABILITY,
    _audit_vulnerability_ids,
    _scan_source_file,
    _validate_audits,
)


def _write_audit(path: Path, vulns: list[dict[str, object]]) -> None:
    path.write_text(
        json.dumps(
            {
                "dependencies": [
                    {
                        "name": "torch",
                        "version": "2.5.1",
                        "vulns": vulns,
                    }
                ],
                "fixes": [],
            }
        ),
        encoding="utf-8",
    )


def test_source_scan_rejects_torch_load_and_dynamic_execution(
    tmp_path: Path,
) -> None:
    source = tmp_path / "unsafe.py"
    source.write_text(
        "import torch\nvalue = torch.load('x.safetensors')\neval('1 + 1')\n",
        encoding="utf-8",
    )
    findings = _scan_source_file(source)
    assert any("torch.load" in finding for finding in findings)
    assert any("eval" in finding for finding in findings)


def test_source_scan_accepts_safetensors_and_model_eval(tmp_path: Path) -> None:
    source = tmp_path / "safe.py"
    source.write_text(
        "from safetensors.torch import load_file\nmodel.eval()\n",
        encoding="utf-8",
    )
    assert _scan_source_file(source) == ()


def test_audit_alias_accepts_only_the_named_exception(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime.json"
    torch_runtime = tmp_path / "torch_runtime.json"
    torch_audit = tmp_path / "torch.json"
    _write_audit(runtime, [])
    _write_audit(torch_runtime, [])
    _write_audit(
        torch_audit,
        [
            {
                "id": "GHSA-53q9-r3pm-6pq6",
                "aliases": [SOLE_ACCEPTED_VULNERABILITY],
                "fix_versions": ["2.6.0"],
            }
        ],
    )
    _validate_audits(
        runtime,
        torch_runtime,
        torch_audit,
        SOLE_ACCEPTED_VULNERABILITY,
    )
    records = _audit_vulnerability_ids(torch_audit)
    assert records == (
        frozenset({"GHSA-53q9-r3pm-6pq6", SOLE_ACCEPTED_VULNERABILITY}),
    )


def test_audit_rejects_a_second_vulnerability(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime.json"
    torch_runtime = tmp_path / "torch_runtime.json"
    torch_audit = tmp_path / "torch.json"
    _write_audit(runtime, [])
    _write_audit(torch_runtime, [])
    _write_audit(
        torch_audit,
        [
            {
                "id": "GHSA-53q9-r3pm-6pq6",
                "aliases": [SOLE_ACCEPTED_VULNERABILITY],
            },
            {
                "id": "CVE-2099-0001",
                "aliases": [],
            },
        ],
    )
    with pytest.raises(RuntimeError, match="outside"):
        _validate_audits(
            runtime,
            torch_runtime,
            torch_audit,
            SOLE_ACCEPTED_VULNERABILITY,
        )


def test_audit_rejects_torch_runtime_dependency_vulnerability(
    tmp_path: Path,
) -> None:
    runtime = tmp_path / "runtime.json"
    torch_runtime = tmp_path / "torch_runtime.json"
    torch_audit = tmp_path / "torch.json"
    _write_audit(runtime, [])
    _write_audit(
        torch_runtime,
        [{"id": "CVE-2099-0002", "aliases": []}],
    )
    _write_audit(
        torch_audit,
        [
            {
                "id": "GHSA-53q9-r3pm-6pq6",
                "aliases": [SOLE_ACCEPTED_VULNERABILITY],
            }
        ],
    )
    with pytest.raises(RuntimeError, match="torch runtime dependency"):
        _validate_audits(
            runtime,
            torch_runtime,
            torch_audit,
            SOLE_ACCEPTED_VULNERABILITY,
        )
