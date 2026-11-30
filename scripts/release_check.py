"""Validate immutable release evidence without creating a release archive."""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.atomic import (  # noqa: E402
    canonical_json_bytes,
    sha256_file,
    write_bytes_fsync,
)
from gvls.io.final_test_report import validate_final_test_report  # noqa: E402
from gvls.io.release_archive import (  # noqa: E402
    source_tree_entries,
    tree_sha256,
)
from gvls.io.release_lineage import validate_release_lineage_report  # noqa: E402
from gvls.io.scene_disposition import (  # noqa: E402
    validate_remaining_scene_disposition,
)

SOLE_ACCEPTED_VULNERABILITY = "CVE-2025-32434"
SCAN_ROOTS = ("src", "scripts", "demo", "tests")
BANNED_IMPORTS = frozenset(
    {"pickle", "_pickle", "cloudpickle", "dill", "joblib", "torch.package"}
)
BANNED_CALLS = frozenset({"eval", "exec", "compile", "__import__"})
BANNED_TORCH_CALLS = frozenset({"torch.load", "torch.save"})
ALLOWED_LICENSE_MARKERS = (
    "mit",
    "bsd",
    "apache",
    "python software foundation",
    "python-2.0",
    "psf",
    "historical permission notice",
    "hpnd",
    "isc",
    "mozilla public license",
    "mpl",
)
FORBIDDEN_LICENSE_MARKERS = ("agpl", "lgpl", "gpl", "sspl", "unknown")
UNSAFE_TENSOR_SUFFIXES = tuple(
    f".{extension}" for extension in ("pt", "pth")
)


def _attribute_name(node: ast.expr) -> str | None:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        return ".".join(reversed(parts))
    return None


def _scan_source_file(path: Path) -> tuple[str, ...]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeError, SyntaxError) as exc:
        raise RuntimeError(f"cannot parse source file: {path}") from exc
    findings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in BANNED_IMPORTS:
                    findings.append(f"{path}:{node.lineno}:import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module in BANNED_IMPORTS or any(
                module.startswith(f"{name}.") for name in BANNED_IMPORTS
            ):
                findings.append(f"{path}:{node.lineno}:from {module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                findings.append(f"{path}:{node.lineno}:call {node.func.id}")
            attribute = _attribute_name(node.func)
            if attribute in BANNED_TORCH_CALLS or (
                attribute is not None and attribute.startswith("torch.package.")
            ):
                findings.append(f"{path}:{node.lineno}:call {attribute}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            lowered = node.value.lower()
            if lowered.endswith(UNSAFE_TENSOR_SUFFIXES):
                findings.append(f"{path}:{node.lineno}:unsafe tensor suffix")
    return tuple(findings)


def _source_findings() -> tuple[str, ...]:
    findings: list[str] = []
    for root_name in SCAN_ROOTS:
        root = PROJECT_ROOT / root_name
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" not in path.parts:
                findings.extend(_scan_source_file(path))
    return tuple(findings)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read valid JSON evidence: {path}") from exc


def _audit_vulnerability_ids(path: Path) -> tuple[frozenset[str], ...]:
    value = _read_json(path)
    if not isinstance(value, dict) or not isinstance(
        value.get("dependencies"), list
    ):
        raise RuntimeError(f"pip-audit JSON schema is invalid: {path}")
    records: list[frozenset[str]] = []
    for dependency in value["dependencies"]:
        if not isinstance(dependency, dict) or not isinstance(
            dependency.get("vulns"), list
        ):
            raise RuntimeError(f"pip-audit dependency schema is invalid: {path}")
        for vulnerability in dependency["vulns"]:
            if (
                not isinstance(vulnerability, dict)
                or not isinstance(vulnerability.get("id"), str)
                or not isinstance(vulnerability.get("aliases", []), list)
                or any(
                    not isinstance(alias, str)
                    for alias in vulnerability.get("aliases", [])
                )
            ):
                raise RuntimeError(
                    f"pip-audit vulnerability schema is invalid: {path}"
                )
            records.append(
                frozenset(
                    {
                        vulnerability["id"],
                        *vulnerability.get("aliases", []),
                    }
                )
            )
    return tuple(records)


def _audit_packages(path: Path) -> dict[str, str]:
    value = _read_json(path)
    if not isinstance(value, dict) or not isinstance(
        value.get("dependencies"), list
    ):
        raise RuntimeError(f"pip-audit JSON schema is invalid: {path}")
    packages: dict[str, str] = {}
    for dependency in value["dependencies"]:
        if (
            not isinstance(dependency, dict)
            or not isinstance(dependency.get("name"), str)
            or not isinstance(dependency.get("version"), str)
        ):
            raise RuntimeError("pip-audit dependency row is invalid")
        name = dependency["name"].lower().replace("_", "-")
        previous = packages.get(name)
        if previous is not None and previous != dependency["version"]:
            raise RuntimeError(f"conflicting audited versions for {name}")
        packages[name] = dependency["version"]
    return packages


def _validate_audits(
    runtime_path: Path,
    torch_runtime_path: Path,
    torch_path: Path,
    accepted: str,
) -> None:
    runtime_records = _audit_vulnerability_ids(runtime_path)
    if runtime_records:
        raise RuntimeError("runtime dependency audit contains a vulnerability")
    torch_runtime_records = _audit_vulnerability_ids(torch_runtime_path)
    if torch_runtime_records:
        raise RuntimeError(
            "torch runtime dependency audit contains a vulnerability"
        )
    torch_records = _audit_vulnerability_ids(torch_path)
    if not torch_records:
        raise RuntimeError(
            "torch audit did not report the known accepted vulnerability"
        )
    for identifiers in torch_records:
        if accepted not in identifiers:
            raise RuntimeError(
                "torch audit contains a vulnerability outside the sole "
                "accepted exception"
            )
    if not any(accepted in identifiers for identifiers in torch_records):
        raise RuntimeError("accepted vulnerability is absent from the torch audit")


def _validate_licenses(path: Path, audit_paths: tuple[Path, ...]) -> None:
    value = _read_json(path)
    if not isinstance(value, list) or not value:
        raise RuntimeError("license report must be a non-empty JSON array")
    observed: dict[str, str] = {}
    for row in value:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("Name"), str)
            or not isinstance(row.get("Version"), str)
            or not isinstance(row.get("License"), str)
        ):
            raise RuntimeError("license report row does not match pip-licenses JSON")
        name = row["Name"].lower().replace("_", "-")
        license_name = row["License"].lower()
        if name in observed:
            raise RuntimeError(f"duplicate license row for {name}")
        observed[name] = row["Version"]
        if any(marker in license_name for marker in FORBIDDEN_LICENSE_MARKERS):
            raise RuntimeError(
                f"forbidden or unknown license for {name}: {row['License']}"
            )
        if not any(marker in license_name for marker in ALLOWED_LICENSE_MARKERS):
            raise RuntimeError(f"unapproved license for {name}: {row['License']}")
    expected: dict[str, str] = {}
    for audit_path in audit_paths:
        for name, version in _audit_packages(audit_path).items():
            previous = expected.get(name)
            if previous is not None and previous != version:
                raise RuntimeError(f"conflicting expected versions for {name}")
            expected[name] = version
    missing = sorted(set(expected) - set(observed))
    if missing:
        raise RuntimeError(f"license report omits audited packages: {missing}")
    extras = sorted(set(observed) - set(expected))
    if extras:
        raise RuntimeError(f"license report contains unaudited packages: {extras}")
    mismatched = sorted(
        name for name, version in expected.items() if observed[name] != version
    )
    if mismatched:
        raise RuntimeError(f"license report versions changed: {mismatched}")


def _validate_environment(path: Path) -> dict[str, Any]:
    value = _read_json(path)
    if not isinstance(value, dict) or value.get("schema_version") != 2:
        raise RuntimeError("environment evidence schema is incompatible")
    hashes = value.get("requirement_sha256")
    if not isinstance(hashes, dict):
        raise RuntimeError("environment evidence lacks requirement hashes")
    for name in (
        "requirements.txt",
        "requirements-dev.txt",
        "requirements-demo.txt",
        "requirements-torch-cu124.txt",
        "requirements-torch-runtime.txt",
    ):
        if hashes.get(name) != sha256_file(PROJECT_ROOT / name):
            raise RuntimeError(f"environment evidence is stale for {name}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--accepted-vulnerability", required=True)
    parser.add_argument(
        "--environment",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "environment.json",
    )
    parser.add_argument(
        "--runtime-audit",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "audit-runtime.json",
    )
    parser.add_argument(
        "--torch-audit",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "audit-torch.json",
    )
    parser.add_argument(
        "--torch-runtime-audit",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "audit-torch-runtime.json",
    )
    parser.add_argument(
        "--licenses",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "licenses.json",
    )
    parser.add_argument(
        "--lineage",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "release_lineage.json",
    )
    parser.add_argument("--final-test", type=Path, required=True)
    parser.add_argument("--scene-disposition", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.accepted_vulnerability != SOLE_ACCEPTED_VULNERABILITY:
        raise RuntimeError(
            f"the sole accepted vulnerability is {SOLE_ACCEPTED_VULNERABILITY}"
        )
    findings = _source_findings()
    if findings:
        raise RuntimeError(f"unsafe serialization or dynamic execution: {findings}")
    lineage = validate_release_lineage_report(args.lineage)
    final_test = validate_final_test_report(args.final_test, args.lineage)
    disposition = validate_remaining_scene_disposition(args.scene_disposition)
    if (
        disposition["disposition_complete"] is not True
        or disposition["passed_scene_count"] != 3
        or disposition["retained_scene_count"] != 4
    ):
        raise RuntimeError("remaining-scene disposition is incomplete")
    environment = _validate_environment(args.environment)
    _validate_audits(
        args.runtime_audit,
        args.torch_runtime_audit,
        args.torch_audit,
        args.accepted_vulnerability,
    )
    _validate_licenses(
        args.licenses,
        (args.runtime_audit, args.torch_runtime_audit, args.torch_audit),
    )
    entries = source_tree_entries(PROJECT_ROOT)
    report = {
        "accepted_vulnerability": args.accepted_vulnerability,
        "environment_sha256": sha256_file(args.environment),
        "final_test_report_sha256": final_test["report_sha256"],
        "license_report_sha256": sha256_file(args.licenses),
        "multiscene_passed_count": disposition["passed_scene_count"],
        "multiscene_retained_count": disposition["retained_scene_count"],
        "release_lineage_sha256": lineage["report_sha256"],
        "release_archive_created": False,
        "release_ready": True,
        "remaining_scene_disposition_sha256": disposition["report_sha256"],
        "runtime_audit_sha256": sha256_file(args.runtime_audit),
        "schema_version": 2,
        "source_file_count": len(entries),
        "source_tree_sha256": tree_sha256(entries),
        "torch_audit_sha256": sha256_file(args.torch_audit),
        "torch_runtime_audit_sha256": sha256_file(args.torch_runtime_audit),
        "verified_cuda_device": environment["cuda"]["device_name"],
    }
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    write_bytes_fsync(temporary, canonical_json_bytes(report))
    os.replace(temporary, output_path)
    print(
        json.dumps(
            {**report, "report_path": str(output_path.resolve())},
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
