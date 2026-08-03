"""Verify the fixed Python, package, CUDA, and RTX 4080 SUPER baseline."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required for environment verification") from exc

from gvls.io.atomic import canonical_json_bytes, sha256_file

LOCKED_REQUIREMENT = re.compile(r"^([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+!-]+)$")
REQUIREMENT_FILES = (
    "requirements.txt",
    "requirements-dev.txt",
    "requirements-demo.txt",
    "requirements-torch-cu124.txt",
    "requirements-torch-runtime.txt",
)
PYTHON_VERSION = (3, 12, 13)


def _versions_match(name: str, required: str, actual: str) -> bool:
    normalized_actual = actual.split("+", maxsplit=1)[0]
    if normalized_actual == required:
        return True
    return (
        name == "opencv-python-headless"
        and required == "4.13.0.92"
        and normalized_actual == "4.13.0"
    )


def _locked_packages() -> dict[str, str]:
    packages: dict[str, str] = {}
    for relative in REQUIREMENT_FILES:
        for raw_line in (PROJECT_ROOT / relative).read_text(
            encoding="utf-8"
        ).splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            match = LOCKED_REQUIREMENT.fullmatch(line)
            if match is None:
                raise RuntimeError(f"unlocked requirement in {relative}: {line}")
            name, version = match.groups()
            normalized = name.lower().replace("_", "-")
            previous = packages.get(normalized)
            if previous is not None and previous != version:
                raise RuntimeError(f"conflicting locked versions for {normalized}")
            packages[normalized] = version
    return dict(sorted(packages.items()))


def _installed_packages(expected: dict[str, str]) -> dict[str, str]:
    installed: dict[str, str] = {}
    for name, required_version in expected.items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError as exc:
            raise RuntimeError(
                f"required distribution is not installed: {name}"
            ) from exc
        if not _versions_match(name, required_version, actual):
            raise RuntimeError(
                f"{name} version mismatch: expected {required_version}, got {actual}"
            )
        installed[name] = actual
    return installed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    if sys.version_info[:3] != PYTHON_VERSION:
        raise RuntimeError(
            f"Python 3.12.13 is required, got {platform.python_version()}"
        )
    if platform.python_implementation() != "CPython":
        raise RuntimeError("CPython is the sole supported implementation")
    expected = _locked_packages()
    installed = _installed_packages(expected)
    if torch.__version__.split("+", maxsplit=1)[0] != "2.5.1":
        raise RuntimeError(f"torch runtime mismatch: {torch.__version__}")
    if torch.version.cuda != "12.4":
        raise RuntimeError(f"CUDA runtime 12.4 is required, got {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA must be available")
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    if name != "NVIDIA GeForce RTX 4080 SUPER":
        raise RuntimeError(f"unexpected CUDA device: {name}")
    properties = torch.cuda.get_device_properties(device)
    if int(properties.total_memory) < 15 * 1024**3:
        raise RuntimeError("CUDA device exposes less than 15 GiB memory")

    report = {
        "cuda": {
            "capability": list(torch.cuda.get_device_capability(device)),
            "device": str(device),
            "device_name": name,
            "runtime_version": torch.version.cuda,
            "total_memory_bytes": int(properties.total_memory),
        },
        "environment_kind": "isolated_overlay_on_shared_conda",
        "locked_packages": expected,
        "packages": installed,
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
        "requirement_sha256": {
            name: sha256_file(PROJECT_ROOT / name) for name in REQUIREMENT_FILES
        },
        "schema_version": 2,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as stream:
        stream.write(canonical_json_bytes(report))
        stream.flush()
        os.fsync(stream.fileno())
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
