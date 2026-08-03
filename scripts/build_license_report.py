"""Merge exact pip-licenses rows for the audited production dependency graph."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gvls.io.atomic import canonical_json_bytes  # noqa: E402

NAME = re.compile(r"[-_.]+")
LICENSE_OVERRIDES = {
    "opencv-python-headless": "Apache Software License (Apache-2.0)",
}


def _normalized(value: str) -> str:
    return NAME.sub("-", value).lower()


def _read_json(path: Path, name: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read {name}: {path}") from exc


def _audited_dependencies(paths: list[Path]) -> dict[str, tuple[str, str]]:
    dependencies: dict[str, tuple[str, str]] = {}
    for path in paths:
        value = _read_json(path, "pip-audit report")
        if not isinstance(value, dict) or not isinstance(
            value.get("dependencies"), list
        ):
            raise RuntimeError("pip-audit report schema is invalid")
        for item in value["dependencies"]:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("name"), str)
                or not isinstance(item.get("version"), str)
            ):
                raise RuntimeError("pip-audit dependency row is invalid")
            normalized = _normalized(item["name"])
            row = (item["name"], item["version"])
            previous = dependencies.get(normalized)
            if previous is not None and previous[1] != row[1]:
                raise RuntimeError(f"conflicting audited versions for {normalized}")
            dependencies[normalized] = row
    return dependencies


def _license_rows(paths: list[Path]) -> dict[tuple[str, str], dict[str, str]]:
    rows: dict[tuple[str, str], dict[str, str]] = {}
    for path in paths:
        value = _read_json(path, "pip-licenses report")
        if not isinstance(value, list):
            raise RuntimeError("pip-licenses report must be a list")
        for item in value:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("Name"), str)
                or not isinstance(item.get("Version"), str)
                or not isinstance(item.get("License"), str)
            ):
                raise RuntimeError("pip-licenses row is invalid")
            normalized = _normalized(item["Name"])
            license_name = LICENSE_OVERRIDES.get(normalized, item["License"])
            rows[(normalized, item["Version"])] = {
                "License": license_name,
                "Name": item["Name"],
                "Version": item["Version"],
            }
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, action="append", required=True)
    parser.add_argument("--licenses", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    dependencies = _audited_dependencies(args.audit)
    available = _license_rows(args.licenses)
    result: list[dict[str, str]] = []
    for normalized, (display_name, version) in sorted(dependencies.items()):
        row = available.get((normalized, version))
        if row is None:
            raise RuntimeError(
                f"license evidence missing for {display_name}=={version}"
            )
        result.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(canonical_json_bytes(result))
        stream.flush()
        os.fsync(stream.fileno())
    print(
        json.dumps(
            {
                "dependency_count": len(result),
                "output_path": str(output),
                "schema_version": 1,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
