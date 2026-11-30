"""Deterministic, self-describing release archive creation and validation."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, IO, TypedDict

from gvls.errors import ContractError
from gvls.io.atomic import canonical_json_bytes, sha256_file

ARCHIVE_SCHEMA_VERSION = 1
FIXED_TIMESTAMP = (2026, 8, 3, 0, 0, 0)
MANIFEST_NAME = "RELEASE_MANIFEST.json"
SOURCE_ROOTS = ("src", "scripts", "demo", "tests", "configs")
SOURCE_FILES = (
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements-demo.txt",
    "requirements-torch-cu124.txt",
    "requirements-torch-runtime.txt",
    "security_audit.md",
    "dev_log.md",
    "项目总体解决方案.md",
    "二次开发_四场景方法重构说明.md",
)
SPEC_KEYS = frozenset(
    {
        "archive_root",
        "release_evidence",
        "release_gate",
        "release_payload",
        "schema_version",
    }
)
MAX_MEMBER_COUNT = 512
MAX_MEMBER_SIZE = 256 * 1024**2
MAX_TOTAL_SIZE = 1024**3


class ArchiveEntry(TypedDict):
    archive_path: str
    role: str
    sha256: str
    size: int
    source_path: str


def _canonical_object(path: Path, name: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read {name}") from exc
    if not isinstance(value, dict) or raw != canonical_json_bytes(value):
        raise ContractError(f"{name} must be a canonical JSON object")
    return value


def _relative_file(root: Path, value: object, name: str) -> tuple[str, Path]:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{name} must be a non-empty relative path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ContractError(f"{name} escapes the project root")
    resolved = (root / relative).resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ContractError(f"{name} is not a project file")
    return relative.as_posix(), resolved


def source_tree_entries(project_root: Path | str) -> list[dict[str, object]]:
    root = Path(project_root).resolve(strict=True)
    paths: list[Path] = []
    for root_name in SOURCE_ROOTS:
        source_root = (root / root_name).resolve(strict=True)
        paths.extend(
            path
            for path in source_root.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        )
    paths.extend((root / name).resolve(strict=True) for name in SOURCE_FILES)
    unique = sorted({path.resolve() for path in paths})
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": sha256_file(path),
            "size": path.stat().st_size,
        }
        for path in unique
    ]


def tree_sha256(entries: list[dict[str, object]]) -> str:
    return hashlib.sha256(canonical_json_bytes(entries)).hexdigest()


def _archive_entry(
    root_name: str,
    relative: str,
    path: Path,
    role: str,
) -> ArchiveEntry:
    return {
        "archive_path": f"{root_name}/{relative}",
        "role": role,
        "sha256": sha256_file(path),
        "size": path.stat().st_size,
        "source_path": relative,
    }


def build_archive_manifest(
    project_root: Path | str,
    spec_path: Path | str,
) -> tuple[dict[str, Any], dict[str, Path]]:
    root = Path(project_root).resolve(strict=True)
    spec_file = Path(spec_path).resolve(strict=True)
    if not spec_file.is_relative_to(root):
        raise ContractError("release archive spec is outside the project")
    spec = _canonical_object(spec_file, "release archive spec")
    if frozenset(spec) != SPEC_KEYS or spec.get("schema_version") != 1:
        raise ContractError("release archive spec schema changed")
    archive_root = spec.get("archive_root")
    if (
        not isinstance(archive_root, str)
        or not archive_root
        or PurePosixPath(archive_root).name != archive_root
    ):
        raise ContractError("archive_root must be one portable directory name")

    gate_relative, gate_path = _relative_file(
        root,
        spec.get("release_gate"),
        "release gate",
    )
    gate = _canonical_object(gate_path, "release gate")
    if (
        gate.get("schema_version") != 2
        or gate.get("release_ready") is not True
        or gate.get("release_archive_created") is not False
    ):
        raise ContractError("release gate is not ready for archive creation")

    source_entries = source_tree_entries(root)
    source_hash = tree_sha256(source_entries)
    if gate.get("source_tree_sha256") != source_hash:
        raise ContractError("release gate does not bind the current source tree")

    paths: dict[str, Path] = {}
    entries: list[ArchiveEntry] = []
    for source in source_entries:
        relative = str(source["path"])
        path = (root / relative).resolve(strict=True)
        entry = _archive_entry(archive_root, relative, path, "source")
        entries.append(entry)
        paths[str(entry["archive_path"])] = path

    for key, role in (
        ("release_evidence", "evidence"),
        ("release_payload", "payload"),
    ):
        values = spec.get(key)
        if not isinstance(values, list) or not values:
            raise ContractError(f"{key} must be a non-empty list")
        for index, value in enumerate(values):
            relative, path = _relative_file(root, value, f"{key}[{index}]")
            entry = _archive_entry(archive_root, relative, path, role)
            archive_path = str(entry["archive_path"])
            if archive_path in paths:
                raise ContractError(f"duplicate release archive member: {relative}")
            entries.append(entry)
            paths[archive_path] = path

    gate_archive_path = f"{archive_root}/{gate_relative}"
    if gate_archive_path not in paths:
        raise ContractError("release gate must be listed as release evidence")
    entries.sort(key=lambda item: str(item["archive_path"]))
    total_size = sum(int(item["size"]) for item in entries)
    if len(entries) > MAX_MEMBER_COUNT or total_size > MAX_TOTAL_SIZE:
        raise ContractError("release archive exceeds its fixed size contract")
    if any(int(item["size"]) > MAX_MEMBER_SIZE for item in entries):
        raise ContractError("a release archive member exceeds 256 MiB")
    manifest = {
        "archive_root": archive_root,
        "entries": entries,
        "release_gate_archive_path": gate_archive_path,
        "release_gate_sha256": sha256_file(gate_path),
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "source_tree_sha256": source_hash,
        "spec_path": spec_file.relative_to(root).as_posix(),
        "spec_sha256": sha256_file(spec_file),
        "total_file_count": len(entries),
        "total_uncompressed_bytes": total_size,
    }
    return manifest, paths


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(filename=name, date_time=FIXED_TIMESTAMP)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    info.flag_bits |= 0x800
    return info


def _copy_to_zip(source: IO[bytes], target: IO[bytes]) -> None:
    while block := source.read(1024 * 1024):
        target.write(block)


def create_release_archive(
    output: Path | str,
    *,
    project_root: Path | str,
    spec: Path | str,
) -> Path:
    output_path = Path(output).resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    manifest, paths = build_archive_manifest(project_root, spec)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_name = f"{manifest['archive_root']}/{MANIFEST_NAME}"
    with zipfile.ZipFile(
        output_path,
        mode="x",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
        allowZip64=True,
    ) as archive:
        archive.writestr(
            _zip_info(manifest_name),
            canonical_json_bytes(manifest),
            compresslevel=9,
        )
        for entry in manifest["entries"]:
            archive_path = str(entry["archive_path"])
            with paths[archive_path].open("rb") as source:
                with archive.open(
                    _zip_info(archive_path),
                    mode="w",
                    force_zip64=True,
                ) as target:
                    _copy_to_zip(source, target)
    return output_path


def _safe_member_name(name: str, archive_root: str) -> None:
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or ".." in path.parts
        or not path.parts
        or path.parts[0] != archive_root
        or "\\" in name
    ):
        raise ContractError(f"unsafe release archive member: {name}")


def _member_sha256(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> str:
    digest = hashlib.sha256()
    with archive.open(info, "r") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def validate_release_archive(path: Path | str) -> dict[str, Any]:
    archive_path = Path(path).resolve(strict=True)
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)) or not names:
                raise ContractError("release archive has duplicate or no members")
            manifest_names = [
                name for name in names if name.endswith(f"/{MANIFEST_NAME}")
            ]
            if len(manifest_names) != 1:
                raise ContractError("release archive has no unique manifest")
            manifest_name = manifest_names[0]
            archive_root = manifest_name.split("/", maxsplit=1)[0]
            for info in infos:
                _safe_member_name(info.filename, archive_root)
                if (
                    info.is_dir()
                    or info.date_time != FIXED_TIMESTAMP
                    or info.compress_type != zipfile.ZIP_DEFLATED
                    or (info.external_attr >> 16) != 0o100644
                    or info.file_size > MAX_MEMBER_SIZE
                ):
                    raise ContractError("release archive member metadata changed")
            if archive.testzip() is not None:
                raise ContractError("release archive CRC validation failed")
            raw_manifest = archive.read(manifest_name)
            manifest_value = json.loads(raw_manifest.decode("utf-8"))
            if (
                not isinstance(manifest_value, dict)
                or raw_manifest != canonical_json_bytes(manifest_value)
                or manifest_value.get("schema_version") != ARCHIVE_SCHEMA_VERSION
                or manifest_value.get("archive_root") != archive_root
            ):
                raise ContractError("release archive manifest is invalid")
            entries = manifest_value.get("entries")
            if not isinstance(entries, list):
                raise ContractError("release archive entries are invalid")
            expected_names = {manifest_name}
            total_size = 0
            for entry in entries:
                if not isinstance(entry, dict):
                    raise ContractError("release archive entry must be an object")
                name = entry.get("archive_path")
                if not isinstance(name, str) or name in expected_names:
                    raise ContractError("release archive entry path is invalid")
                expected_names.add(name)
                info = archive.getinfo(name)
                if info.file_size != entry.get("size"):
                    raise ContractError("release archive member size changed")
                if _member_sha256(archive, info) != entry.get("sha256"):
                    raise ContractError("release archive member hash changed")
                total_size += info.file_size
            if set(names) != expected_names:
                raise ContractError("release archive contains an unmanifested member")
            if (
                len(entries) != manifest_value.get("total_file_count")
                or total_size != manifest_value.get("total_uncompressed_bytes")
                or total_size > MAX_TOTAL_SIZE
            ):
                raise ContractError("release archive aggregate changed")
            gate_name = manifest_value.get("release_gate_archive_path")
            if not isinstance(gate_name, str) or gate_name not in expected_names:
                raise ContractError("release archive gate path is invalid")
            gate_raw = archive.read(gate_name)
            gate = json.loads(gate_raw.decode("utf-8"))
            if (
                not isinstance(gate, dict)
                or gate_raw != canonical_json_bytes(gate)
                or gate.get("release_ready") is not True
                or gate.get("release_archive_created") is not False
                or gate.get("source_tree_sha256")
                != manifest_value.get("source_tree_sha256")
            ):
                raise ContractError("archived release gate is invalid")
    except (OSError, KeyError, UnicodeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        raise ContractError("cannot validate release archive") from exc
    return {
        "archive_path": str(archive_path),
        "archive_sha256": sha256_file(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "member_count": len(infos),
        "release_gate_sha256": manifest_value["release_gate_sha256"],
        "release_ready": True,
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "source_tree_sha256": manifest_value["source_tree_sha256"],
        "total_uncompressed_bytes": manifest_value["total_uncompressed_bytes"],
    }
