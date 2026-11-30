"""Download preprocessed real-world DTU MVS scans from Hugging Face."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "turandai/gaussian-surfels-dtu"
API_BASE = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main"
RAW_BASE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"


def _fetch_json(url: str) -> list[dict[str, object]]:
    req = urllib.request.Request(url, headers={"User-Agent": "gvls-next-downloader"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, list):
        raise RuntimeError(f"unexpected HuggingFace API response for {url}")
    return data


def _download_file(rel_path: str, dst: Path) -> str:
    if dst.is_file() and dst.stat().st_size > 0:
        return f"cached:{rel_path}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    url = f"{RAW_BASE}/{rel_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "gvls-next-downloader"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        tmp.write_bytes(resp.read())
    tmp.replace(dst)
    return f"ok:{rel_path}"


def download_scan(scan: str, out_root: Path, *, workers: int = 8) -> Path:
    scan_dir = out_root / scan
    files: list[tuple[str, Path]] = [(f"{scan}/cameras.npz", scan_dir / "cameras.npz")]
    for sub in ("image", "mask"):
        items = _fetch_json(f"{API_BASE}/{scan}/{sub}")
        for item in items:
            if item.get("type") == "file":
                rel = str(item["path"])
                name = Path(rel).name
                files.append((rel, scan_dir / sub / name))

    print(f"Downloading DTU '{scan}' ({len(files)} files) -> {scan_dir}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_download_file, rel, dst) for rel, dst in files]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
            done += 1
            if done % 25 == 0 or done == len(files):
                print(f"  [{scan}] {done}/{len(files)} files ready", flush=True)
    return scan_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download preprocessed real-world DTU MVS scans (images, masks, cameras.npz) from Hugging Face.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--scans",
        nargs="+",
        default=["scan65", "scan122"],
        help="DTU scan IDs to download (e.g. scan65, scan122)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "dtu",
        help="Local destination directory for DTU scans",
    )
    parser.add_argument("--workers", type=int, default=8, help="Concurrent download threads")
    args = parser.parse_args()

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    for scan in args.scans:
        download_scan(scan, out_root, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
