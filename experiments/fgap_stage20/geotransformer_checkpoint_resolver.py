from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Dict, List


GITHUB_RELEASES_API = "https://api.github.com/repos/qinzheng93/GeoTransformer/releases"
TARGET_NAMES = ["geotransformer-3dmatch.pth.tar"]


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "GMTracker-Stage20B"})
    with urllib.request.urlopen(req, timeout=40) as resp:
        return json.loads(resp.read().decode("utf-8"))


def resolve_geotransformer_checkpoint(repo_root: str, max_bytes: int, output_dir: str) -> Dict[str, object]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    expected_path = Path(repo_root) / "weights" / "geotransformer-3dmatch.pth.tar"
    alt_external = Path("external") / "threedmatch_baselines" / "checkpoints" / "geotransformer" / "geotransformer-3dmatch.pth.tar"
    for path in [expected_path, alt_external]:
        if path.exists() and path.stat().st_size > 0:
            return {
                "checkpoint_found": True,
                "checkpoint_downloaded": False,
                "checkpoint_path": str(path).replace("\\", "/"),
                "checkpoint_url": "",
                "checkpoint_size_bytes": path.stat().st_size,
                "status": "ALREADY_PRESENT",
                "release_page_url": "https://github.com/qinzheng93/GeoTransformer/releases",
            }

    log_lines: List[str] = []
    try:
        releases = fetch_json(GITHUB_RELEASES_API)
    except Exception as exc:
        log_lines.append(f"GitHub release API failed: {type(exc).__name__}: {exc}")
        (out / "geotransformer_checkpoint_download_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
        return {
            "checkpoint_found": False,
            "checkpoint_downloaded": False,
            "checkpoint_path": "",
            "checkpoint_url": "",
            "checkpoint_size_bytes": "",
            "status": "BLOCKED_CHECKPOINT_DIRECT_URL_UNRESOLVED",
            "release_page_url": "https://github.com/qinzheng93/GeoTransformer/releases",
        }

    candidates = []
    for release in releases:
        for asset in release.get("assets", []):
            name = asset.get("name", "")
            if any(target.lower() == name.lower() for target in TARGET_NAMES):
                candidates.append(asset)
    if not candidates:
        log_lines.append("No geotransformer-3dmatch.pth.tar asset found in GitHub releases API.")
        (out / "geotransformer_checkpoint_download_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
        return {
            "checkpoint_found": False,
            "checkpoint_downloaded": False,
            "checkpoint_path": "",
            "checkpoint_url": "",
            "checkpoint_size_bytes": "",
            "status": "BLOCKED_CHECKPOINT_DIRECT_URL_UNRESOLVED",
            "release_page_url": "https://github.com/qinzheng93/GeoTransformer/releases",
        }

    asset = candidates[0]
    size = int(asset.get("size") or 0)
    url = asset.get("browser_download_url", "")
    if size > max_bytes:
        log_lines.append(f"Asset size {size} exceeds max allowed {max_bytes}.")
        (out / "geotransformer_checkpoint_download_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
        return {
            "checkpoint_found": False,
            "checkpoint_downloaded": False,
            "checkpoint_path": "",
            "checkpoint_url": url,
            "checkpoint_size_bytes": size,
            "status": "BLOCKED_CHECKPOINT_SIZE_APPROVAL_REQUIRED",
            "release_page_url": "https://github.com/qinzheng93/GeoTransformer/releases",
        }

    dest_dir = Path("external") / "threedmatch_baselines" / "checkpoints" / "geotransformer"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / asset.get("name", "geotransformer-3dmatch.pth.tar")
    try:
        log_lines.append(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    except Exception as exc:
        log_lines.append(f"Download failed: {type(exc).__name__}: {exc}")
        (out / "geotransformer_checkpoint_download_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
        return {
            "checkpoint_found": False,
            "checkpoint_downloaded": False,
            "checkpoint_path": "",
            "checkpoint_url": url,
            "checkpoint_size_bytes": size,
            "status": f"DOWNLOAD_FAILED:{type(exc).__name__}",
            "release_page_url": "https://github.com/qinzheng93/GeoTransformer/releases",
        }
    log_lines.append(f"Downloaded size: {dest.stat().st_size}")
    (out / "geotransformer_checkpoint_download_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    return {
        "checkpoint_found": True,
        "checkpoint_downloaded": True,
        "checkpoint_path": str(dest).replace("\\", "/"),
        "checkpoint_url": url,
        "checkpoint_size_bytes": dest.stat().st_size,
        "status": "DOWNLOADED",
        "release_page_url": "https://github.com/qinzheng93/GeoTransformer/releases",
    }

