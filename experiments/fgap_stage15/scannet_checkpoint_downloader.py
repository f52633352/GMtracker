import csv
import os
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional


LOFTR_FOLDER_URL = "https://drive.google.com/drive/folders/1DOcOPZb3-5cWxLqn256AhwUVjBPifhuf?usp=sharing"
QUADTREE_RELEASE_API = "https://api.github.com/repos/Tangshitao/QuadTreeAttention/releases/tags/QuadTreeAttention_feature_match"


@dataclass
class CheckpointResult:
    baseline: str
    checkpoint_name: str
    source_url: str
    source_reference: str
    expected_size_bytes: object
    size_limit_bytes: int
    status: str
    downloaded: bool
    local_path: str
    notes: str

    def row(self) -> Dict[str, object]:
        return self.__dict__.copy()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    fields: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or ["empty"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _existing(path: str) -> Optional[int]:
    return os.path.getsize(path) if os.path.exists(path) else None


def _head_size(url: str, timeout: int = 30) -> Optional[int]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "stage15b-checkpoint-resolver"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            value = resp.headers.get("Content-Length")
            return int(value) if value else None
    except Exception:
        return None


def _download_url(url: str, output_path: str, timeout: int = 600) -> None:
    ensure_dir(os.path.dirname(output_path))
    req = urllib.request.Request(url, headers={"User-Agent": "stage15b-checkpoint-downloader"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(output_path, "wb") as f:
        shutil.copyfileobj(resp, f)


def _list_loftr_drive_folder() -> List[object]:
    try:
        import gdown  # type: ignore
    except Exception as exc:
        raise RuntimeError(f"gdown unavailable: {exc}") from exc
    return gdown.download_folder(url=LOFTR_FOLDER_URL, skip_download=True, quiet=True)


def _download_gdrive_file(file_id: str, output_path: str) -> None:
    import gdown  # type: ignore

    ensure_dir(os.path.dirname(output_path))
    result = gdown.download(id=file_id, output=output_path, quiet=False)
    if not result or not os.path.exists(output_path):
        raise RuntimeError("gdown did not produce the requested checkpoint file")


def resolve_download_loftr(scannet_baseline_root: str, size_limit_bytes: int, download: bool) -> CheckpointResult:
    out_dir = os.path.join(scannet_baseline_root, "checkpoints", "loftr")
    target = os.path.join(out_dir, "indoor_ds_new.ckpt")
    source_ref = "LoFTR README Google Drive folder, README line '4 pretrained models' and scripts expecting indoor checkpoints"
    existing_size = _existing(target)
    if existing_size:
        return CheckpointResult(
            "LoFTR",
            "indoor_ds_new.ckpt",
            LOFTR_FOLDER_URL,
            source_ref,
            existing_size,
            size_limit_bytes,
            "ALREADY_PRESENT",
            True,
            target,
            "Existing checkpoint found under external/scannet_baselines/checkpoints/loftr.",
        )

    try:
        files = _list_loftr_drive_folder()
    except Exception as exc:
        return CheckpointResult(
            "LoFTR",
            "indoor_ds_new.ckpt",
            LOFTR_FOLDER_URL,
            source_ref,
            "unknown",
            size_limit_bytes,
            "BLOCKED_CHECKPOINT_URL_NOT_FOUND",
            False,
            target,
            f"Could not list official Google Drive folder without downloading datasets: {exc}",
        )

    candidates = []
    for file_obj in files:
        path = getattr(file_obj, "path", "") or ""
        if path.replace("/", "\\").lower().endswith("weights\\indoor_ds_new.ckpt"):
            candidates.append(file_obj)
        elif path.replace("/", "\\").lower().endswith("weights\\indoor_ds.ckpt"):
            candidates.append(file_obj)

    if not candidates:
        listed = "; ".join(getattr(f, "path", "") for f in files)
        return CheckpointResult(
            "LoFTR",
            "indoor_ds_new.ckpt",
            LOFTR_FOLDER_URL,
            source_ref,
            "unknown",
            size_limit_bytes,
            "BLOCKED_CHECKPOINT_URL_NOT_FOUND",
            False,
            target,
            f"Official folder listed, but no indoor_ds/indoor_ds_new checkpoint candidate found. Listed: {listed}",
        )

    selected = candidates[0]
    file_id = getattr(selected, "id", "")
    file_path = getattr(selected, "path", "")
    if not download:
        return CheckpointResult(
            "LoFTR",
            os.path.basename(file_path),
            f"{LOFTR_FOLDER_URL}#{file_id}",
            source_ref,
            "unknown",
            size_limit_bytes,
            "RESOLVED_NOT_DOWNLOADED",
            False,
            target,
            "Checkpoint file ID resolved but download flag was not enabled.",
        )

    try:
        _download_gdrive_file(file_id, target)
    except Exception as exc:
        return CheckpointResult(
            "LoFTR",
            os.path.basename(file_path),
            f"{LOFTR_FOLDER_URL}#{file_id}",
            source_ref,
            "unknown",
            size_limit_bytes,
            "BLOCKED_DOWNLOAD_FAILED",
            False,
            target,
            str(exc),
        )

    size = _existing(target) or 0
    if size > size_limit_bytes:
        os.remove(target)
        return CheckpointResult(
            "LoFTR",
            os.path.basename(file_path),
            f"{LOFTR_FOLDER_URL}#{file_id}",
            source_ref,
            size,
            size_limit_bytes,
            "BLOCKED_CHECKPOINT_SIZE_APPROVAL_REQUIRED",
            False,
            target,
            "Downloaded file exceeded approved size limit and was removed.",
        )
    return CheckpointResult(
        "LoFTR",
        os.path.basename(file_path),
        f"{LOFTR_FOLDER_URL}#{file_id}",
        source_ref,
        size,
        size_limit_bytes,
        "DOWNLOADED",
        True,
        target,
        "Downloaded only the approved indoor checkpoint from the official LoFTR Google Drive folder.",
    )


def resolve_download_quadtree(scannet_baseline_root: str, size_limit_bytes: int, download: bool) -> CheckpointResult:
    out_dir = os.path.join(scannet_baseline_root, "checkpoints", "quadtree")
    target = os.path.join(out_dir, "indoor.ckpt")
    source_ref = "QuadTreeAttention FeatureMatching README GitHub release and scripts/reproduce_test/indoor_ds_quadtree.sh"
    existing_size = _existing(target)
    if existing_size:
        return CheckpointResult(
            "QuadTree/LoFTR",
            "indoor.ckpt",
            QUADTREE_RELEASE_API,
            source_ref,
            existing_size,
            size_limit_bytes,
            "ALREADY_PRESENT",
            True,
            target,
            "Existing checkpoint found under external/scannet_baselines/checkpoints/quadtree.",
        )

    try:
        import json

        with urllib.request.urlopen(QUADTREE_RELEASE_API, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return CheckpointResult(
            "QuadTree/LoFTR",
            "indoor.ckpt",
            QUADTREE_RELEASE_API,
            source_ref,
            "unknown",
            size_limit_bytes,
            "BLOCKED_CHECKPOINT_URL_NOT_FOUND",
            False,
            target,
            f"Could not read official GitHub release metadata: {exc}",
        )

    asset = None
    for candidate in data.get("assets", []):
        if candidate.get("name") == "indoor.ckpt":
            asset = candidate
            break
    if not asset:
        return CheckpointResult(
            "QuadTree/LoFTR",
            "indoor.ckpt",
            QUADTREE_RELEASE_API,
            source_ref,
            "unknown",
            size_limit_bytes,
            "BLOCKED_CHECKPOINT_URL_NOT_FOUND",
            False,
            target,
            "Official GitHub release did not expose indoor.ckpt.",
        )

    size = int(asset.get("size") or 0)
    url = asset.get("browser_download_url", "")
    if size > size_limit_bytes:
        return CheckpointResult(
            "QuadTree/LoFTR",
            "indoor.ckpt",
            url,
            source_ref,
            size,
            size_limit_bytes,
            "BLOCKED_CHECKPOINT_SIZE_APPROVAL_REQUIRED",
            False,
            target,
            "Release asset exceeds approved size limit.",
        )
    if not download:
        return CheckpointResult(
            "QuadTree/LoFTR",
            "indoor.ckpt",
            url,
            source_ref,
            size,
            size_limit_bytes,
            "RESOLVED_NOT_DOWNLOADED",
            False,
            target,
            "Checkpoint URL resolved but download flag was not enabled.",
        )
    try:
        _download_url(url, target)
    except Exception as exc:
        return CheckpointResult(
            "QuadTree/LoFTR",
            "indoor.ckpt",
            url,
            source_ref,
            size,
            size_limit_bytes,
            "BLOCKED_DOWNLOAD_FAILED",
            False,
            target,
            str(exc),
        )
    actual_size = _existing(target) or 0
    return CheckpointResult(
        "QuadTree/LoFTR",
        "indoor.ckpt",
        url,
        source_ref,
        actual_size,
        size_limit_bytes,
        "DOWNLOADED",
        True,
        target,
        "Downloaded official indoor.ckpt release asset.",
    )


def write_checkpoint_report(path: str, results: List[CheckpointResult]) -> None:
    lines = ["# Stage 15B Checkpoint Resolution", ""]
    for result in results:
        lines.extend(
            [
                f"## {result.baseline}",
                f"- checkpoint: `{result.checkpoint_name}`",
                f"- status: `{result.status}`",
                f"- downloaded: `{result.downloaded}`",
                f"- local_path: `{result.local_path}`",
                f"- source: {result.source_url}",
                f"- expected_size_bytes: `{result.expected_size_bytes}`",
                f"- notes: {result.notes}",
                "",
            ]
        )
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def resolve_and_download(scannet_baseline_root: str, output_dir: str, size_limit_gb: float, download: bool) -> List[CheckpointResult]:
    size_limit_bytes = int(size_limit_gb * 1024 * 1024 * 1024)
    results = [
        resolve_download_loftr(scannet_baseline_root, size_limit_bytes, download),
        resolve_download_quadtree(scannet_baseline_root, size_limit_bytes, download),
    ]
    stage_dir = os.path.join(output_dir, "stage15b_a_checkpoints")
    write_csv(os.path.join(stage_dir, "checkpoint_download_log.csv"), [r.row() for r in results])
    write_checkpoint_report(os.path.join(stage_dir, "checkpoint_resolution_report.md"), results)
    return results


def script_help(repo_path: str, script_rel: str) -> Dict[str, object]:
    script = os.path.join(repo_path, script_rel)
    if not os.path.exists(script):
        return {"script": script_rel, "help_status": "MISSING", "help_notes": "script missing"}
    try:
        proc = subprocess.run(
            ["python", script, "--help"],
            cwd=repo_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
        )
        return {
            "script": script_rel,
            "help_status": "PASS" if proc.returncode == 0 else "FAIL",
            "help_notes": (proc.stdout or proc.stderr).strip()[:500],
        }
    except Exception as exc:
        return {"script": script_rel, "help_status": "FAIL", "help_notes": str(exc)}
