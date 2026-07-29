from __future__ import annotations

import re
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List


URL_RE = re.compile(r"https?://[^\s)'\"<>]+")
TEXT_EXTS = {".md", ".txt", ".rst", ".py", ".yaml", ".yml", ".json", ".sh", ".cfg"}
CHECKPOINT_TOKENS = ["checkpoint", "pretrain", "pre-trained", "weights", ".pth", ".pt", ".ckpt", "model"]
DATA_TOKENS = ["3dmatch", "dataset", "data", "overlap", "patch", "label"]


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def iter_text_files(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    return (
        p for p in root.rglob("*")
        if p.is_file() and (p.suffix.lower() in TEXT_EXTS or p.name.lower().startswith("readme"))
    )


def discover_links(root: str, baseline: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    r = Path(root)
    for path in iter_text_files(r):
        rel = str(path).replace("\\", "/")
        for line_no, line in enumerate(read_text(path).splitlines(), 1):
            lower = line.lower()
            links = URL_RE.findall(line)
            interesting = any(tok in lower for tok in CHECKPOINT_TOKENS + DATA_TOKENS + ["eval", "benchmark"])
            if not links and not interesting:
                continue
            if not links:
                links = [""]
            for url in links:
                kind = classify_candidate(line, url)
                if kind == "ignore":
                    continue
                rows.append({
                    "baseline": baseline,
                    "source_file": rel,
                    "line": line_no,
                    "url": url,
                    "kind": kind,
                    "context": line.strip()[:500],
                    "expected_size_bytes": "",
                    "downloaded": False,
                    "local_path": "",
                    "status": "FOUND_REFERENCE",
                })
    return rows


def classify_candidate(line: str, url: str) -> str:
    low = f"{line} {url}".lower()
    if any(tok in low for tok in [".pth", ".pt", ".ckpt", "checkpoint", "pretrain", "pre-trained", "weights"]):
        return "checkpoint"
    if any(tok in low for tok in ["overlap", "label", "pir", "patch"]):
        return "pir_or_overlap_label"
    if any(tok in low for tok in ["dataset", "3dmatch", "data"]):
        return "data_instruction"
    if any(tok in low for tok in ["eval", "benchmark", "test.py"]):
        return "eval_reference"
    return "ignore"


def local_checkpoints(root: str) -> List[str]:
    r = Path(root)
    if not r.exists():
        return []
    hits = []
    for pat in ("*.pth", "*.pt", "*.ckpt", "*.pth.tar"):
        hits.extend(str(p).replace("\\", "/") for p in r.rglob(pat))
    return hits


def try_head_size(url: str) -> int | None:
    if not url:
        return None
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "GMTracker-Stage20"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            size = resp.headers.get("Content-Length")
            return int(size) if size else None
    except Exception:
        return None


def maybe_download_checkpoint(row: Dict[str, object], dest_dir: Path, max_bytes: int) -> Dict[str, object]:
    url = str(row.get("url", ""))
    if not url or str(row.get("kind")) != "checkpoint":
        return row
    if "drive.google.com" in url or "dropbox.com" in url:
        row["status"] = "BLOCKED_NON_DIRECT_DOWNLOAD_LINK"
        return row
    size = try_head_size(url)
    row["expected_size_bytes"] = "" if size is None else size
    if size is not None and size > max_bytes:
        row["status"] = "BLOCKED_CHECKPOINT_SIZE_APPROVAL_REQUIRED"
        return row
    filename = url.rstrip("/").split("/")[-1] or "checkpoint.bin"
    if not any(filename.lower().endswith(ext) for ext in [".pth", ".pt", ".ckpt", ".tar"]):
        row["status"] = "BLOCKED_URL_NOT_CHECKPOINT_FILE"
        return row
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        row["downloaded"] = False
        row["local_path"] = str(dest).replace("\\", "/")
        row["status"] = "ALREADY_PRESENT"
        return row
    try:
        urllib.request.urlretrieve(url, dest)
        row["downloaded"] = True
        row["local_path"] = str(dest).replace("\\", "/")
        row["status"] = "DOWNLOADED"
    except Exception as exc:
        row["status"] = f"DOWNLOAD_FAILED:{type(exc).__name__}:{str(exc)[:160]}"
    return row

