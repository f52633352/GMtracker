from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys or ["empty"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def protected_diff_status(repo_root: Path) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo_root), text=True, capture_output=True, timeout=30)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def _find_dirs(repo_root: Path, names: List[str], max_hits: int = 20) -> List[str]:
    hits: List[str] = []
    skip = {".git", "__pycache__", ".mypy_cache", ".pytest_cache"}
    for root, dirs, _files in os_walk_limited(repo_root, skip):
        for d in dirs:
            if d.name.lower() in {n.lower() for n in names}:
                hits.append(str((root / d).relative_to(repo_root)))
                if len(hits) >= max_hits:
                    return hits
    return hits


def os_walk_limited(root: Path, skip: set):
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            entries = list(cur.iterdir())
        except OSError:
            continue
        dirs = [e for e in entries if e.is_dir() and e.name not in skip]
        files = [e for e in entries if e.is_file()]
        yield cur, dirs, files
        stack.extend(dirs)


def _find_hota_files(repo_root: Path, max_hits: int = 30) -> List[str]:
    hits: List[str] = []
    skip = {".git", "__pycache__", ".mypy_cache", ".pytest_cache"}
    for root, _dirs, files in os_walk_limited(repo_root, skip):
        for file in files:
            if "hota" in file.name.lower() or "trackeval" in file.name.lower():
                hits.append(str(file.relative_to(repo_root)))
                if len(hits) >= max_hits:
                    return hits
    return hits


def discover_tools(repo_root: Path, output_dir: Path) -> Dict[str, object]:
    stage = output_dir / "stage37d_a_tool_discovery"
    modules = ["trackeval", "motmetrics", "numpy", "pandas", "scipy"]
    import_rows = []
    for mod in modules:
        spec = importlib.util.find_spec(mod)
        import_rows.append({
            "module": mod,
            "importable": spec is not None,
            "origin": getattr(spec, "origin", "") if spec else "",
        })

    trackeval_dirs = _find_dirs(repo_root, ["TrackEval", "trackeval"])
    hota_files = _find_hota_files(repo_root)
    motmetrics_importable = any(r["module"] == "motmetrics" and r["importable"] for r in import_rows)
    trackeval_importable = any(r["module"] == "trackeval" and r["importable"] for r in import_rows)

    tool_rows = [
        {"tool": "TrackEval import", "available": trackeval_importable, "detail": "import trackeval"},
        {"tool": "TrackEval repo/directory", "available": bool(trackeval_dirs), "detail": " | ".join(trackeval_dirs)},
        {"tool": "local HOTA/TrackEval files", "available": bool(hota_files), "detail": " | ".join(hota_files[:10])},
        {"tool": "motmetrics", "available": motmetrics_importable, "detail": "MOTA/IDF1 available; HOTA not provided by standard motmetrics"},
    ]
    write_csv(stage / "tool_discovery.csv", tool_rows)
    write_csv(stage / "trackeval_import_check.csv", import_rows)
    write_text(
        stage / "tool_discovery_report.md",
        "# MOT Tool Discovery\n\n"
        f"- TrackEval importable: {trackeval_importable}\n"
        f"- TrackEval local dirs: {trackeval_dirs or 'none'}\n"
        f"- local HOTA/TrackEval files: {len(hota_files)}\n"
        f"- motmetrics importable: {motmetrics_importable}\n"
        "- no installation was attempted\n",
    )
    return {
        "trackeval_found": bool(trackeval_dirs),
        "trackeval_importable": trackeval_importable,
        "hota_files": hota_files,
        "motmetrics_importable": motmetrics_importable,
        "tool_rows": tool_rows,
        "import_rows": import_rows,
    }
