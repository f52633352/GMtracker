from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List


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


def try_import_trackeval(extra_paths: List[Path] | None = None) -> Dict[str, object]:
    for p in extra_paths or []:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    spec = importlib.util.find_spec("trackeval")
    return {"importable": spec is not None, "origin": getattr(spec, "origin", "") if spec else ""}


def install_or_clone(repo_root: Path, output_dir: Path, allow_attempt: bool) -> Dict[str, object]:
    stage = output_dir / "stage37f_a_tool"
    rows = []
    initial = try_import_trackeval()
    rows.append({"step": "initial_import", **initial, "returncode": 0, "detail": ""})
    if initial["importable"] or not allow_attempt:
        write_csv(stage / "trackeval_install_import_log.csv", rows)
        return {"ready": bool(initial["importable"]), "path": "", "rows": rows, "blocker": "" if initial["importable"] else "TRACK_EVAL_IMPORT_FAILED"}

    target = output_dir / "vendor" / "trackeval_pip"
    ensure_dir(target)
    pip_cmd = [sys.executable, "-m", "pip", "install", "trackeval", "--target", str(target), "--no-warn-script-location"]
    proc = subprocess.run(pip_cmd, cwd=str(repo_root), text=True, capture_output=True, timeout=180)
    rows.append({"step": "pip_install_trackeval_target", "importable": False, "origin": "", "returncode": proc.returncode, "detail": (proc.stdout + "\n" + proc.stderr)[-4000:]})
    after_pip = try_import_trackeval([target])
    rows.append({"step": "post_pip_import", **after_pip, "returncode": 0, "detail": ""})
    if after_pip["importable"]:
        write_csv(stage / "trackeval_install_import_log.csv", rows)
        return {"ready": True, "path": str(target), "rows": rows, "blocker": ""}

    clone_dir = output_dir / "vendor" / "TrackEval"
    if not clone_dir.exists():
        git_cmd = ["git", "clone", "--depth", "1", "https://github.com/JonathonLuiten/TrackEval.git", str(clone_dir)]
        git_proc = subprocess.run(git_cmd, cwd=str(repo_root), text=True, capture_output=True, timeout=180)
        rows.append({"step": "git_clone_trackeval", "importable": False, "origin": "", "returncode": git_proc.returncode, "detail": (git_proc.stdout + "\n" + git_proc.stderr)[-4000:]})
    candidate_paths = [clone_dir, clone_dir / "trackeval"]
    after_clone = try_import_trackeval(candidate_paths)
    rows.append({"step": "post_clone_import", **after_clone, "returncode": 0, "detail": ""})
    write_csv(stage / "trackeval_install_import_log.csv", rows)
    blocker = "" if after_clone["importable"] else "TRACK_EVAL_NOT_INSTALLABLE"
    return {"ready": bool(after_clone["importable"]), "path": str(clone_dir), "rows": rows, "blocker": blocker}

