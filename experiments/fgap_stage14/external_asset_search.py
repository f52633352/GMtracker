import csv
import os
import subprocess
from typing import Dict, Iterable, List


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def write_csv(path: str, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    ensure_dir(os.path.dirname(path))
    fields, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or ["empty"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def candidate_repo(name: str, url: str, task: str, priority: int, reason: str) -> Dict[str, object]:
    return {
        "name": name,
        "url": url,
        "task": task,
        "priority": priority,
        "reason": reason,
        "clone_target": "",
        "clone_status": "not_attempted",
        "commit": "",
        "notes": "",
    }


def clone_repo(repo: Dict[str, object], target_root: str, allow_code_clone: bool) -> Dict[str, object]:
    out = dict(repo)
    ensure_dir(target_root)
    target = os.path.join(target_root, str(repo["name"]))
    out["clone_target"] = target
    if os.path.exists(os.path.join(target, ".git")):
        out["clone_status"] = "already_present"
    elif not allow_code_clone:
        out["clone_status"] = "skipped_no_clone_permission"
        return out
    else:
        cmd = ["git", "clone", "--depth", "1", str(repo["url"]), target]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
        if proc.returncode == 0:
            out["clone_status"] = "cloned"
        else:
            out["clone_status"] = "clone_failed"
            out["notes"] = (proc.stderr or proc.stdout).strip()[:1000]
            return out
    try:
        commit = subprocess.run(["git", "-C", target, "rev-parse", "HEAD"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
        out["commit"] = commit.stdout.strip() if commit.returncode == 0 else ""
    except Exception as exc:
        out["notes"] = f"commit_read_failed: {exc}"
    return out


def local_file_search(roots: Iterable[str], terms: Iterable[str], max_files_per_root: int = 10000) -> List[Dict[str, object]]:
    terms_low = [t.lower() for t in terms]
    rows, seen = [], set()
    for root in roots:
        if not root or not os.path.exists(root):
            continue
        count = 0
        for base, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", "node_modules", ".venv", "venv"}]
            for name in files:
                path = os.path.normpath(os.path.join(base, name))
                if path in seen:
                    continue
                seen.add(path)
                low = path.lower()
                matched = [t for t in terms_low if t in low]
                if matched:
                    rows.append({"path": path, "matched_terms": ";".join(sorted(set(matched)))})
                count += 1
                if count >= max_files_per_root:
                    break
            if count >= max_files_per_root:
                break
    return rows


def list_candidate_scripts(repo_path: str) -> Dict[str, object]:
    scripts, requirements, configs, readmes = [], [], [], []
    if not os.path.exists(repo_path):
        return {"main_scripts": "", "requirements": "", "configs": "", "readmes": ""}
    for base, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", "assets", "data", "datasets", "weights", "pretrained"}]
        for name in files:
            low = name.lower()
            rel = os.path.relpath(os.path.join(base, name), repo_path)
            if low.endswith(".py") and any(x in low for x in ["eval", "test", "demo", "match", "benchmark", "registration"]):
                scripts.append(rel)
            if low in {"requirements.txt", "environment.yml", "environment.yaml"}:
                requirements.append(rel)
            if low.endswith((".yaml", ".yml", ".json")) and "config" in rel.lower():
                configs.append(rel)
            if low in {"readme.md", "readme.rst", "license", "license.txt"}:
                readmes.append(rel)
    return {
        "main_scripts": ";".join(sorted(scripts)[:30]),
        "requirements": ";".join(sorted(requirements)[:10]),
        "configs": ";".join(sorted(configs)[:30]),
        "readmes": ";".join(sorted(readmes)[:10]),
    }
