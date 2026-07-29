import os
import subprocess
from typing import Dict, List


def _find_files(root: str, exts: tuple[str, ...], terms: tuple[str, ...] = ()) -> List[str]:
    found = []
    if not os.path.exists(root):
        return found
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", "data", "datasets"}]
        for name in files:
            low = name.lower()
            path = os.path.join(base, name)
            if exts and not low.endswith(exts):
                continue
            if terms and not any(t in path.lower() for t in terms):
                continue
            found.append(path)
    return sorted(found)


def inspect_repo(repo_path: str) -> Dict[str, object]:
    scripts = _find_files(repo_path, (".py",), ("eval", "test", "demo", "match"))
    configs = _find_files(repo_path, (".yaml", ".yml", ".py"), ("config", "scannet", "indoor"))
    reqs = [p for p in _find_files(repo_path, ("requirements.txt", "environment.yml", "environment.yaml"))]
    ckpts = _find_files(repo_path, (".ckpt", ".pth", ".pt", ".bin"), ("loftr", "quadtree", "outdoor", "indoor", "scannet"))
    commit = ""
    if os.path.exists(os.path.join(repo_path, ".git")):
        try:
            proc = subprocess.run(["git", "-C", repo_path, "rev-parse", "HEAD"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
            if proc.returncode == 0:
                commit = proc.stdout.strip()
        except Exception:
            commit = ""
    return {
        "repo_path": repo_path,
        "repo_exists": os.path.exists(repo_path),
        "commit": commit,
        "main_scripts": ";".join(os.path.relpath(p, repo_path) for p in scripts[:40]),
        "available_configs": ";".join(os.path.relpath(p, repo_path) for p in configs[:60]),
        "dependency_files": ";".join(os.path.relpath(p, repo_path) for p in reqs[:10]),
        "checkpoint_paths": ";".join(os.path.relpath(p, repo_path) for p in ckpts[:20]),
        "checkpoint_available": bool(ckpts),
    }


def expected_checkpoint_rows(repo_name: str, info: Dict[str, object]) -> List[Dict[str, object]]:
    if info.get("checkpoint_available"):
        return []
    if repo_name.lower() == "loftr":
        expected = "indoor_ds.ckpt or pretrained indoor LoFTR checkpoint"
    elif repo_name.lower() == "quadtreeattention":
        expected = "LoFTR/QuadTree indoor ScanNet checkpoint, often used by FeatureMatching configs"
    else:
        expected = "pretrained baseline weights"
    return [
        {
            "repo": repo_name,
            "expected_checkpoint": expected,
            "found": False,
            "download_url": "see repository README/releases",
            "estimated_size": "unknown",
            "approval_required": True,
        }
    ]


def help_check(repo_path: str, script_rel: str) -> Dict[str, object]:
    script = os.path.join(repo_path, script_rel)
    if not os.path.exists(script):
        return {"script": script_rel, "help_works": False, "notes": "script missing"}
    try:
        proc = subprocess.run(["python", script, "--help"], cwd=repo_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
        return {"script": script_rel, "help_works": proc.returncode == 0, "notes": (proc.stdout or proc.stderr).strip()[:500]}
    except Exception as exc:
        return {"script": script_rel, "help_works": False, "notes": str(exc)}
