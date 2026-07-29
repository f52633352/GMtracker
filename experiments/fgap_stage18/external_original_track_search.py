from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage18.paper_repo_resolver import RepoCandidate


RAW_README_CANDIDATES = [
    "https://raw.githubusercontent.com/{owner}/{repo}/master/README.md",
    "https://raw.githubusercontent.com/{owner}/{repo}/main/README.md",
]


def fetch_text(url: str, timeout: int = 20) -> tuple[str, str]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "GMTracker-Stage18-Audit"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read(1_500_000)
            return data.decode("utf-8", errors="ignore"), ""
    except (urllib.error.URLError, TimeoutError, UnicodeDecodeError, OSError) as exc:
        return "", str(exc)


def github_api_repo(owner: str, repo: str) -> Dict[str, object]:
    url = f"https://api.github.com/repos/{owner}/{repo}"
    text, err = fetch_text(url)
    if err or not text:
        return {"api_error": err}
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        return {"api_error": str(exc)}


def fetch_readme(owner: str, repo: str) -> tuple[str, str]:
    errors = []
    for tmpl in RAW_README_CANDIDATES:
        url = tmpl.format(owner=owner, repo=repo)
        text, err = fetch_text(url)
        if text:
            return text, url
        errors.append(f"{url}: {err}")
    return "\n".join(errors), ""


def git_commit_for_local_repo(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        proc = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], text=True, capture_output=True, timeout=15)
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


def inspect_candidates(candidates: List[RepoCandidate], external_root: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for cand in candidates:
        api = github_api_repo(cand.owner, cand.repo_name)
        readme, readme_url = fetch_readme(cand.owner, cand.repo_name)
        local_paths = list(external_root.rglob(cand.repo_name)) if external_root.exists() else []
        local_path = local_paths[0] if local_paths else Path("")
        readme_lower = readme.lower()
        rows.append({
            "url": cand.url,
            "repo_name": cand.repo_name,
            "owner": cand.owner,
            "stars": api.get("stargazers_count", ""),
            "last_update": api.get("updated_at", ""),
            "default_branch": api.get("default_branch", ""),
            "description": api.get("description", ""),
            "source": cand.source,
            "seed_evidence": cand.evidence,
            "readme_url": readme_url,
            "readme_evidence": readme[:12000],
            "readme_fetch_status": "OK" if readme_url else f"FAILED: {readme[:500]}",
            "scannet_supported": cand.scannet_supported or ("scannet" in readme_lower),
            "threedmatch_supported": cand.threedmatch_supported or ("3dmatch" in readme_lower),
            "checkpoint_mentioned": any(tok in readme_lower for tok in ["checkpoint", "pretrained", "weights", ".ckpt", ".pth"]),
            "eval_mentioned": any(tok in readme_lower for tok in ["eval", "evaluate", "benchmark", "test.py", "match_pairs"]),
            "local_clone_path": str(local_path).replace("\\", "/") if local_path else "",
            "local_commit": git_commit_for_local_repo(local_path) if local_path else "",
            "likely_role": cand.likely_role,
        })
    return rows

