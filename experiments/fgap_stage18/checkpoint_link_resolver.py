from __future__ import annotations

import re
from typing import Dict, Iterable, List


URL_RE = re.compile(r"https?://[^\s)'\"<>]+")


def extract_links(text: str) -> List[str]:
    return URL_RE.findall(text or "")


def classify_link(url: str, context: str) -> str:
    low = f"{url} {context}".lower()
    if any(tok in low for tok in ["ckpt", "checkpoint", "pretrained", "weights", ".pth", ".pt"]):
        return "checkpoint"
    if any(tok in low for tok in ["scannet", "3dmatch", "dataset", "data"]):
        return "dataset_instruction"
    if any(tok in low for tok in ["eval", "benchmark", "test.py", "match_pairs"]):
        return "eval_script"
    return "other"


def resolve_asset_links(repo_rows: Iterable[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    checkpoint_rows: List[Dict[str, object]] = []
    eval_rows: List[Dict[str, object]] = []
    data_rows: List[Dict[str, object]] = []
    for row in repo_rows:
        text = str(row.get("readme_evidence", ""))
        lines = text.splitlines()
        for line_no, line in enumerate(lines, 1):
            lower = line.lower()
            links = extract_links(line)
            if not links and not any(tok in lower for tok in ["checkpoint", "pretrained", "weights", "download", "dataset", "eval", "benchmark"]):
                continue
            if not links:
                links = [""]
            for url in links:
                kind = classify_link(url, line)
                item = {
                    "repo_name": row.get("repo_name", ""),
                    "repo_url": row.get("url", ""),
                    "line": line_no,
                    "url": url,
                    "context": line.strip()[:420],
                    "link_type": kind,
                    "size_estimate": "unknown",
                    "downloaded": False,
                }
                if kind == "checkpoint":
                    checkpoint_rows.append(item)
                elif kind == "eval_script":
                    eval_rows.append(item)
                elif kind == "dataset_instruction":
                    data_rows.append(item)
    return {
        "checkpoint": checkpoint_rows,
        "eval_script": eval_rows,
        "dataset_instruction": data_rows,
    }

