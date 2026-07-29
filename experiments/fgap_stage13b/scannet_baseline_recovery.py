import os
from typing import Dict, Iterable, List


SCANNET_TERMS = [
    "GMatcher",
    "gmatcher",
    "QuadTree",
    "quadtree",
    "LoFTR",
    "loftr",
    "ScanNet",
    "scannet",
    "SuperGlue",
    "superglue",
    "pose_auc",
    "matching score",
    "match precision",
    "checkpoint",
    "ckpt",
    "pretrained",
    "weights",
    "indoor",
    "eval",
    "evaluate",
]


def _iter_files(roots: Iterable[str], max_files_per_root: int = 12000):
    seen = set()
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
                yield path
                count += 1
                if count >= max_files_per_root:
                    break
            if count >= max_files_per_root:
                break


def _role_for(path: str) -> str:
    low = path.lower()
    name = os.path.basename(low)
    ext = os.path.splitext(name)[1]
    if ext in {".pth", ".pt", ".ckpt", ".pkl", ".bin"} or any(x in name for x in ["checkpoint", "ckpt", "weight", "weights"]):
        return "checkpoint_or_weights"
    if any(x in name for x in ["eval", "evaluate", "test", "match_pairs"]):
        return "evaluation_script"
    if any(x in name for x in ["config"]) or ext in {".yaml", ".yml", ".json"}:
        return "config_or_metadata"
    if any(x in low for x in ["loftr", "quadtree", "gmatcher", "superglue"]):
        return "baseline_code_or_reference"
    return "related_asset"


def inventory_scannet_assets(roots: Iterable[str]) -> List[Dict[str, object]]:
    rows = []
    terms_low = [t.lower() for t in SCANNET_TERMS]
    for path in _iter_files(roots):
        low = path.lower()
        matched = [t for t in terms_low if t in low]
        if not matched:
            continue
        rows.append(
            {
                "path": path,
                "role": _role_for(path),
                "matched_terms": ";".join(sorted(set(matched))),
                "is_original_paper_code": bool(("gmatcher" in low or "quadtree" in low) and "scannet" in low and "\\experiments\\" not in low and "\\outputs\\" not in low),
                "is_external_baseline_code": bool("superglue" in low or "loftr" in low),
                "can_run_locally": os.path.exists(path),
                "required_dataset": "ScanNet" if "scannet" in low else "unknown",
                "required_checkpoint": "yes" if _role_for(path) != "checkpoint_or_weights" and any(x in low for x in ["gmatcher", "loftr", "superglue"]) else "unknown",
            }
        )
    return rows


def classify_scannet(rows: List[Dict[str, object]]) -> Dict[str, object]:
    original_code = [r for r in rows if r["is_original_paper_code"] and r["role"] in {"baseline_code_or_reference", "evaluation_script"}]
    checkpoints = [r for r in rows if r["role"] == "checkpoint_or_weights" and any(t in str(r["path"]).lower() for t in ["gmatcher", "quadtree", "scannet"]) and "\\outputs\\" not in str(r["path"]).lower()]
    evals = [r for r in rows if r["role"] == "evaluation_script" and "scannet" in str(r["path"]).lower() and "\\outputs\\" not in str(r["path"]).lower()]
    superglue = [r for r in rows if "superglue" in str(r["path"]).lower()]
    if original_code and checkpoints and evals:
        status = "ORIGINAL_SCANNET_BASELINE_AVAILABLE"
    elif original_code and not checkpoints:
        status = "ORIGINAL_SCANNET_CODE_ONLY_NO_CHECKPOINT"
    elif evals and not original_code:
        status = "ORIGINAL_SCANNET_EVAL_ONLY"
    elif superglue:
        status = "EXTERNAL_BASELINE_ONLY_SUPERGLUE"
    else:
        status = "MISSING"
    return {
        "status": status,
        "original_assets_found": bool(original_code),
        "checkpoint_found": bool(checkpoints),
        "eval_found": bool(evals),
        "superglue_assets_found": bool(superglue),
        "num_assets": len(rows),
        "minimal_smoke_run": False,
        "smoke_reason": "Original ScanNet baseline smoke is only run when original code, checkpoint, and eval are all available.",
    }


def missing_scannet_assets(classification: Dict[str, object]) -> List[Dict[str, str]]:
    rows = []
    if not classification["original_assets_found"]:
        rows.append({"asset": "original ScanNet GMatcher/QuadTree code", "status": "missing"})
    if not classification["checkpoint_found"]:
        rows.append({"asset": "original ScanNet checkpoint/pretrained weights", "status": "missing"})
    if not classification["eval_found"]:
        rows.append({"asset": "original ScanNet evaluation script/protocol wrapper", "status": "missing_or_not_identified"})
    return rows


def scannet_inventory_markdown(rows: List[Dict[str, object]], classification: Dict[str, object]) -> str:
    lines = ["# ScanNet Baseline Asset Inventory", "", f"- status: {classification['status']}", f"- assets matched: {len(rows)}", ""]
    for row in rows[:200]:
        lines.append(f"- `{row['path']}`: {row['role']} ({row['matched_terms']})")
    if len(rows) > 200:
        lines.append(f"- ... truncated {len(rows) - 200} additional matched assets")
    return "\n".join(lines) + "\n"
