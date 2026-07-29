import os
from pathlib import Path
from typing import Dict, Iterable, List


SEARCH_TERMS = [
    "scannet",
    "ScanNet",
    "gmatcher",
    "GMatcher",
    "quadtree",
    "QuadTree",
    "loftr",
    "LoFTR",
    "superglue",
    "SuperGlue",
    "pose_auc",
    "auc",
    "match_pairs",
    "eval",
    "evaluate",
    "indoor",
    "pretrained",
    "checkpoint",
    "weights",
]


def classify_asset(path: str) -> Dict[str, object]:
    p = path.replace("\\", "/")
    low = p.lower()
    role = "unknown"
    if "match_pairs.py" in low or "models/utils.py" in low:
        role = "superglue_eval_or_matching_code"
    elif "superglue" in low or "superpoint" in low:
        role = "superglue_related_asset"
    elif "quadtree" in low or "loftr" in low:
        role = "loftr_quadtree_related_asset"
    elif "scannet" in low and (low.endswith(".txt") or low.endswith(".npz")):
        role = "scannet_sample_or_output"
    elif "gmatcher" in low:
        role = "gmatcher_related_asset"
    elif any(s in low for s in [".pt", ".pth", ".ckpt", "checkpoint", "weights"]):
        role = "checkpoint_or_weights"
    return {
        "file_path": path,
        "role": role,
        "is_original_paper_code": bool(("gmatcher" in low or "quadtree" in low) and "fgap" not in low),
        "is_external_baseline_code": bool("supergluepretrainednetwork" in low or "loftr" in low or "quadtree" in low),
        "can_run_locally": Path(path).exists(),
        "missing_dependencies": "",
        "required_dataset": "ScanNet full benchmark" if ("gmatcher" in low or "quadtree" in low or "loftr" in low) else "ScanNet sample pairs",
        "required_checkpoint": "unknown" if ("gmatcher" in low or "quadtree" in low) else "bundled/pretrained if present",
    }


def resolve_scannet_assets(roots: Iterable[str], max_hits: int = 1000) -> Dict[str, object]:
    hits: List[Dict[str, object]] = []
    seen = set()
    for root in roots:
        if not root or not Path(root).exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__", ".pytest_cache", "node_modules"}]
            for name in filenames:
                full = str(Path(dirpath, name))
                low = full.lower()
                if not any(term.lower() in low for term in SEARCH_TERMS):
                    continue
                if full in seen:
                    continue
                seen.add(full)
                hits.append(classify_asset(full))
                if len(hits) >= max_hits:
                    break
            if len(hits) >= max_hits:
                break
    original_candidates = [h for h in hits if h["is_original_paper_code"]]
    superglue_assets = [h for h in hits if "superglue" in h["file_path"].lower() or "match_pairs.py" in h["file_path"].lower()]
    checkpoint_candidates = [h for h in hits if h["role"] == "checkpoint_or_weights"]
    original_complete = bool(original_candidates) and any("checkpoint" in h["role"] or str(h["file_path"]).lower().endswith((".pt", ".pth", ".ckpt")) for h in hits)
    return {
        "assets": hits,
        "original_scannet_gmatcher_or_quadtree_assets": original_candidates,
        "superglue_assets": superglue_assets,
        "checkpoint_candidates": checkpoint_candidates,
        "scannet_original_assets_available": bool(original_candidates),
        "scannet_original_checkpoint_available": bool(original_complete),
        "scannet_original_eval_available": bool(original_candidates) or bool(superglue_assets),
        "asset_status": "SCANNET_ORIGINAL_BASELINE_ASSETS_AVAILABLE" if original_complete else "SCANNET_ORIGINAL_BASELINE_ASSETS_INCOMPLETE",
    }


def asset_inventory_markdown(inv: Dict[str, object]) -> str:
    lines = ["# Stage 10A ScanNet Asset Inventory", ""]
    for key in [
        "asset_status",
        "scannet_original_assets_available",
        "scannet_original_checkpoint_available",
        "scannet_original_eval_available",
    ]:
        lines.append(f"- {key}: {inv[key]}")
    lines.append("")
    lines.append("## Discovered Assets")
    for asset in inv["assets"][:300]:
        lines.append(
            f"- {asset['file_path']} | role={asset['role']} | original={asset['is_original_paper_code']} | external={asset['is_external_baseline_code']}"
        )
    return "\n".join(lines) + "\n"
