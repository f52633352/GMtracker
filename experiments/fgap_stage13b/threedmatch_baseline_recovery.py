import os
from typing import Dict, Iterable, List


THREEDMATCH_TERMS = [
    "GeoTransformer",
    "geotransformer",
    "3DMatch",
    "3dmatch",
    "registration",
    "point cloud",
    "FMR",
    "PIR",
    "IR",
    "RR",
    "RRE",
    "RTE",
    "overlap",
    "patch",
    "superpoint",
    "checkpoint",
    "pretrained",
    "weights",
    "eval",
    "evaluate",
    "benchmark",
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
    if any(x in name for x in ["eval", "evaluate", "benchmark", "test"]):
        return "evaluation_script"
    if any(x in name for x in ["config"]) or ext in {".yaml", ".yml", ".json"}:
        return "config_or_metadata"
    if any(x in low for x in ["geotransformer", "3dmatch", "registration"]):
        return "baseline_code_or_data_reference"
    if any(x in low for x in ["overlap", "patch", "superpoint"]):
        return "labels_or_overlap_asset"
    return "related_asset"


def inventory_3dmatch_assets(roots: Iterable[str]) -> List[Dict[str, object]]:
    rows = []
    terms_low = [t.lower() for t in THREEDMATCH_TERMS]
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
                "is_original_or_geotransformer_code": bool("geotransformer" in low and "\\experiments\\" not in low and "\\outputs\\" not in low),
                "is_official_eval_candidate": bool(("eval" in os.path.basename(low) or "benchmark" in os.path.basename(low)) and any(t in low for t in ["3dmatch", "geotransformer", "registration"])),
                "is_overlap_label_candidate": bool(("overlap" in low or "superpoint" in low) and any(t in low for t in ["3dmatch", "geotransformer", "registration"])),
                "can_run_locally": os.path.exists(path),
                "required_dataset": "3DMatch" if "3dmatch" in low else "unknown",
            }
        )
    return rows


def classify_3dmatch(rows: List[Dict[str, object]]) -> Dict[str, object]:
    code = [r for r in rows if r["is_original_or_geotransformer_code"] and r["role"] in {"baseline_code_or_data_reference", "evaluation_script"}]
    checkpoints = [r for r in rows if r["role"] == "checkpoint_or_weights" and any(t in str(r["path"]).lower() for t in ["geotransformer", "3dmatch", "registration"]) and "\\outputs\\" not in str(r["path"]).lower()]
    evals = [r for r in rows if r["is_official_eval_candidate"]]
    overlap = [r for r in rows if r["is_overlap_label_candidate"]]
    if code and checkpoints and evals:
        status = "ORIGINAL_3DMATCH_BASELINE_AVAILABLE"
    elif code and not checkpoints:
        status = "GEOTRANSFORMER_CODE_ONLY_NO_CHECKPOINT"
    elif evals and not checkpoints:
        status = "OFFICIAL_EVAL_AVAILABLE_DATA_PARTIAL"
    elif rows:
        status = "MINI_PROXY_ONLY"
    else:
        status = "MISSING"
    return {
        "status": status,
        "original_assets_found": bool(code),
        "checkpoint_found": bool(checkpoints),
        "official_eval_found": bool(evals),
        "overlap_labels_found": bool(overlap),
        "num_assets": len(rows),
        "minimal_smoke_run": False,
        "smoke_reason": "3DMatch smoke is only run when code/checkpoint/eval assets are available.",
    }


def missing_3dmatch_assets(classification: Dict[str, object]) -> List[Dict[str, str]]:
    rows = []
    if not classification["original_assets_found"]:
        rows.append({"asset": "GeoTransformer/original 3DMatch graph matching code", "status": "missing"})
    if not classification["checkpoint_found"]:
        rows.append({"asset": "GeoTransformer/original 3DMatch checkpoint", "status": "missing"})
    if not classification["official_eval_found"]:
        rows.append({"asset": "official 3DMatch evaluation script", "status": "missing_or_not_identified"})
    if not classification["overlap_labels_found"]:
        rows.append({"asset": "patch/superpoint overlap labels for exact PIR", "status": "missing_or_not_identified"})
    return rows


def threedmatch_inventory_markdown(rows: List[Dict[str, object]], classification: Dict[str, object]) -> str:
    lines = ["# 3DMatch Baseline Asset Inventory", "", f"- status: {classification['status']}", f"- assets matched: {len(rows)}", ""]
    for row in rows[:200]:
        lines.append(f"- `{row['path']}`: {row['role']} ({row['matched_terms']})")
    if len(rows) > 200:
        lines.append(f"- ... truncated {len(rows) - 200} additional matched assets")
    return "\n".join(lines) + "\n"
