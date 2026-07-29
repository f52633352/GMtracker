import csv
import json
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


SCENE_HINTS = (
    "7-scenes-redkitchen",
    "sun3d",
    "rgbd-scenes-v2",
    "analysis-by-synthesis",
)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def resolve_search_roots(search_roots: Iterable[str], cwd: str) -> List[str]:
    out = []
    for root in search_roots:
        candidates = [root]
        if not os.path.isabs(root):
            candidates.append(os.path.join(cwd, root))
            candidates.append(os.path.abspath(os.path.join(cwd, "..", root)))
        for candidate in candidates:
            abs_path = os.path.abspath(candidate)
            if os.path.exists(abs_path) and abs_path not in out:
                out.append(abs_path)
    return out


def classify_file(path: str) -> str:
    name = os.path.basename(path).lower()
    if name.endswith(".ply"):
        return "ply_fragment"
    if name in ("gt.log", "3dmatch.log") or name.endswith(".log"):
        return "gt_log_or_transform_log"
    if name == "gt.info" or name.endswith(".info"):
        return "gt_info"
    if name.endswith(".keypts.bin") or "keypoint" in name or "keypts" in name:
        return "keypoints"
    if ".desc." in name or "descriptor" in name or name.endswith((".npz", ".npy", ".pth")):
        return "features_or_descriptors"
    if name.endswith((".txt", ".jsonl", ".json")) and ("pair" in name or name in ("meta.json",)):
        return "pair_or_manifest"
    return "other"


def is_scene_dir(path: str) -> bool:
    name = os.path.basename(path).lower()
    if name.endswith("-evaluation"):
        return False
    return any(hint in name for hint in SCENE_HINTS)


def inventory_roots(roots: Sequence[str], max_inventory_rows: int = 50000) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    counts = defaultdict(int)
    root_counts = defaultdict(lambda: defaultdict(int))
    scene_dirs = []
    candidate_roots = set()
    example_scene_structure = {}
    for root in roots:
        for current, dirnames, filenames in os.walk(root):
            base = os.path.basename(current)
            current_lower = current.lower()
            if "3dmatch" in current_lower or is_scene_dir(current) or base.lower() in ("fragments", "descriptors", "keypoints", "gt_transforms"):
                candidate_roots.add(current)
            if is_scene_dir(current):
                scene_dirs.append(current)
                if not example_scene_structure:
                    example_scene_structure = {
                        "scene": current,
                        "directories": sorted(dirnames)[:12],
                        "files": sorted(filenames)[:20],
                    }
            for filename in filenames:
                path = os.path.join(current, filename)
                kind = classify_file(path)
                counts[kind] += 1
                root_counts[root][kind] += 1
                if len(rows) < max_inventory_rows and kind != "other":
                    rows.append(
                        {
                            "search_root": root,
                            "path": path,
                            "relative_path": os.path.relpath(path, root),
                            "kind": kind,
                            "size_bytes": os.path.getsize(path),
                        }
                    )
    summary = {
        "candidate_roots": sorted(candidate_roots),
        "scene_dirs": sorted(set(scene_dirs)),
        "counts": dict(counts),
        "root_counts": {root: dict(values) for root, values in root_counts.items()},
        "example_scene_structure": example_scene_structure,
    }
    return rows, summary


def audit_3dmatch(search_roots: Sequence[str], output_dir: str, cwd: str) -> Dict[str, object]:
    ensure_dir(output_dir)
    roots = resolve_search_roots(search_roots, cwd)
    inventory_rows, inv = inventory_roots(roots)
    counts = inv["counts"]
    has_ply = counts.get("ply_fragment", 0) > 0
    has_gt = counts.get("gt_log_or_transform_log", 0) > 0 or counts.get("gt_info", 0) > 0
    has_pairs = counts.get("pair_or_manifest", 0) > 0
    has_features = counts.get("features_or_descriptors", 0) > 0
    has_keypoints = counts.get("keypoints", 0) > 0
    prepared_manifest = [row["path"] for row in inventory_rows if os.path.basename(str(row["path"])).lower() == "pairs.jsonl"]
    direct_mini = bool(prepared_manifest and has_features and has_keypoints)
    feature_extraction_required = bool(has_ply and not has_features)
    if direct_mini:
        next_stage = "run descriptor-based controlled 3DMatch-mini matching"
    elif has_ply and has_gt:
        next_stage = "run coordinate/geometric fallback with GT-derived correspondences"
    elif has_ply:
        next_stage = "run unlabeled coordinate/geometric pruning only"
    else:
        next_stage = "stop after audit; provide .ply fragments, gt.log/transformations, descriptors/keypoints, and pair list"

    payload = {
        "label": "controlled 3DMatch-mini audit, not full 3DMatch benchmark",
        "search_roots_requested": list(search_roots),
        "search_roots_resolved": roots,
        "detected_3dmatch_roots": inv["candidate_roots"],
        "scene_folders": inv["scene_dirs"],
        "num_scene_folders": len(inv["scene_dirs"]),
        "num_ply_fragments": counts.get("ply_fragment", 0),
        "example_scene_structure": inv["example_scene_structure"],
        "has_gt_log_or_gt_info": has_gt,
        "has_pair_lists_or_manifests": has_pairs,
        "has_feature_files": has_features,
        "has_descriptors_or_keypoints": bool(has_features or has_keypoints),
        "has_gt_transformations": has_gt,
        "direct_mini_experiment_can_run": direct_mini,
        "feature_extraction_would_be_required": feature_extraction_required,
        "prepared_pair_manifests": prepared_manifest,
        "recommended_next_stage": next_stage,
        "counts": counts,
    }

    write_csv(
        os.path.join(output_dir, "file_inventory.csv"),
        ["search_root", "path", "relative_path", "kind", "size_bytes"],
        inventory_rows,
    )
    with open(os.path.join(output_dir, "3dmatch_audit.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, indent=2)
    write_audit_markdown(os.path.join(output_dir, "3dmatch_audit.md"), payload)
    return payload


def write_audit_markdown(path: str, payload: Dict[str, object]) -> None:
    lines = [
        "# Stage 6A 3DMatch Data Audit",
        "",
        "This is a controlled 3DMatch-mini audit, not a full 3DMatch benchmark.",
        "",
        f"- Detected 3DMatch roots: {len(payload['detected_3dmatch_roots'])}",
        f"- Scene folders: {payload['num_scene_folders']}",
        f"- .ply fragments: {payload['num_ply_fragments']}",
        f"- gt.log / gt.info exists: {str(payload['has_gt_log_or_gt_info']).lower()}",
        f"- Pair lists/manifests exist: {str(payload['has_pair_lists_or_manifests']).lower()}",
        f"- Feature files exist: {str(payload['has_feature_files']).lower()}",
        f"- Descriptors/keypoints exist: {str(payload['has_descriptors_or_keypoints']).lower()}",
        f"- GT transformations exist: {str(payload['has_gt_transformations']).lower()}",
        f"- Direct mini experiment can run: {str(payload['direct_mini_experiment_can_run']).lower()}",
        f"- Feature extraction would be required: {str(payload['feature_extraction_would_be_required']).lower()}",
        f"- Recommended next stage: {payload['recommended_next_stage']}",
        "",
        "## Example Scene Structure",
        "",
        "```json",
        json.dumps(json_safe(payload.get("example_scene_structure", {})), indent=2),
        "```",
        "",
        "## Missing Data If Audit-Only",
        "",
        "- .ply fragments",
        "- gt.log / transformations",
        "- descriptors or keypoints",
        "- pair list",
    ]
    write_text(path, "\n".join(lines))
