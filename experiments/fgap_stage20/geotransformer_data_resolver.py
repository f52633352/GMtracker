from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def resolve_local_3dmatch_pairs(root: str, stage6g_dir: str) -> Dict[str, object]:
    root_path = Path(root)
    pairs_path = root_path / "pairs.jsonl"
    rows: List[Dict[str, object]] = []
    if pairs_path.exists():
        with pairs_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    rows.append(row)
    candidate_physical_roots = [
        root_path,
        root_path.parent / "3DMatch",
        Path("D:/coding/C/3DMatch"),
        Path("data/3DMatch"),
    ]
    def resolves_manifest_fragment(candidate_root: Path) -> bool:
        if not candidate_root.exists() or not rows:
            return False
        for row in rows[:10]:
            rel = str(row.get("source_fragment", "")).replace("data/3DMatch/", "")
            if (candidate_root / rel).exists():
                return True
        return False

    physical_root = next((p for p in candidate_physical_roots if resolves_manifest_fragment(p)), None)
    inventory = []
    for sub in ["fragments", "descriptors", "keypoints", "gt_transforms"]:
        p = root_path / sub
        inventory.append({
            "asset": sub,
            "path": str(p).replace("\\", "/"),
            "exists": p.exists(),
            "file_count": sum(1 for x in p.rglob("*") if x.is_file()) if p.exists() else 0,
        })
    physical_checks = []
    for row in rows[:10]:
        rel = str(row.get("source_fragment", "")).replace("data/3DMatch/", "")
        candidate = (physical_root / rel) if physical_root else Path("")
        physical_checks.append({
            "pair_id": row.get("pair_id", ""),
            "source_fragment_manifest": row.get("source_fragment", ""),
            "resolved_source_fragment": str(candidate).replace("\\", "/") if physical_root else "",
            "resolved_exists": candidate.exists() if physical_root else False,
        })
    stage6g = Path(stage6g_dir)
    pairwise = stage6g / "pairwise_3dmatch_metrics.csv"
    physical_ready = bool(physical_checks) and all(bool(r["resolved_exists"]) for r in physical_checks[: min(3, len(physical_checks))])
    return {
        "pairs_path": str(pairs_path).replace("\\", "/"),
        "pairs_exists": pairs_path.exists(),
        "pair_count": len(rows),
        "pairs": rows,
        "inventory": inventory,
        "physical_data_root": str(physical_root).replace("\\", "/") if physical_root else "",
        "physical_data_root_ready": physical_ready,
        "physical_fragment_checks": physical_checks,
        "stage6g_pairwise_metrics_exists": pairwise.exists(),
        "data_format_ready": False,
        "data_format_status": "DATA_FORMAT_ADAPTER_REQUIRED_FOR_GEOTRANSFORMER_OFFICIAL_PACK_FORMAT" if physical_ready else "LOCAL_PHYSICAL_3DMATCH_FILES_NOT_RESOLVED",
    }


def compact_pair_row(row: Dict[str, object]) -> Dict[str, object]:
    return {
        "pair_id": row.get("pair_id", ""),
        "scene_id": row.get("scene_id", ""),
        "source_fragment": row.get("source_fragment", ""),
        "target_fragment": row.get("target_fragment", ""),
        "source_descriptor": row.get("source_descriptor", ""),
        "target_descriptor": row.get("target_descriptor", ""),
        "gt_log": row.get("gt_log", ""),
        "num_source_nodes": row.get("num_source_nodes", ""),
        "num_target_nodes": row.get("num_target_nodes", ""),
        "num_eval_correspondences": row.get("num_eval_correspondences", ""),
    }
