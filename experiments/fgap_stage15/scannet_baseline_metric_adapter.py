import os
from typing import Dict, Iterable, List

import numpy as np

from experiments.fgap_stage4.scannet_pose_metrics import load_pair_metadata, pair_id_from_names
from experiments.fgap_stage8.scannet_superglue_eval_adapter import (
    evaluate_matches_official_style,
    load_superglue_npz,
    official_scaled_pose,
    summarize_metrics,
    valid_match_arrays,
)


def load_selected_pair_ids(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def metadata_map(pair_list: str) -> Dict[str, object]:
    return {pair_id_from_names(m.image0, m.image1): m for m in load_pair_metadata(pair_list, None)}


def evaluate_superglue_selected(
    pair_ids: Iterable[str],
    pair_list: str,
    image_root: str,
    superglue_root: str,
    npz_dir: str,
    confidence_threshold: float = 0.0,
) -> tuple[List[Dict[str, object]], Dict[str, object]]:
    metas = metadata_map(pair_list)
    rows = []
    for pair_id in pair_ids:
        meta = metas[pair_id]
        npz = load_superglue_npz(npz_dir, pair_id)
        K0, K1, T, shape0, shape1, scales0, scales1 = official_scaled_pose(meta, image_root, superglue_root)
        mkpts0, mkpts1, conf = valid_match_arrays(npz, confidence_threshold=confidence_threshold)
        metric = evaluate_matches_official_style(mkpts0, mkpts1, len(npz["keypoints0"]), K0, K1, T, superglue_root)
        rows.append(
            {
                "pair_id": pair_id,
                "image0": meta.image0,
                "image1": meta.image1,
                "method": "SuperGlue baseline",
                "num_keypoints0": int(len(npz["keypoints0"])),
                "num_keypoints1": int(len(npz["keypoints1"])),
                "num_matches": metric["num_matches"],
                "num_inliers": metric["num_inliers"],
                "precision": 100.0 * float(metric["precision"]),
                "matching_score": 100.0 * float(metric["matching_score"]),
                "pose_error_R": metric["pose_error_R"],
                "pose_error_t": metric["pose_error_t"],
                "pose_error_max": metric["pose_error_max"],
                "metric_status": metric["metric_status"],
                "metric_notes": metric["metric_notes"],
                "confidence_threshold": confidence_threshold,
                "mean_match_confidence": float(np.mean(conf)) if len(conf) else 0.0,
                "image0_resized_shape": str(tuple(shape0)),
                "image1_resized_shape": str(tuple(shape1)),
                "scales0": str(tuple(scales0)),
                "scales1": str(tuple(scales1)),
            }
        )
    summary = summarize_metrics(
        [
            {
                **r,
                "precision": float(r["precision"]) / 100.0,
                "matching_score": float(r["matching_score"]) / 100.0,
            }
            for r in rows
        ],
        superglue_root,
    )
    summary["method"] = "SuperGlue baseline"
    return rows, summary


def blocked_summary(method: str, reason: str) -> Dict[str, object]:
    return {
        "method": method,
        "status": reason,
        "AUC@5": "NA",
        "AUC@10": "NA",
        "AUC@20": "NA",
        "P": "NA",
        "MS": "NA",
        "num_pairs": 0,
    }
