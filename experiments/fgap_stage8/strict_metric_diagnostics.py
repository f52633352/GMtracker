import csv
import os
from typing import Dict, Iterable, List

import numpy as np

from experiments.fgap_stage4.scannet_pose_metrics import evaluate_correspondences, pose_auc


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, fieldnames: Iterable[str], rows: List[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize_pair_metrics(rows: List[Dict[str, object]], method: str) -> Dict[str, object]:
    selected = [r for r in rows if r.get("method") == method]
    auc5, auc10, auc20 = pose_auc([float(r["pose_error_max"]) for r in selected], [5, 10, 20])
    return {
        "method": method,
        "num_pairs": len(selected),
        "AUC@5": auc5,
        "AUC@10": auc10,
        "AUC@20": auc20,
        "P": float(np.mean([float(r["precision"]) for r in selected])) if selected else 0.0,
        "MS": float(np.mean([float(r["matching_score"]) for r in selected])) if selected else 0.0,
        "Cand.Red.": float(np.mean([float(r.get("candidate_reduction", 0.0)) for r in selected])) if selected else 0.0,
    }


def evaluate_match_indices(graph, matches: np.ndarray, total_keypoints0: int = None) -> Dict[str, object]:
    arr = np.asarray(matches, dtype=np.int64)
    if arr.size == 0:
        k0 = np.zeros((0, 2), dtype=np.float32)
        k1 = np.zeros((0, 2), dtype=np.float32)
    else:
        arr = arr.reshape(-1, 2)
        valid = (
            (arr[:, 0] >= 0)
            & (arr[:, 1] >= 0)
            & (arr[:, 0] < len(graph.keypoints0))
            & (arr[:, 1] < len(graph.keypoints1))
        )
        arr = arr[valid]
        k0 = graph.keypoints0[arr[:, 0]]
        k1 = graph.keypoints1[arr[:, 1]]
    return evaluate_correspondences(
        k0,
        k1,
        graph.K0,
        graph.K1,
        graph.T_0to1,
        total_keypoints0=len(graph.keypoints0) if total_keypoints0 is None else int(total_keypoints0),
    )


def auc_contribution(pose_error: float, threshold: float) -> float:
    value = float(pose_error)
    if not np.isfinite(value) or value >= threshold:
        return 0.0
    return float((threshold - value) / threshold)


def zero_auc_failure_reason(metric: Dict[str, object]) -> str:
    if int(metric.get("num_matches", 0)) < 5:
        return "too_few_matches_for_pose"
    if str(metric.get("metric_status", "")) != "ok":
        return str(metric.get("metric_notes", "pose_estimation_failed"))
    if float(metric.get("num_inliers", 0)) == 0:
        return "no_epipolar_inliers"
    if float(metric.get("pose_error_max", float("inf"))) >= 20.0:
        return "pose_error_above_auc20"
    return ""
