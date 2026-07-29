from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np


def rotation_error_deg(gt: np.ndarray, pred: np.ndarray) -> float:
    r_gt = gt[:3, :3]
    r_pr = pred[:3, :3]
    trace = np.trace(r_pr.T @ r_gt)
    value = max(-1.0, min(1.0, float((trace - 1.0) / 2.0)))
    return float(math.degrees(math.acos(value)))


def translation_error(gt: np.ndarray, pred: np.ndarray) -> float:
    return float(np.linalg.norm(gt[:3, 3] - pred[:3, 3]))


def estimate_transform(src: np.ndarray, ref: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    if src.shape[0] < 3:
        return np.eye(4, dtype=np.float64)
    src = src.astype(np.float64)
    ref = ref.astype(np.float64)
    if weights is None:
        weights = np.ones(src.shape[0], dtype=np.float64)
    weights = np.maximum(weights.astype(np.float64), 1e-8)
    weights = weights / np.sum(weights)
    src_centroid = np.sum(src * weights[:, None], axis=0)
    ref_centroid = np.sum(ref * weights[:, None], axis=0)
    src_centered = src - src_centroid
    ref_centered = ref - ref_centroid
    cov = src_centered.T @ (ref_centered * weights[:, None])
    u, _, vt = np.linalg.svd(cov)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    t = ref_centroid - r @ src_centroid
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = r
    transform[:3, 3] = t
    return transform


def compute_metrics_from_npz(
    npz_path: Path,
    retained_positions: Sequence[int] | None,
    candidate_count: int | None = None,
    use_model_transform: bool = False,
    acceptance_radius: float = 0.1,
) -> Dict[str, object]:
    data = np.load(npz_path, allow_pickle=False)
    pair_id = str(data["pair_id"])
    src = data["src_corr_points"].astype(np.float64)
    ref = data["ref_corr_points"].astype(np.float64)
    scores = data["raw_correspondence_scores"].astype(np.float64)
    gt = data["ground_truth_transform"].astype(np.float64)
    if retained_positions is None:
        idx = np.arange(src.shape[0], dtype=np.int64)
    else:
        idx = np.asarray(list(retained_positions), dtype=np.int64)
    idx = idx[(idx >= 0) & (idx < src.shape[0])]
    src_ret = src[idx]
    ref_ret = ref[idx]
    scores_ret = scores[idx] if scores.shape[0] == src.shape[0] else np.ones(idx.shape[0], dtype=np.float64)
    if use_model_transform and "estimated_transform" in data:
        est = data["estimated_transform"].astype(np.float64)
    else:
        est = estimate_transform(src_ret, ref_ret, scores_ret)
    num_matches = int(src_ret.shape[0])
    if num_matches > 0:
        src_h = np.concatenate([src_ret, np.ones((num_matches, 1))], axis=1)
        aligned = (gt @ src_h.T).T[:, :3]
        dist = np.linalg.norm(aligned - ref_ret, axis=1)
        num_inliers = int(np.sum(dist < acceptance_radius))
        ir = float(num_inliers / num_matches)
    else:
        num_inliers = 0
        ir = 0.0
    rre = rotation_error_deg(gt, est)
    rte = translation_error(gt, est)
    total = int(candidate_count if candidate_count is not None else src.shape[0])
    reduction = 1.0 - (num_matches / max(1, total))
    return {
        "pair_id": pair_id,
        "PIR": "NA",
        "PIR_proxy": "NA",
        "FMR_pair_success": bool(ir > 0.05),
        "IR": ir,
        "RR_pair_success": bool(rre < 15.0 and rte < 0.3),
        "RRE": rre,
        "RTE": rte,
        "num_matches": num_matches,
        "num_inliers": num_inliers,
        "candidate_reduction": reduction,
        "metric_status": "ok",
    }


def summarize(rows: Iterable[Dict[str, object]], method: str) -> Dict[str, object]:
    rows = list(rows)
    if not rows:
        return {"method": method, "num_pairs": 0}
    return {
        "method": method,
        "num_pairs": len(rows),
        "PIR": "NA",
        "PIR_proxy": "NA",
        "FMR": mean(1.0 if row.get("FMR_pair_success") else 0.0 for row in rows),
        "IR": mean(float(row.get("IR", 0.0)) for row in rows),
        "RR": mean(1.0 if row.get("RR_pair_success") else 0.0 for row in rows),
        "RRE": mean(float(row.get("RRE", 0.0)) for row in rows),
        "RTE": mean(float(row.get("RTE", 0.0)) for row in rows),
        "num_matches": mean(float(row.get("num_matches", 0.0)) for row in rows),
        "num_inliers": mean(float(row.get("num_inliers", 0.0)) for row in rows),
        "candidate_reduction": mean(float(row.get("candidate_reduction", 0.0)) for row in rows),
    }


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0

