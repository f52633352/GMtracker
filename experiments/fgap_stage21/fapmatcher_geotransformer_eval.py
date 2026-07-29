from __future__ import annotations

import math
from typing import Dict, Iterable, List

import numpy as np


def estimate_transform(src: np.ndarray, ref: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    if src.shape[0] < 3:
        return np.eye(4)
    if weights is None:
        weights = np.ones(src.shape[0], dtype=np.float64)
    weights = np.maximum(weights.astype(np.float64), 1e-6)
    weights = weights / weights.sum()
    src_cent = (src * weights[:, None]).sum(axis=0)
    ref_cent = (ref * weights[:, None]).sum(axis=0)
    src_c = src - src_cent
    ref_c = ref - ref_cent
    h = src_c.T @ (ref_c * weights[:, None])
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    t = ref_cent - r @ src_cent
    transform = np.eye(4)
    transform[:3, :3] = r
    transform[:3, 3] = t
    return transform


def rotation_error_deg(gt: np.ndarray, pred: np.ndarray) -> float:
    val = (np.trace(pred[:3, :3].T @ gt[:3, :3]) - 1.0) / 2.0
    val = max(-1.0, min(1.0, float(val)))
    return float(math.degrees(math.acos(val)))


def evaluate_selection(graph: Dict[str, object], selected: np.ndarray, method: str, candidate_reduction: float) -> Dict[str, object]:
    ref = np.asarray(graph["ref_corr_points"], dtype=np.float64)
    src = np.asarray(graph["src_corr_points"], dtype=np.float64)
    scores = np.asarray(graph["candidate_score"], dtype=np.float64)
    gt = np.asarray(graph["transform"], dtype=np.float64)
    if selected.size == 0:
        selected = np.arange(min(3, ref.shape[0]))
    est = estimate_transform(src[selected], ref[selected], scores[selected])
    src_h = np.concatenate([src[selected], np.ones((selected.size, 1))], axis=1)
    aligned = (gt @ src_h.T).T[:, :3]
    dist = np.linalg.norm(aligned - ref[selected], axis=1)
    inliers = int(np.sum(dist < 0.1))
    ir = float(inliers / max(1, selected.size))
    rre = rotation_error_deg(gt, est)
    rte = float(np.linalg.norm(gt[:3, 3] - est[:3, 3]))
    return {
        "pair_id": graph["pair_id"],
        "method": method,
        "PIR": "NA",
        "PIR_proxy": "NA",
        "FMR_pair_success": bool(ir > 0.05),
        "IR": ir,
        "RR_pair_success": bool(rre < 15.0 and rte < 0.3),
        "RRE": rre,
        "RTE": rte,
        "num_matches": int(selected.size),
        "num_inliers": inliers,
        "candidate_reduction": candidate_reduction,
    }


def summarize(rows: Iterable[Dict[str, object]]) -> Dict[str, object]:
    rows = list(rows)
    if not rows:
        return {}
    return {
        "method": rows[0]["method"],
        "num_pairs": len(rows),
        "PIR": "NA",
        "PIR_proxy": "NA",
        "FMR": mean(1.0 if row["FMR_pair_success"] else 0.0 for row in rows),
        "IR": mean(float(row["IR"]) for row in rows),
        "RR": mean(1.0 if row["RR_pair_success"] else 0.0 for row in rows),
        "RRE": mean(float(row["RRE"]) for row in rows),
        "RTE": mean(float(row["RTE"]) for row in rows),
        "num_matches": mean(float(row["num_matches"]) for row in rows),
        "num_inliers": mean(float(row["num_inliers"]) for row in rows),
        "candidate_reduction": mean(float(row.get("candidate_reduction", 0.0)) for row in rows),
    }


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0
