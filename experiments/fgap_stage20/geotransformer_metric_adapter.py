from __future__ import annotations

import math
from typing import Dict, Iterable, List

import numpy as np


def rotation_error_deg(gt: np.ndarray, pred: np.ndarray) -> float:
    r_gt = gt[:3, :3]
    r_pr = pred[:3, :3]
    trace = np.trace(r_pr.T @ r_gt)
    value = (trace - 1.0) / 2.0
    value = max(-1.0, min(1.0, float(value)))
    return float(math.degrees(math.acos(value)))


def translation_error(gt: np.ndarray, pred: np.ndarray) -> float:
    return float(np.linalg.norm(gt[:3, 3] - pred[:3, 3]))


def compute_pair_metrics(pair_output: Dict[str, object], acceptance_radius: float = 0.1) -> Dict[str, object]:
    pair_id = str(pair_output.get("pair_id", ""))
    gt = np.asarray(pair_output["transform"], dtype=np.float64)
    est = np.asarray(pair_output["estimated_transform"], dtype=np.float64)
    ref_corr = np.asarray(pair_output.get("ref_corr_points", np.empty((0, 3))), dtype=np.float64)
    src_corr = np.asarray(pair_output.get("src_corr_points", np.empty((0, 3))), dtype=np.float64)

    num_matches = int(min(ref_corr.shape[0], src_corr.shape[0]))
    if num_matches > 0:
        src_h = np.concatenate([src_corr[:num_matches], np.ones((num_matches, 1))], axis=1)
        aligned = (gt @ src_h.T).T[:, :3]
        distances = np.linalg.norm(aligned - ref_corr[:num_matches], axis=1)
        num_inliers = int(np.sum(distances < acceptance_radius))
        ir = float(num_inliers / num_matches)
    else:
        num_inliers = 0
        ir = 0.0

    rre = rotation_error_deg(gt, est)
    rte = translation_error(gt, est)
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
        "metric_status": "ok",
        "metric_notes": "GeoTransformer smoke; exact PIR labels unavailable; IR/FMR/RR from output correspondences and Stage6 transform.",
    }


def summarize_metrics(rows: Iterable[Dict[str, object]]) -> Dict[str, object]:
    rows = list(rows)
    if not rows:
        return {
            "num_pairs": 0,
            "PIR": "NA",
            "PIR_proxy": "NA",
            "FMR": "NA",
            "IR": "NA",
            "RR": "NA",
            "RRE": "NA",
            "RTE": "NA",
        }
    return {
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
    }


def mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return float("nan")
    return float(sum(values) / len(values))
