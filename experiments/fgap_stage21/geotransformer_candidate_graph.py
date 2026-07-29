from __future__ import annotations

from typing import Dict, List

import numpy as np


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        return scores
    finite = np.isfinite(scores)
    if not finite.all():
        scores = np.where(finite, scores, 0.0)
    lo = float(scores.min())
    hi = float(scores.max())
    if hi - lo < 1e-12:
        return np.ones_like(scores) * 0.5
    return (scores - lo) / (hi - lo)


def build_candidate_graph(pair_output: Dict[str, object], pair_metric: Dict[str, object]) -> Dict[str, object]:
    ref = np.asarray(pair_output["ref_corr_points"], dtype=np.float64)
    src = np.asarray(pair_output["src_corr_points"], dtype=np.float64)
    scores = normalize_scores(np.asarray(pair_output.get("corr_scores", np.ones(ref.shape[0])), dtype=np.float64))
    n = int(min(ref.shape[0], src.shape[0], scores.shape[0]))
    ref = ref[:n]
    src = src[:n]
    scores = scores[:n]
    if n > 1:
        src_dist = np.linalg.norm(src[1:] - src[:-1], axis=1)
        ref_dist = np.linalg.norm(ref[1:] - ref[:-1], axis=1)
        geom_residual = np.abs(src_dist - ref_dist)
        geom_consistency = 1.0 / (1.0 + np.concatenate([[0.0], geom_residual]))
    else:
        geom_consistency = np.ones(n, dtype=np.float64)
    candidate_score = 0.7 * scores + 0.3 * normalize_scores(geom_consistency)
    return {
        "pair_id": pair_output["pair_id"],
        "ref_corr_points": ref,
        "src_corr_points": src,
        "corr_scores": scores,
        "candidate_score": candidate_score,
        "estimated_transform": np.asarray(pair_output["estimated_transform"], dtype=np.float64),
        "transform": np.asarray(pair_output["transform"], dtype=np.float64),
        "baseline_metric": pair_metric,
    }


def graph_stats(graphs: List[Dict[str, object]]) -> List[Dict[str, object]]:
    rows = []
    for graph in graphs:
        scores = np.asarray(graph["corr_scores"])
        metric = graph["baseline_metric"]
        n = int(scores.shape[0])
        rows.append(
            {
                "pair_id": graph["pair_id"],
                "source_points": int(np.asarray(graph["src_corr_points"]).shape[0]),
                "target_points": int(np.asarray(graph["ref_corr_points"]).shape[0]),
                "correspondences": n,
                "mean_confidence": float(scores.mean()) if n else 0.0,
                "geometric_edge_count": max(0, n - 1),
                "candidate_graph_density": 1.0,
                "num_inliers": metric.get("num_inliers", 0),
                "baseline_IR": metric.get("IR", 0),
                "baseline_FMR_success": metric.get("FMR_pair_success", False),
                "baseline_RR_success": metric.get("RR_pair_success", False),
                "baseline_RRE": metric.get("RRE", ""),
                "baseline_RTE": metric.get("RTE", ""),
            }
        )
    return rows
