from __future__ import annotations

from typing import Dict, List

import numpy as np


def local_geometric_importance(graph: Dict[str, object]) -> np.ndarray:
    ref = np.asarray(graph["ref_corr_points"], dtype=np.float64)
    src = np.asarray(graph["src_corr_points"], dtype=np.float64)
    scores = np.asarray(graph["candidate_score"], dtype=np.float64)
    if ref.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    ref_center = np.linalg.norm(ref - ref.mean(axis=0, keepdims=True), axis=1)
    src_center = np.linalg.norm(src - src.mean(axis=0, keepdims=True), axis=1)
    spread = normalize(ref_center + src_center)
    return normalize(0.6 * normalize(scores) + 0.4 * spread)


def diffusion_forget(graph: Dict[str, object], importance: np.ndarray) -> Dict[str, object]:
    ref = np.asarray(graph["ref_corr_points"], dtype=np.float64)
    src = np.asarray(graph["src_corr_points"], dtype=np.float64)
    if ref.shape[0] == 0:
        shift = np.empty((0, 3))
    else:
        scale = (1.0 - normalize(importance))[:, None]
        ref_mean = ref.mean(axis=0, keepdims=True)
        src_mean = src.mean(axis=0, keepdims=True)
        shift = 0.015 * scale * ((ref_mean - ref) + (src_mean - src)) / 2.0
    forgotten_ref = ref + shift
    forgotten_src = src - shift
    clean_scores = np.asarray(graph["candidate_score"], dtype=np.float64)
    forgotten_geom = 1.0 / (1.0 + np.linalg.norm(forgotten_ref - forgotten_src, axis=1))
    forgotten_scores = normalize(0.7 * clean_scores + 0.3 * normalize(forgotten_geom))
    return {
        "forgotten_ref": forgotten_ref,
        "forgotten_src": forgotten_src,
        "forgotten_scores": forgotten_scores,
        "mean_shift": float(np.linalg.norm(shift, axis=1).mean()) if shift.size else 0.0,
        "finite": bool(np.isfinite(forgotten_scores).all()),
    }


def edge_forget(graph: Dict[str, object], importance: np.ndarray) -> Dict[str, object]:
    scores = np.asarray(graph["candidate_score"], dtype=np.float64)
    if scores.size == 0:
        return {"edge_mask": np.empty(0, dtype=bool), "edge_forgotten_scores": scores, "drop_fraction": 0.0}
    threshold = np.quantile(importance, 0.25)
    edge_mask = importance >= threshold
    edge_scores = scores.copy()
    edge_scores[~edge_mask] *= 0.5
    return {
        "edge_mask": edge_mask,
        "edge_forgotten_scores": normalize(edge_scores),
        "drop_fraction": float(1.0 - edge_mask.mean()),
    }


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-12:
        return np.ones_like(values) * 0.5
    return (values - lo) / (hi - lo)


def forgetting_audits(graphs: List[Dict[str, object]], importances: Dict[str, np.ndarray]):
    node_rows = []
    edge_rows = []
    forgotten = {}
    for graph in graphs:
        pair_id = str(graph["pair_id"])
        imp = importances[pair_id]
        node = diffusion_forget(graph, imp)
        edge = edge_forget(graph, imp)
        forgotten[pair_id] = {"node": node, "edge": edge}
        node_rows.append(
            {
                "pair_id": pair_id,
                "node_embedding_source": "GEOTRANSFORMER_CORRESPONDENCE_SURROGATE",
                "diffusion_forgetting_used": True,
                "finite": node["finite"],
                "mean_shift": node["mean_shift"],
            }
        )
        edge_rows.append(
            {
                "pair_id": pair_id,
                "edge_forgetting_used": True,
                "drop_fraction": edge["drop_fraction"],
                "retained_edge_fraction": 1.0 - edge["drop_fraction"],
            }
        )
    return forgotten, node_rows, edge_rows
