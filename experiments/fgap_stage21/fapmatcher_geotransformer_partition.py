from __future__ import annotations

from typing import Dict, List

import numpy as np

from fapmatcher_geotransformer_eval import evaluate_selection, summarize


def select_candidates(
    graph: Dict[str, object],
    sensitivity: np.ndarray,
    reduction_target: float,
    anchor_policy: str,
    sensitivity_keep_weight: float,
    patch_protect: float,
    overlap_penalty: float,
) -> np.ndarray:
    scores = np.asarray(graph["candidate_score"], dtype=np.float64)
    n = scores.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64)
    keep_count = max(3, int(round(n * (1.0 - reduction_target))))
    if anchor_policy == "top50":
        anchor_q = 0.50
    elif anchor_policy == "top75":
        anchor_q = 0.75
    else:
        anchor_q = 0.90
    anchor_count = max(3, int(round(n * anchor_q)))
    anchor_idx = np.argsort(-scores)[:anchor_count]
    geom_penalty = np.zeros(n, dtype=np.float64)
    ref = np.asarray(graph["ref_corr_points"], dtype=np.float64)
    if n > 1:
        order = np.argsort(ref[:, 0])
        geom_penalty[order[1:]] = np.linalg.norm(ref[order[1:]] - ref[order[:-1]], axis=1)
        geom_penalty = normalize(1.0 / (1.0 + geom_penalty))
    corrected = scores + sensitivity_keep_weight * sensitivity + patch_protect * np.isin(np.arange(n), anchor_idx) - overlap_penalty * geom_penalty
    selected = set(anchor_idx.tolist())
    for idx in np.argsort(-corrected):
        selected.add(int(idx))
        if len(selected) >= keep_count:
            break
    selected_arr = np.array(sorted(selected), dtype=np.int64)
    if selected_arr.size > keep_count:
        selected_arr = selected_arr[np.argsort(-corrected[selected_arr])[:keep_count]]
    return selected_arr


def normalize(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-12:
        return np.ones_like(values) * 0.5
    return (values - lo) / (hi - lo)


def run_partition_search(graphs: List[Dict[str, object]], sensitivities: Dict[str, np.ndarray]):
    configs = []
    for reduction in [0.10, 0.25, 0.40, 0.50]:
        for anchor in ["top50", "top75", "top90"]:
            for sw in [0.5, 1.0, 2.0]:
                for pp in [0.0, 0.25, 0.5]:
                    for op in [0.0, 0.1, 0.25]:
                        configs.append((reduction, anchor, sw, pp, op))
    rows = []
    best = None
    best_pair_rows = []
    for reduction, anchor, sw, pp, op in configs:
        pair_rows = []
        for graph in graphs:
            sens = sensitivities[str(graph["pair_id"])]
            selected = select_candidates(graph, sens, reduction, anchor, sw, pp, op)
            actual_reduction = 1.0 - selected.size / max(1, np.asarray(graph["candidate_score"]).shape[0])
            pair_rows.append(evaluate_selection(graph, selected, "FAPMatcher-GeoTransformer CPU-smoke", actual_reduction))
        summary = summarize(pair_rows)
        row = {
            "candidate_reduction_target": reduction,
            "anchor_policy": anchor,
            "sensitivity_keep_weight": sw,
            "patch_protect": pp,
            "overlap_penalty": op,
            **summary,
        }
        rows.append(row)
        key = (summary["RR"], summary["IR"], summary["FMR"], -summary["RRE"], -summary["RTE"], summary["candidate_reduction"])
        if best is None or key > best[0]:
            best = (key, row)
            best_pair_rows = pair_rows
    return rows, best[1], best_pair_rows
