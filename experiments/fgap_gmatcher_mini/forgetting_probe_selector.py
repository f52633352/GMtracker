from typing import Dict, List

import numpy as np


def _select_diverse(indices: np.ndarray, scores: np.ndarray, coords: np.ndarray | None, budget: int) -> List[int]:
    if budget <= 0 or len(indices) == 0:
        return []
    chosen: List[int] = []
    for idx in indices:
        if len(chosen) >= budget:
            break
        if coords is None or len(chosen) == 0:
            chosen.append(int(idx))
            continue
        p = coords[int(idx)]
        existing = coords[np.asarray(chosen, dtype=np.int64)]
        d = np.linalg.norm(existing - p, axis=1)
        if float(np.min(d)) > 8.0 or len(chosen) < max(1, budget // 2):
            chosen.append(int(idx))
    if len(chosen) < budget:
        for idx in indices:
            if int(idx) not in chosen:
                chosen.append(int(idx))
            if len(chosen) >= budget:
                break
    return chosen


def select_node_probe_targets(
    graph,
    node_importance_prior,
    budget,
    uncertainty=None,
    diversity: bool = True,
) -> Dict[str, object]:
    score = np.asarray(node_importance_prior, dtype=np.float64).copy()
    if uncertainty is not None and len(uncertainty) == len(score):
        score = 0.75 * score + 0.25 * np.asarray(uncertainty, dtype=np.float64)
    order = np.argsort(-score, kind="mergesort")
    coords = None
    if diversity:
        coords = np.concatenate([graph.keypoints0, graph.keypoints1], axis=0)
    chosen = _select_diverse(order, score, coords, int(budget))
    return {
        "node_probe_targets": chosen,
        "probe_budget_nodes": int(budget),
        "selection_mode": "importance_guided_budgeted_diverse" if diversity else "importance_guided_budgeted",
    }


def select_edge_probe_targets(
    graph,
    edge_importance_prior,
    budget,
    uncertainty=None,
    diversity: bool = True,
) -> Dict[str, object]:
    score = np.asarray(edge_importance_prior, dtype=np.float64).copy()
    if uncertainty is not None and len(uncertainty) == len(score):
        score = 0.75 * score + 0.25 * np.asarray(uncertainty, dtype=np.float64)
    order = np.argsort(-score, kind="mergesort")
    chosen = [int(x) for x in order[: max(0, int(budget))]]
    return {
        "edge_probe_targets": chosen,
        "probe_budget_edges": int(budget),
        "selection_mode": "importance_guided_budgeted_diverse" if diversity else "importance_guided_budgeted",
    }


def select_forgetting_probe_targets(
    node_importance_prior: np.ndarray,
    edge_importance_prior: np.ndarray,
    probe_budget_nodes: int,
    probe_budget_edges: int,
    ambiguity_prior: np.ndarray | None = None,
) -> Dict[str, object]:
    node_score = np.asarray(node_importance_prior, dtype=np.float64).copy()
    if ambiguity_prior is not None and len(ambiguity_prior) == len(node_score):
        node_score = 0.75 * node_score + 0.25 * np.asarray(ambiguity_prior, dtype=np.float64)
    edge_score = np.asarray(edge_importance_prior, dtype=np.float64)
    node_probe_targets = np.argsort(-node_score, kind="mergesort")[: max(0, int(probe_budget_nodes))]
    edge_probe_targets = np.argsort(-edge_score, kind="mergesort")[: max(0, int(probe_budget_edges))]
    return {
        "node_probe_targets": node_probe_targets.astype(int).tolist(),
        "edge_probe_targets": edge_probe_targets.astype(int).tolist(),
        "probe_budget_nodes": int(probe_budget_nodes),
        "probe_budget_edges": int(probe_budget_edges),
        "selection_mode": "importance_guided_budgeted",
    }
