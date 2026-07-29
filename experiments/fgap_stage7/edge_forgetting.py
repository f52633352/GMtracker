from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.fgap_stage1.sensitivity_metrics import has_nan_inf, minmax_normalize
from experiments.fgap_stage7.llm_guided_fgap import (
    assign_with_mask,
    assignment_agreement,
    component_cost,
    proxy_node_scores,
    run_method,
    strategy_mask,
    topk_mask,
)
from experiments.fgap_stage7.student_guided_fgap import _edge_rows_from_base, _probability


def _softmax(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr
    arr = arr - np.max(arr)
    exp = np.exp(arr)
    denom = np.sum(exp)
    return exp / max(denom, 1e-12)


def _js_divergence(a: np.ndarray, b: np.ndarray) -> float:
    p = np.clip(_softmax(a), 1e-12, 1.0)
    q = np.clip(_softmax(b), 1e-12, 1.0)
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def _perturb_edge(score_map: np.ndarray, src_idx: int, tgt_idx: int, operator: str, seed: int) -> np.ndarray:
    perturbed = np.asarray(score_map, dtype=np.float64).copy()
    if perturbed.size == 0:
        return perturbed
    if operator == "edge_drop":
        perturbed[src_idx, tgt_idx] = float(np.min(perturbed))
    elif operator == "edge_mean_mask":
        perturbed[src_idx, tgt_idx] = float(np.mean(perturbed))
    elif operator == "edge_gaussian_noise":
        rng = np.random.RandomState(int(seed) + int(src_idx) * 1009 + int(tgt_idx) * 9173)
        sigma = max(1e-6, float(np.std(perturbed)) * 0.10)
        perturbed[src_idx, tgt_idx] = float(perturbed[src_idx, tgt_idx] + rng.normal(0.0, sigma))
    else:
        raise ValueError(f"Unknown edge forgetting operator: {operator}")
    return perturbed


def edge_priority_matrix(
    base,
    summary: Optional[Dict[str, object]],
    student_models: Optional[Dict[str, object]] = None,
) -> np.ndarray:
    affinity = np.asarray(base.affinity, dtype=np.float64)
    n_src, n_tgt = affinity.shape
    src_proxy, tgt_proxy = proxy_node_scores(affinity, base.iou_matrix)
    row_sorted = np.sort(affinity, axis=1)
    col_sorted = np.sort(affinity, axis=0)
    src_margin = row_sorted[:, -1] - (row_sorted[:, -2] if n_tgt > 1 else 0.0)
    tgt_margin = col_sorted[-1, :] - (col_sorted[-2, :] if n_src > 1 else 0.0)
    src_margin_risk = 1.0 - minmax_normalize(src_margin)
    tgt_margin_risk = 1.0 - minmax_normalize(tgt_margin)
    aff_norm = minmax_normalize(affinity.reshape(-1)).reshape(affinity.shape)
    ambiguity = 1.0 - np.abs(aff_norm - 0.5) * 2.0
    degree_risk = np.zeros_like(affinity)
    candidate_mask = topk_mask(affinity, 2)
    src_degree = candidate_mask.sum(axis=1)
    tgt_degree = candidate_mask.sum(axis=0)
    for i in range(n_src):
        for j in range(n_tgt):
            degree_risk[i, j] = 0.5 * (1.0 / max(1.0, float(src_degree[i]))) + 0.5 * (1.0 / max(1.0, float(tgt_degree[j])))
    priority = (
        0.30 * src_margin_risk[:, None]
        + 0.30 * tgt_margin_risk[None, :]
        + 0.15 * minmax_normalize(src_proxy)[:, None]
        + 0.15 * minmax_normalize(tgt_proxy)[None, :]
        + 0.05 * minmax_normalize(ambiguity.reshape(-1)).reshape(affinity.shape)
        + 0.05 * minmax_normalize(degree_risk.reshape(-1)).reshape(affinity.shape)
    )
    if student_models and "edge" in student_models and summary is not None:
        edge_rows = _edge_rows_from_base(base, summary)
        edge_probs = _probability(student_models.get("edge", {}), edge_rows)
        student = np.zeros_like(affinity)
        for row, prob in zip(edge_rows, edge_probs):
            student[int(row["src_idx"]), int(row["tgt_idx"])] = float(prob)
        priority = 0.70 * priority + 0.30 * minmax_normalize(student.reshape(-1)).reshape(affinity.shape)
    return np.nan_to_num(priority, nan=0.0, posinf=0.0, neginf=0.0)


def select_edge_probes(priority: np.ndarray, max_edge_probes: int) -> List[Tuple[int, int]]:
    entries = [
        (int(i), int(j), float(priority[i, j]))
        for i in range(priority.shape[0])
        for j in range(priority.shape[1])
    ]
    entries.sort(key=lambda item: (-item[2], item[0], item[1]))
    return [(i, j) for i, j, _ in entries[: max(0, int(max_edge_probes))]]


def compute_edge_sensitivity(
    base,
    edge_probes: Sequence[Tuple[int, int]],
    operator: str = "edge_mean_mask",
) -> Tuple[np.ndarray, List[Dict[str, object]], Counter]:
    clean_assignment = [tuple(map(int, row)) for row in np.asarray(base.baseline_assignment)]
    full_mask = np.ones_like(base.score_map, dtype=bool)
    rows: List[Dict[str, object]] = []
    sens = np.zeros_like(base.score_map, dtype=np.float64)
    counts: Counter = Counter()
    for src_idx, tgt_idx in edge_probes:
        perturbed = _perturb_edge(base.score_map, int(src_idx), int(tgt_idx), operator, int(base.frame))
        assignment, repair_count = assign_with_mask(perturbed, base.affinity, full_mask)
        score_l1 = float(np.mean(np.abs(np.asarray(base.score_map) - perturbed)))
        score_js = _js_divergence(base.score_map, perturbed)
        changed = 1.0 - assignment_agreement(clean_assignment, assignment)
        sensitivity = float(score_l1 + score_js + changed)
        sens[int(src_idx), int(tgt_idx)] = sensitivity
        counts.update(["edge_score_perturb"])
        rows.append(
            {
                "case_id": base.case_id,
                "sequence": base.sequence,
                "frame": int(base.frame),
                "src_idx": int(src_idx),
                "tgt_idx": int(tgt_idx),
                "operator": operator,
                "score_l1": score_l1,
                "score_js": score_js,
                "assignment_changed_frac": changed,
                "edge_sensitivity": sensitivity,
                "repair_count": int(repair_count),
            }
        )
    if np.max(sens) > 0:
        sens = minmax_normalize(sens.reshape(-1)).reshape(sens.shape)
    return sens, rows, counts


def score_from_sensitivity(
    base,
    src_sens: Optional[np.ndarray] = None,
    tgt_sens: Optional[np.ndarray] = None,
    edge_sens: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    beta_n: float = 0.5,
    beta_e: float = 0.25,
    gamma: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    aff = minmax_normalize(np.asarray(base.affinity, dtype=np.float64).reshape(-1)).reshape(base.affinity.shape)
    if src_sens is None:
        src_sens = np.zeros((base.affinity.shape[0],), dtype=np.float64)
    if tgt_sens is None:
        tgt_sens = np.zeros((base.affinity.shape[1],), dtype=np.float64)
    if edge_sens is None:
        edge_sens = np.zeros_like(base.affinity, dtype=np.float64)
    src_norm = minmax_normalize(np.asarray(src_sens, dtype=np.float64))
    tgt_norm = minmax_normalize(np.asarray(tgt_sens, dtype=np.float64))
    node_pair = 0.5 * src_norm[:, None] + 0.5 * tgt_norm[None, :]
    edge_norm = minmax_normalize(np.asarray(edge_sens, dtype=np.float64).reshape(-1)).reshape(base.affinity.shape)
    if base.iou_matrix is not None and np.asarray(base.iou_matrix).shape == aff.shape:
        motion = minmax_normalize(np.asarray(base.iou_matrix, dtype=np.float64).reshape(-1)).reshape(aff.shape)
    else:
        motion = np.zeros_like(aff)
    score = alpha * aff + beta_n * node_pair + beta_e * edge_norm + gamma * motion
    return node_pair, edge_norm, motion, np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)


def evaluate_sensitivity_mask(
    method: str,
    base,
    score: np.ndarray,
    frozen_assignments: Sequence[Tuple[int, int]],
    full_assignments: Sequence[Tuple[int, int]],
    k: int,
    probe_count_node: int,
    probe_count_edge: int,
    graphnet_calls: int,
    scs_calls: int = 0,
) -> Dict[str, object]:
    mask, final_k, fallback = strategy_mask("adaptive_k", score, base.affinity, base.iou_matrix, k, max_k=4)
    mask = mask | topk_mask(base.affinity, k) | topk_mask(base.iou_matrix, k)
    assignments, repair_count = assign_with_mask(base.score_map, base.affinity, mask)
    full_cost = float((mask.shape[0] ** 3) * (mask.shape[1] ** 3)) if mask.size else 1.0
    comp_cost = component_cost(mask)
    has_nan, has_inf = has_nan_inf(score, base.affinity, base.score_map)
    return {
        "method": method,
        "case_id": base.case_id,
        "sequence": base.sequence,
        "frame": int(base.frame),
        "candidate_before": int(mask.shape[0] * mask.shape[1]),
        "candidate_after": int(mask.sum()),
        "candidate_reduction": float(1.0 - int(mask.sum()) / max(1, mask.shape[0] * mask.shape[1])),
        "component_cost_reduction": float(1.0 - comp_cost / full_cost) if full_cost else 0.0,
        "agreement_with_full": assignment_agreement(assignments, full_assignments),
        "agreement_with_frozen_fgap": assignment_agreement(assignments, frozen_assignments),
        "assignment_count": int(len(assignments)),
        "probe_count_node": int(probe_count_node),
        "probe_count_edge": int(probe_count_edge),
        "graphnet_call_count": int(graphnet_calls),
        "scs_call_count": int(scs_calls),
        "fallback_rate": float(bool(fallback)),
        "repair_rate": float(bool(repair_count)),
        "invariant_pass_rate": float(not has_nan and not has_inf),
        "has_nan": bool(has_nan),
        "has_inf": bool(has_inf),
        "final_k": int(final_k),
        "assignments": assignments,
        "mask": mask,
    }


def node_sensitivity_result(base, proxy_src, proxy_tgt, probe_budget_nodes, checkpoint_dir, k, sensitivity_cache):
    return run_method(
        "fgap_no_llm",
        base,
        {},
        proxy_src,
        proxy_tgt,
        probe_budget_nodes,
        operator="mean_mask",
        checkpoint_dir=checkpoint_dir,
        k=k,
        delta=0.0,
        sensitivity_cache=sensitivity_cache,
    )
