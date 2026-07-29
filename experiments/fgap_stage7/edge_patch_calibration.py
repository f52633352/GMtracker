import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from experiments.fgap_stage1.sensitivity_metrics import has_nan_inf, minmax_normalize
from experiments.fgap_stage2.mot_pairwise_dataset import bbox_iou_matrix
from experiments.fgap_stage7.llm_guided_fgap import (
    assign_with_mask,
    assignment_agreement,
    component_cost,
    strategy_mask,
    topk_mask,
)
from experiments.fgap_stage7.patch_overlap_penalty import normalized_probability, overlap_penalty_matrix


def mean(values: Iterable[object]) -> float:
    vals = []
    for value in values:
        try:
            fval = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval):
            vals.append(fval)
    return float(np.mean(vals)) if vals else 0.0


def rank_percentile(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    flat = arr.reshape(-1)
    if flat.size == 0:
        return arr.copy()
    order = np.argsort(flat, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(flat.size, dtype=np.float64)
    denom = max(1.0, float(flat.size - 1))
    return (ranks / denom).reshape(arr.shape)


def normalize_graph(values: np.ndarray, mode: str) -> np.ndarray:
    if mode == "rank_percentile":
        return rank_percentile(values)
    return minmax_normalize(np.asarray(values, dtype=np.float64).reshape(-1)).reshape(np.asarray(values).shape)


def incident_edge_aggregate(edge_sens: np.ndarray, mode: str, top_k: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    edge = np.asarray(edge_sens, dtype=np.float64)
    if edge.size == 0:
        return np.zeros((edge.shape[0],)), np.zeros((edge.shape[1],))
    if mode == "max":
        return np.max(edge, axis=1), np.max(edge, axis=0)
    if mode == "topk_mean":
        k_row = max(1, min(int(top_k), edge.shape[1]))
        k_col = max(1, min(int(top_k), edge.shape[0]))
        src = np.mean(np.sort(edge, axis=1)[:, -k_row:], axis=1)
        tgt = np.mean(np.sort(edge, axis=0)[-k_col:, :], axis=0)
        return src, tgt
    return np.mean(edge, axis=1), np.mean(edge, axis=0)


def calibrated_score(
    base,
    src_sens: np.ndarray,
    tgt_sens: np.ndarray,
    edge_sens: np.ndarray,
    beta_n: float,
    beta_e: float,
    edge_aggregation: str,
    normalization: str,
    alpha: float = 1.0,
    gamma: float = 0.25,
) -> Tuple[np.ndarray, Dict[str, float]]:
    aff = normalize_graph(np.asarray(base.affinity, dtype=np.float64), normalization)
    src_node = normalize_graph(np.asarray(src_sens, dtype=np.float64), normalization)
    tgt_node = normalize_graph(np.asarray(tgt_sens, dtype=np.float64), normalization)
    node_pair = 0.5 * src_node[:, None] + 0.5 * tgt_node[None, :]

    direct_edge = normalize_graph(np.asarray(edge_sens, dtype=np.float64), normalization)
    src_edge, tgt_edge = incident_edge_aggregate(direct_edge, edge_aggregation, top_k=3)
    src_edge = normalize_graph(src_edge, normalization)
    tgt_edge = normalize_graph(tgt_edge, normalization)
    edge_pair = 0.5 * direct_edge + 0.25 * src_edge[:, None] + 0.25 * tgt_edge[None, :]
    edge_pair = normalize_graph(edge_pair, normalization)

    if base.iou_matrix is not None and np.asarray(base.iou_matrix).shape == aff.shape:
        motion = normalize_graph(np.asarray(base.iou_matrix, dtype=np.float64), normalization)
    else:
        motion = np.zeros_like(aff)
    score = alpha * aff + float(beta_n) * node_pair + float(beta_e) * edge_pair + float(gamma) * motion
    score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
    return score, {
        "mean_node_pair": float(np.mean(node_pair)) if node_pair.size else 0.0,
        "mean_edge_pair": float(np.mean(edge_pair)) if edge_pair.size else 0.0,
        "mean_motion": float(np.mean(motion)) if motion.size else 0.0,
    }


def square_iou(boxes: np.ndarray) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    return np.asarray(bbox_iou_matrix(arr, arr), dtype=np.float64)


def margin_trigger_mask(base, threshold: float = 0.05) -> np.ndarray:
    affinity = np.asarray(base.affinity, dtype=np.float64)
    n_src, n_tgt = affinity.shape
    row_sorted = np.sort(affinity, axis=1)
    col_sorted = np.sort(affinity, axis=0)
    src_margin = row_sorted[:, -1] - (row_sorted[:, -2] if n_tgt > 1 else 0.0)
    tgt_margin = col_sorted[-1, :] - (col_sorted[-2, :] if n_src > 1 else 0.0)
    return (src_margin[:, None] < float(threshold)) | (tgt_margin[None, :] < float(threshold))


def overlap_trigger_mask(src_bboxes: np.ndarray, tgt_bboxes: np.ndarray, shape: Tuple[int, int], threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    osrc = square_iou(src_bboxes)
    otgt = square_iou(tgt_bboxes)
    if osrc.shape[0] == osrc.shape[1] and osrc.size:
        np.fill_diagonal(osrc, 0.0)
    if otgt.shape[0] == otgt.shape[1] and otgt.size:
        np.fill_diagonal(otgt, 0.0)
    src_high = np.max(osrc, axis=1) > float(threshold) if osrc.size else np.zeros((shape[0],), dtype=bool)
    tgt_high = np.max(otgt, axis=1) > float(threshold) if otgt.size else np.zeros((shape[1],), dtype=bool)
    return src_high[:, None] | tgt_high[None, :], osrc, otgt


def patch_correct_score_triggered(
    base,
    score: np.ndarray,
    src_bboxes: np.ndarray,
    tgt_bboxes: np.ndarray,
    rho_protect: float,
    eta_overlap: float,
    trigger: str,
    overlap_threshold: float = 0.5,
    margin_threshold: float = 0.05,
) -> Tuple[np.ndarray, Dict[str, float]]:
    raw = np.asarray(score, dtype=np.float64)
    p_keep = normalized_probability(raw)
    protect = normalized_probability(base.score_map)
    high_overlap_mask, osrc, otgt = overlap_trigger_mask(src_bboxes, tgt_bboxes, raw.shape, overlap_threshold)
    low_margin_mask = margin_trigger_mask(base, margin_threshold)
    if trigger == "only_high_overlap_component":
        trigger_mask = high_overlap_mask
    elif trigger == "only_low_margin_component":
        trigger_mask = low_margin_mask
    else:
        trigger_mask = np.ones_like(raw, dtype=bool)
    penalty = overlap_penalty_matrix(p_keep, osrc, otgt)
    correction = float(rho_protect) * protect - float(eta_overlap) * penalty
    corrected = raw.copy()
    corrected[trigger_mask] = corrected[trigger_mask] + correction[trigger_mask]
    corrected = np.nan_to_num(corrected, nan=0.0, posinf=0.0, neginf=0.0)

    before = float(np.mean(p_keep * penalty)) if penalty.size else 0.0
    after_p = normalized_probability(corrected)
    after_penalty = overlap_penalty_matrix(after_p, osrc, otgt)
    after = float(np.mean(after_p * after_penalty)) if after_penalty.size else 0.0
    return corrected, {
        "overlap_score_before": before,
        "overlap_score_after": after,
        "overlap_reduction": before - after,
        "trigger_fraction": float(np.mean(trigger_mask)) if trigger_mask.size else 0.0,
        "mean_protect": float(np.mean(protect)) if protect.size else 0.0,
        "mean_overlap_penalty": float(np.mean(penalty)) if penalty.size else 0.0,
    }


def evaluate_score(
    method: str,
    base,
    case,
    score: np.ndarray,
    frozen_assignments: Sequence[Tuple[int, int]],
    full_assignments: Sequence[Tuple[int, int]],
    candidate_gt_retention_fn,
    k: int,
    probe_count_node: int,
    probe_count_edge: int,
    graphnet_calls: int,
    scs_calls: int,
    notes: str,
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
        "assignment_agreement_with_full": assignment_agreement(assignments, full_assignments),
        "assignment_agreement_with_frozen": assignment_agreement(assignments, frozen_assignments),
        "candidate_gt_retention": candidate_gt_retention_fn(mask, case),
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
        "notes": notes,
    }


def aggregate_rows(rows: Sequence[Dict[str, object]], param_keys: Optional[Sequence[str]] = None) -> List[Dict[str, object]]:
    param_keys = list(param_keys or [])
    grouped = defaultdict(list)
    for row in rows:
        key = tuple([row.get("method", "")] + [row.get(name, "") for name in param_keys])
        grouped[key].append(row)
    out: List[Dict[str, object]] = []
    for key, items in grouped.items():
        row = {
            "method": key[0],
            "cases": len(items),
            "candidate_reduction": mean(item.get("candidate_reduction") for item in items),
            "component_cost_reduction": mean(item.get("component_cost_reduction") for item in items),
            "assignment_agreement_with_frozen": mean(item.get("assignment_agreement_with_frozen") for item in items),
            "assignment_agreement_with_full": mean(item.get("assignment_agreement_with_full") for item in items),
            "candidate_gt_retention": mean(item.get("candidate_gt_retention") for item in items),
            "overlap_score_before": mean(item.get("overlap_score_before") for item in items),
            "overlap_score_after": mean(item.get("overlap_score_after") for item in items),
            "overlap_reduction": mean(item.get("overlap_reduction") for item in items),
            "probe_count_node": mean(item.get("probe_count_node") for item in items),
            "probe_count_edge": mean(item.get("probe_count_edge") for item in items),
            "GraphNet/SCS calls": f"{mean(item.get('graphnet_call_count') for item in items):.2f}/{mean(item.get('scs_call_count') for item in items):.2f}",
            "runtime_ms": mean(item.get("runtime_ms") for item in items),
            "invariant_pass_rate": mean(item.get("invariant_pass_rate") for item in items),
            "repair_rate": mean(item.get("repair_rate") for item in items),
            "fallback_rate": mean(item.get("fallback_rate") for item in items),
            "NaN/Inf": f"{sum(int(bool(item.get('has_nan'))) for item in items)}/{sum(int(bool(item.get('has_inf'))) for item in items)}",
            "notes": items[0].get("notes", ""),
        }
        for idx, name in enumerate(param_keys, start=1):
            row[name] = key[idx]
        out.append(row)
    return out


def select_best_edge(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    feasible = [
        row for row in rows
        if float(row.get("assignment_agreement_with_frozen", 0.0)) >= 1.0
        and float(row.get("assignment_agreement_with_full", 0.0)) >= 1.0
        and float(row.get("invariant_pass_rate", 0.0)) >= 1.0
    ]
    pool = feasible or list(rows)
    return max(pool, key=lambda row: (float(row.get("candidate_reduction", 0.0)), -float(row.get("runtime_ms", 0.0))))


def select_best_patch(rows: Sequence[Dict[str, object]], frozen_candidate_reduction: float) -> Dict[str, object]:
    feasible = [
        row for row in rows
        if float(row.get("assignment_agreement_with_frozen", 0.0)) >= 1.0
        and float(row.get("assignment_agreement_with_full", 0.0)) >= 1.0
        and float(row.get("invariant_pass_rate", 0.0)) >= 1.0
        and float(row.get("overlap_reduction", 0.0)) >= 0.0
        and float(row.get("candidate_reduction", 0.0)) > float(frozen_candidate_reduction)
    ]
    pool = feasible or list(rows)
    return max(pool, key=lambda row: (float(row.get("overlap_reduction", 0.0)), float(row.get("candidate_reduction", 0.0))))
