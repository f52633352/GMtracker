from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from experiments.fgap_stage1.candidate_pruning import apply_candidate_pruning, connected_components
from experiments.fgap_stage2.repair_diagnostics import FgapContext, component_has_covering_matching


@dataclass
class RiskConfig:
    low_affinity_margin: float = 0.03
    low_mean_affinity_margin: float = 0.06
    low_score_margin: float = 0.03
    low_mean_score_margin: float = 0.06
    max_singleton_ratio: float = 0.5
    max_rectangular_component_ratio: float = 0.5
    selected_score_threshold: float = 0.05
    final_k_max_weight: float = 1.0
    low_affinity_margin_weight: float = 1.0
    low_score_margin_weight: float = 1.0
    high_rectangular_component_ratio_weight: float = 1.0
    high_singleton_ratio_weight: float = 1.0
    low_selected_score_weight: float = 1.0


def _top1_top2(values: np.ndarray, axis: int) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.size == 0:
        return np.ones((0,), dtype=np.float64)
    if matrix.shape[axis] < 2:
        other = matrix.shape[1 - axis]
        return np.ones((other,), dtype=np.float64)
    sorted_values = np.sort(matrix, axis=axis)
    if axis == 1:
        return sorted_values[:, -1] - sorted_values[:, -2]
    return sorted_values[-1, :] - sorted_values[-2, :]


def _component_summary(mask: np.ndarray) -> Dict[str, object]:
    components = connected_components(mask)
    rectangular = 0
    singleton = 0
    no_cover = 0
    max_component_size = 0
    for src_indices, tgt_indices, _ in components:
        rectangular += int(len(src_indices) != len(tgt_indices))
        singleton += int(len(src_indices) == 1 and len(tgt_indices) == 1)
        max_component_size = max(max_component_size, len(src_indices) + len(tgt_indices))
        if src_indices and tgt_indices and not component_has_covering_matching(mask, src_indices, tgt_indices):
            no_cover += 1
    denom = max(1, len(components))
    return {
        "component_count": int(len(components)),
        "rectangular_component_count": int(rectangular),
        "singleton_component_count": int(singleton),
        "rectangular_component_ratio": float(rectangular / denom),
        "singleton_component_ratio": float(singleton / denom),
        "components_without_covering_matching": int(no_cover),
        "max_component_size": int(max_component_size),
        "isolated_src_count": int(np.sum(mask.sum(axis=1) == 0)),
        "isolated_tgt_count": int(np.sum(mask.sum(axis=0) == 0)),
        "candidate_density": float(mask.sum() / max(1, mask.shape[0] * mask.shape[1])),
    }


def selected_score_stats(score_map: np.ndarray, assignments: Sequence[Tuple[int, int]]) -> Dict[str, object]:
    if not assignments:
        return {
            "mean_selected_score": 0.0,
            "min_selected_score": 0.0,
            "selected_pairs_below_threshold": 0,
        }
    values = []
    score = np.asarray(score_map, dtype=np.float64)
    for src_idx, tgt_idx in assignments:
        if 0 <= int(src_idx) < score.shape[0] and 0 <= int(tgt_idx) < score.shape[1]:
            values.append(float(score[int(src_idx), int(tgt_idx)]))
    if not values:
        values = [0.0]
    return {
        "mean_selected_score": float(np.mean(values)),
        "min_selected_score": float(np.min(values)),
        "selected_pairs_below_threshold": 0,
    }


def compute_risk_assessment(
    context: FgapContext,
    mask: np.ndarray,
    assignments: Sequence[Tuple[int, int]],
    final_k: int,
    max_k: int,
    config: RiskConfig,
) -> Dict[str, object]:
    affinity = np.asarray(context.affinity, dtype=np.float64)
    score_map = np.asarray(context.baseline_result.score_map, dtype=np.float64)
    row_b = _top1_top2(affinity, axis=1)
    col_b = _top1_top2(affinity, axis=0)
    row_score = _top1_top2(score_map, axis=1)
    comp = _component_summary(mask)
    selected = selected_score_stats(score_map, assignments)
    selected["selected_pairs_below_threshold"] = int(
        sum(
            1
            for src_idx, tgt_idx in assignments
            if 0 <= int(src_idx) < score_map.shape[0]
            and 0 <= int(tgt_idx) < score_map.shape[1]
            and float(score_map[int(src_idx), int(tgt_idx)]) < config.selected_score_threshold
        )
    )

    mean_b = float(np.mean(row_b)) if row_b.size else 1.0
    min_b = float(np.min(row_b)) if row_b.size else 1.0
    mean_score = float(np.mean(row_score)) if row_score.size else 1.0
    min_score = float(np.min(row_score)) if row_score.size else 1.0

    flags = {
        "final_k_max_flag": bool(int(final_k) >= int(max_k)),
        "low_affinity_margin_flag": bool(min_b < config.low_affinity_margin or mean_b < config.low_mean_affinity_margin),
        "low_score_margin_flag": bool(min_score < config.low_score_margin or mean_score < config.low_mean_score_margin),
        "high_rectangular_component_ratio_flag": bool(comp["rectangular_component_ratio"] > config.max_rectangular_component_ratio),
        "high_singleton_ratio_flag": bool(comp["singleton_component_ratio"] > config.max_singleton_ratio),
        "low_selected_score_flag": bool(float(selected["min_selected_score"]) < config.selected_score_threshold),
    }
    risk_score = (
        config.final_k_max_weight * float(flags["final_k_max_flag"])
        + config.low_affinity_margin_weight * float(flags["low_affinity_margin_flag"])
        + config.low_score_margin_weight * float(flags["low_score_margin_flag"])
        + config.high_rectangular_component_ratio_weight * float(flags["high_rectangular_component_ratio_flag"])
        + config.high_singleton_ratio_weight * float(flags["high_singleton_ratio_flag"])
        + config.low_selected_score_weight * float(flags["low_selected_score_flag"])
    )
    return {
        **comp,
        **selected,
        **flags,
        "risk_score": float(risk_score),
        "mean_B_margin": mean_b,
        "min_B_margin": min_b,
        "row_low_B_margin_fraction": float(np.mean(row_b < config.low_affinity_margin)) if row_b.size else 0.0,
        "col_low_B_margin_fraction": float(np.mean(col_b < config.low_affinity_margin)) if col_b.size else 0.0,
        "mean_score_margin": mean_score,
        "min_score_margin": min_score,
        "row_low_score_margin_fraction": float(np.mean(row_score < config.low_score_margin)) if row_score.size else 0.0,
    }


def topk_mask(score: np.ndarray, k: int) -> np.ndarray:
    values = np.asarray(score, dtype=np.float64)
    n_src, n_tgt = values.shape
    mask = np.zeros((n_src, n_tgt), dtype=bool)
    k_row = max(1, min(int(k), n_tgt))
    k_col = max(1, min(int(k), n_src))
    for src_idx in range(n_src):
        mask[src_idx, np.argsort(-values[src_idx], kind="mergesort")[:k_row]] = True
    for tgt_idx in range(n_tgt):
        mask[np.argsort(-values[:, tgt_idx], kind="mergesort")[:k_col], tgt_idx] = True
    return mask


def adaptive_sensitivity_mask(context: FgapContext, base_k: int, max_k: int) -> Tuple[np.ndarray, int]:
    last = None
    final_k = int(base_k)
    for k in range(int(base_k), int(max_k) + 1):
        mask, _ = apply_candidate_pruning(
            "sensitivity_topk",
            k,
            context.affinity,
            context.sensitivity_pair,
            context.candidate_score,
            seed=context.affinity.shape[0] * 37 + context.affinity.shape[1],
        )
        last = mask
        final_k = int(k)
        if all(component_has_covering_matching(mask, src, tgt) for src, tgt, _ in connected_components(mask)):
            break
    return np.asarray(last, dtype=bool), final_k


def expand_mask_to_k(context: FgapContext, k: int) -> np.ndarray:
    return topk_mask(context.candidate_score, int(k))


def union_with_affinity_topk(context: FgapContext, mask: np.ndarray, k: int) -> np.ndarray:
    affinity_mask, _ = apply_candidate_pruning(
        "affinity_topk",
        k,
        context.affinity,
        context.sensitivity_pair,
        context.candidate_score,
        seed=context.affinity.shape[0] * 37 + context.affinity.shape[1],
    )
    return np.asarray(mask | affinity_mask, dtype=bool)
