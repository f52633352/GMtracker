from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.fgap_stage1.candidate_pruning import (
    apply_candidate_pruning,
    assignment_subset_of_candidates,
    connected_components,
)
from experiments.fgap_stage2.repair_diagnostics import (
    FgapContext,
    assign_with_feasibility_aware_mask,
    build_strategy_mask,
    component_has_covering_matching,
    source_to_track_matches,
)


@dataclass
class StrategyAssignment:
    matches: List[Tuple[int, int]]
    source_assignments: List[Tuple[int, int]]
    mask: Optional[np.ndarray]
    final_k: int
    fallback_used: bool
    fallback_reason: str
    repair_count: int
    solver_counts: Counter
    candidate_reduction_ratio: float
    component_cost_reduction_ratio: float
    assignment_subset_of_candidates: bool
    invariant_passed: bool
    has_nan: bool
    has_inf: bool
    baseline_agreement: float
    diagnostics: Dict[str, object]


def top1_top2_margins(matrix: np.ndarray) -> Tuple[float, float]:
    values = np.asarray(matrix, dtype=np.float64)
    if values.size == 0:
        return 1.0, 1.0
    if values.ndim != 2:
        values = values.reshape(1, -1)
    if values.shape[1] < 2:
        return 1.0, 1.0
    sorted_values = np.sort(values, axis=1)
    margins = sorted_values[:, -1] - sorted_values[:, -2]
    return float(np.mean(margins)), float(np.min(margins))


def _agreement(a: Sequence[Tuple[int, int]], b: Sequence[Tuple[int, int]]) -> float:
    set_a = set((int(x), int(y)) for x, y in a)
    set_b = set((int(x), int(y)) for x, y in b)
    denom = max(1, len(set_a | set_b))
    return float(len(set_a & set_b) / denom)


def component_risk_summary(mask: np.ndarray) -> Dict[str, object]:
    components = connected_components(mask)
    no_cover = 0
    rectangular = 0
    singleton = 0
    max_size = 0
    for src_indices, tgt_indices, _ in components:
        rectangular += int(len(src_indices) != len(tgt_indices))
        singleton += int(len(src_indices) == 1 and len(tgt_indices) == 1)
        max_size = max(max_size, len(src_indices) + len(tgt_indices))
        if src_indices and tgt_indices and not component_has_covering_matching(mask, src_indices, tgt_indices):
            no_cover += 1
    n_components = max(1, len(components))
    return {
        "component_count": len(components),
        "rectangular_component_count": rectangular,
        "singleton_component_count": singleton,
        "max_component_size": max_size,
        "components_with_no_covering_matching_count": no_cover,
        "singleton_component_ratio": float(singleton / n_components),
        "rectangular_component_ratio": float(rectangular / n_components),
        "isolated_src_count": int(np.sum(mask.sum(axis=1) == 0)),
        "isolated_tgt_count": int(np.sum(mask.sum(axis=0) == 0)),
    }


def risk_metrics(
    context: FgapContext,
    mask: np.ndarray,
    low_margin_threshold: float,
    low_score_margin_threshold: float,
    max_singleton_ratio: float,
    max_rectangular_component_ratio: float,
) -> Tuple[bool, str, Dict[str, object]]:
    mean_b_margin, min_b_margin = top1_top2_margins(context.affinity)
    mean_score_margin, min_score_margin = top1_top2_margins(context.baseline_result.score_map)
    comp = component_risk_summary(mask)
    reasons = []
    if comp["isolated_src_count"] or comp["isolated_tgt_count"]:
        reasons.append("isolated_node")
    if comp["components_with_no_covering_matching_count"]:
        reasons.append("no_covering_matching")
    if min_b_margin < low_margin_threshold:
        reasons.append("low_affinity_margin")
    if min_score_margin < low_score_margin_threshold:
        reasons.append("low_score_margin")
    if comp["singleton_component_ratio"] > max_singleton_ratio:
        reasons.append("many_singletons")
    if comp["rectangular_component_ratio"] > max_rectangular_component_ratio:
        reasons.append("many_rectangular_components")
    metrics = {
        **comp,
        "mean_B_top1_top2_margin": mean_b_margin,
        "min_B_top1_top2_margin": min_b_margin,
        "mean_score_confidence_margin": mean_score_margin,
        "min_score_confidence_margin": min_score_margin,
        "low_margin_flag": bool(min_b_margin < low_margin_threshold or min_score_margin < low_score_margin_threshold),
        "high_fragmentation_flag": bool(
            comp["singleton_component_ratio"] > max_singleton_ratio
            or comp["rectangular_component_ratio"] > max_rectangular_component_ratio
        ),
    }
    return bool(reasons), ";".join(reasons), metrics


def build_switch_fix_mask(
    strategy: str,
    context: FgapContext,
    base_k: int,
    max_k: int,
    low_margin_threshold: float,
    low_score_margin_threshold: float,
    max_singleton_ratio: float,
    max_rectangular_component_ratio: float,
) -> Tuple[Optional[np.ndarray], int, bool, str, Dict[str, object]]:
    if strategy == "sensitivity_topk_fixed_k2":
        mask, final_k = build_strategy_mask("sensitivity_topk_fixed", context, base_k, max_k=max_k)
    elif strategy == "affinity_topk_fixed_k2":
        mask, final_k = build_strategy_mask("affinity_topk_fixed", context, base_k, max_k=max_k)
    elif strategy == "sensitivity_affinity_union_k2":
        sens_mask, _ = build_strategy_mask("sensitivity_topk_fixed", context, base_k, max_k=max_k)
        aff_mask, _ = build_strategy_mask("affinity_topk_fixed", context, base_k, max_k=max_k)
        mask = np.asarray(sens_mask | aff_mask, dtype=bool)
        final_k = int(base_k)
    elif strategy == "sensitivity_topk_adaptive_k":
        last = None
        final_k = int(base_k)
        for k in range(int(base_k), int(max_k) + 1):
            candidate, _ = build_strategy_mask("sensitivity_topk_fixed", context, k, max_k=max_k)
            risky, _, _ = risk_metrics(
                context,
                candidate,
                low_margin_threshold,
                low_score_margin_threshold,
                max_singleton_ratio,
                max_rectangular_component_ratio,
            )
            last = candidate
            final_k = int(k)
            if not risky:
                break
        mask = np.asarray(last, dtype=bool)
    elif strategy == "sensitivity_safe_fullgm_fallback":
        mask, final_k = build_strategy_mask("sensitivity_topk_fixed", context, base_k, max_k=max_k)
    else:
        raise ValueError(f"Unknown Stage 2F-fix strategy: {strategy}")

    risky, reason, metrics = risk_metrics(
        context,
        mask,
        low_margin_threshold,
        low_score_margin_threshold,
        max_singleton_ratio,
        max_rectangular_component_ratio,
    )
    return mask, int(final_k), bool(risky), reason, metrics


def run_switch_fix_strategy(
    strategy: str,
    context: Optional[FgapContext],
    n_tracks: int,
    n_detections: int,
    base_k: int,
    max_k: int,
    low_margin_threshold: float,
    low_score_margin_threshold: float,
    max_singleton_ratio: float,
    max_rectangular_component_ratio: float,
) -> StrategyAssignment:
    if context is None:
        return StrategyAssignment(
            matches=[],
            source_assignments=[],
            mask=None,
            final_k=int(base_k),
            fallback_used=False,
            fallback_reason="empty_frame",
            repair_count=0,
            solver_counts=Counter(),
            candidate_reduction_ratio=0.0,
            component_cost_reduction_ratio=0.0,
            assignment_subset_of_candidates=True,
            invariant_passed=True,
            has_nan=False,
            has_inf=False,
            baseline_agreement=1.0,
            diagnostics={},
        )

    mask, final_k, risky, reason, metrics = build_switch_fix_mask(
        strategy,
        context,
        base_k,
        max_k,
        low_margin_threshold,
        low_score_margin_threshold,
        max_singleton_ratio,
        max_rectangular_component_ratio,
    )
    fallback_used = bool(strategy == "sensitivity_safe_fullgm_fallback" and risky)
    if fallback_used:
        source_assignments = [(int(src), int(tgt)) for src, tgt in context.baseline_result.assignment]
        full_mask = np.ones_like(mask, dtype=bool)
        matches = source_to_track_matches(source_assignments, context.swapped, n_tracks, n_detections)
        return StrategyAssignment(
            matches=matches,
            source_assignments=source_assignments,
            mask=full_mask,
            final_k=int(final_k),
            fallback_used=True,
            fallback_reason=reason,
            repair_count=0,
            solver_counts=Counter({"full_gm_fallback": 1}),
            candidate_reduction_ratio=0.0,
            component_cost_reduction_ratio=0.0,
            assignment_subset_of_candidates=True,
            invariant_passed=not context.has_nan and not context.has_inf,
            has_nan=context.has_nan,
            has_inf=context.has_inf,
            baseline_agreement=1.0,
            diagnostics=metrics,
        )

    source_assignments, component_rows, repair_count, solver_counts = assign_with_feasibility_aware_mask(context, mask)
    matches = source_to_track_matches(source_assignments, context.swapped, n_tracks, n_detections)
    subset = assignment_subset_of_candidates(np.asarray(source_assignments, dtype=np.int64), mask)
    full_cost = float((mask.shape[0] ** 3) * (mask.shape[1] ** 3)) if mask.size else 1.0
    component_cost = sum(
        float(int(row["n_tracks_component"]) ** 3 * int(row["n_detections_component"]) ** 3)
        for row in component_rows
    )
    return StrategyAssignment(
        matches=matches,
        source_assignments=[(int(src), int(tgt)) for src, tgt in source_assignments],
        mask=mask,
        final_k=int(final_k),
        fallback_used=False,
        fallback_reason=reason if risky else "",
        repair_count=int(repair_count),
        solver_counts=solver_counts,
        candidate_reduction_ratio=float(1.0 - int(mask.sum()) / max(1, mask.shape[0] * mask.shape[1])),
        component_cost_reduction_ratio=float(1.0 - component_cost / full_cost) if full_cost > 0 else 0.0,
        assignment_subset_of_candidates=bool(subset),
        invariant_passed=bool(subset and not context.has_nan and not context.has_inf),
        has_nan=context.has_nan,
        has_inf=context.has_inf,
        baseline_agreement=_agreement(matches, context.baseline_matches),
        diagnostics=metrics,
    )
