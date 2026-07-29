from collections import Counter, deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None

from experiments.fgap_stage1.candidate_pruning import (
    apply_candidate_pruning,
    assignment_subset_of_candidates,
    build_candidate_scores,
    compute_node_sensitivity_scores,
    connected_components,
    solver_counts_to_string,
)
from experiments.fgap_stage1.gmtracker_debug_adapter import run_graphnet_debug
from experiments.fgap_stage1.sensitivity_metrics import has_nan_inf
from experiments.fgap_stage2.fgap_tracking_adapter import SmokeTrack, _dummy_gt_perm, _invert_assignment
from experiments.fgap_stage2.tracking_smoke_dataset import SmokeDetection


@dataclass
class FgapContext:
    src_features: np.ndarray
    tgt_features: np.ndarray
    swapped: bool
    baseline_result: object
    baseline_matches: List[Tuple[int, int]]
    affinity: np.ndarray
    sensitivity_pair: np.ndarray
    candidate_score: np.ndarray
    solver_counts: Counter
    has_nan: bool
    has_inf: bool


def _run_graphnet_or_swapped(
    track_features: np.ndarray,
    det_features: np.ndarray,
    checkpoint_dir: Optional[str],
    reid_thr: float,
    use_reranking: bool,
) -> Tuple[object, bool]:
    if track_features.shape[0] >= det_features.shape[0]:
        return (
            run_graphnet_debug(
                track_features,
                det_features,
                checkpoint_dir=checkpoint_dir,
                seq_name="MOT17-05",
                reid_thr=reid_thr,
                use_reranking=use_reranking,
            ),
            False,
        )
    return (
        run_graphnet_debug(
            det_features,
            track_features,
            checkpoint_dir=checkpoint_dir,
            seq_name="MOT17-05",
            reid_thr=reid_thr,
            use_reranking=use_reranking,
        ),
        True,
    )


def source_to_track_matches(assignments: Iterable[Tuple[int, int]], swapped: bool, n_tracks: int, n_dets: int) -> List[Tuple[int, int]]:
    values = [(int(src), int(tgt)) for src, tgt in assignments]
    matches = _invert_assignment(values) if swapped else values
    return [(track_idx, det_idx) for track_idx, det_idx in matches if 0 <= track_idx < n_tracks and 0 <= det_idx < n_dets]


def prepare_fgap_context(
    tracks: Sequence[SmokeTrack],
    detections: Sequence[SmokeDetection],
    checkpoint_dir: Optional[str],
    operator: str,
    reid_thr: float,
    use_reranking: bool = False,
) -> Optional[FgapContext]:
    if not tracks or not detections:
        return None
    track_features = np.vstack([track.feature for track in tracks]).astype(np.float32)
    det_features = np.vstack([det.feature for det in detections]).astype(np.float32)
    baseline, swapped = _run_graphnet_or_swapped(track_features, det_features, checkpoint_dir, reid_thr, use_reranking)
    src_features = det_features if swapped else track_features
    tgt_features = track_features if swapped else det_features
    n_src, n_tgt = src_features.shape[0], tgt_features.shape[0]
    dummy_gt = _dummy_gt_perm(n_src, n_tgt)
    solver_counts = Counter([baseline.solver_status])
    src_sens, tgt_sens, _, sensitivity_counts = compute_node_sensitivity_scores(
        src_features,
        tgt_features,
        dummy_gt,
        baseline,
        seed=n_src * 1009 + n_tgt * 917,
        operators=[operator],
        checkpoint_dir=checkpoint_dir,
        use_reranking=use_reranking,
        sigma=0.25,
        aggregation="mean",
    )
    solver_counts.update(sensitivity_counts)
    graphpack = baseline.graphpack
    affinity_source = graphpack.B_solver if graphpack and graphpack.B_solver is not None else graphpack.B_raw
    affinity, sensitivity_pair, candidate_score = build_candidate_scores(affinity_source, src_sens, tgt_sens)
    has_nan, has_inf = has_nan_inf(affinity, sensitivity_pair, candidate_score, baseline.score_map)
    baseline_matches = source_to_track_matches(
        [(int(src), int(tgt)) for src, tgt in baseline.assignment],
        swapped,
        len(tracks),
        len(detections),
    )
    return FgapContext(
        src_features=src_features,
        tgt_features=tgt_features,
        swapped=swapped,
        baseline_result=baseline,
        baseline_matches=baseline_matches,
        affinity=affinity,
        sensitivity_pair=sensitivity_pair,
        candidate_score=candidate_score,
        solver_counts=solver_counts,
        has_nan=has_nan,
        has_inf=has_inf,
    )


def _add_min_degree_edges(mask: np.ndarray, score: np.ndarray, min_degree: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    n_src, n_tgt = out.shape
    row_degree = min(max(1, int(min_degree)), max(1, n_tgt))
    col_degree = min(max(1, int(min_degree)), max(1, n_src))
    for src_idx in range(n_src):
        if out[src_idx].sum() < row_degree:
            for tgt_idx in np.argsort(-score[src_idx], kind="mergesort"):
                out[src_idx, int(tgt_idx)] = True
                if out[src_idx].sum() >= row_degree:
                    break
    for tgt_idx in range(n_tgt):
        if out[:, tgt_idx].sum() < col_degree:
            for src_idx in np.argsort(-score[:, tgt_idx], kind="mergesort"):
                out[int(src_idx), tgt_idx] = True
                if out[:, tgt_idx].sum() >= col_degree:
                    break
    return out


def build_strategy_mask(
    strategy: str,
    context: FgapContext,
    base_k: int,
    min_degree: int = 2,
    max_k: int = 4,
) -> Tuple[np.ndarray, int]:
    if strategy == "sensitivity_topk_fixed":
        mask, _ = apply_candidate_pruning(
            "sensitivity_topk",
            base_k,
            context.affinity,
            context.sensitivity_pair,
            context.candidate_score,
            seed=context.affinity.shape[0] * 37 + context.affinity.shape[1],
        )
        return mask, int(base_k)
    if strategy == "affinity_topk_fixed":
        mask, _ = apply_candidate_pruning(
            "affinity_topk",
            base_k,
            context.affinity,
            context.sensitivity_pair,
            context.candidate_score,
            seed=context.affinity.shape[0] * 37 + context.affinity.shape[1],
        )
        return mask, int(base_k)
    if strategy == "sensitivity_topk_adaptive_min_degree":
        mask, final_k = build_strategy_mask("sensitivity_topk_fixed", context, base_k, min_degree=min_degree, max_k=max_k)
        return _add_min_degree_edges(mask, context.candidate_score, min_degree), final_k
    if strategy == "sensitivity_topk_adaptive_k":
        last_mask = None
        for k in range(int(base_k), int(max_k) + 1):
            mask, _ = build_strategy_mask("sensitivity_topk_fixed", context, k, min_degree=min_degree, max_k=max_k)
            last_mask = mask
            if all(component_has_covering_matching(mask, src, tgt) for src, tgt, _ in connected_components(mask)):
                return mask, int(k)
        return last_mask, int(max_k)
    raise ValueError(f"Unknown FGAP strategy: {strategy}")


def component_has_covering_matching(mask: np.ndarray, src_indices: Sequence[int], tgt_indices: Sequence[int]) -> bool:
    if not src_indices or not tgt_indices:
        return False
    local = mask[np.ix_(src_indices, tgt_indices)]
    return maximum_bipartite_matching_size(local) >= min(len(src_indices), len(tgt_indices))


def maximum_bipartite_matching_size(local_mask: np.ndarray) -> int:
    local = np.asarray(local_mask, dtype=bool)
    if local.size == 0:
        return 0
    n_src, n_tgt = local.shape
    if linear_sum_assignment is not None:
        cost = np.where(local, 0.0, 1.0)
        rows, cols = linear_sum_assignment(cost)
        return int(sum(1 for row, col in zip(rows, cols) if local[int(row), int(col)]))
    match_to_src = [-1] * n_tgt

    def dfs(src: int, seen: List[bool]) -> bool:
        for tgt in np.where(local[src])[0]:
            tgt = int(tgt)
            if seen[tgt]:
                continue
            seen[tgt] = True
            if match_to_src[tgt] < 0 or dfs(match_to_src[tgt], seen):
                match_to_src[tgt] = src
                return True
        return False

    count = 0
    for src in range(n_src):
        if dfs(src, [False] * n_tgt):
            count += 1
    return count


def _masked_linear_assignment(src_indices: Sequence[int], tgt_indices: Sequence[int], scores: np.ndarray, valid_mask: np.ndarray) -> List[Tuple[int, int]]:
    if not src_indices or not tgt_indices:
        return []
    valid = np.asarray(valid_mask, dtype=bool)
    if not valid.any():
        return []
    score = np.asarray(scores, dtype=np.float64).copy()
    score[~valid] = -1e9
    if linear_sum_assignment is None:
        assignments = []
        used_tgt = set()
        for row in np.argsort(-np.max(score, axis=1), kind="mergesort"):
            for col in np.argsort(-score[int(row)], kind="mergesort"):
                if int(col) not in used_tgt and valid[int(row), int(col)]:
                    assignments.append((int(src_indices[int(row)]), int(tgt_indices[int(col)])))
                    used_tgt.add(int(col))
                    break
        return assignments
    rows, cols = linear_sum_assignment(-score)
    return [
        (int(src_indices[int(row)]), int(tgt_indices[int(col)]))
        for row, col in zip(rows, cols)
        if valid[int(row), int(col)]
    ]


def assign_with_feasibility_aware_mask(context: FgapContext, mask: np.ndarray) -> Tuple[List[Tuple[int, int]], List[Dict[str, object]], int, Counter]:
    assignments: List[Tuple[int, int]] = []
    component_rows: List[Dict[str, object]] = []
    repair_count = 0
    solver_counts = Counter()
    score_map = np.asarray(context.baseline_result.score_map, dtype=np.float64)
    for component_id, (src_indices, tgt_indices, edge_count) in enumerate(connected_components(mask)):
        n_src = len(src_indices)
        n_tgt = len(tgt_indices)
        local_mask = mask[np.ix_(src_indices, tgt_indices)] if src_indices and tgt_indices else np.zeros((0, 0), dtype=bool)
        has_cover = component_has_covering_matching(mask, src_indices, tgt_indices) if src_indices and tgt_indices else False
        rectangular = n_src != n_tgt
        if n_src == 1 and n_tgt == 1:
            local_assignments = [(src_indices[0], tgt_indices[0])]
            local_solver = "direct_1x1"
            repair_reason = ""
        elif has_cover:
            local_assignments = _masked_linear_assignment(
                src_indices,
                tgt_indices,
                score_map[np.ix_(src_indices, tgt_indices)] if src_indices and tgt_indices else np.zeros((0, 0)),
                local_mask,
            )
            local_solver = "feasible_masked_assignment"
            repair_reason = ""
        else:
            local_assignments = _masked_linear_assignment(
                src_indices,
                tgt_indices,
                context.affinity[np.ix_(src_indices, tgt_indices)] if src_indices and tgt_indices else np.zeros((0, 0)),
                local_mask,
            )
            local_solver = "masked_repair_no_covering_matching"
            repair_count += 1
            repair_reason = "no_covering_matching"
        solver_counts.update([local_solver])
        assignments.extend(local_assignments)
        denom = n_src * n_tgt
        component_rows.append(
            {
                "component_id": component_id,
                "n_tracks_component": n_tgt if context.swapped else n_src,
                "n_detections_component": n_src if context.swapped else n_tgt,
                "num_candidate_edges_component": int(edge_count),
                "component_density": float(edge_count / denom) if denom else 0.0,
                "rectangular_component": bool(rectangular),
                "has_perfect_matching_candidate_graph": bool(has_cover),
                "local_solver": local_solver,
                "repair_used": bool(repair_reason),
                "repair_reason": repair_reason,
                "local_assignment_count": len(local_assignments),
            }
        )
    return assignments, component_rows, repair_count, solver_counts


def source_assignment_retention(mask: np.ndarray, assignments: Sequence[Tuple[int, int]]) -> Tuple[float, float]:
    if not assignments:
        return 1.0, 1.0
    retained = []
    same_component = []
    src_component: Dict[int, int] = {}
    tgt_component: Dict[int, int] = {}
    for component_id, (src_nodes, tgt_nodes, _) in enumerate(connected_components(mask)):
        for src_idx in src_nodes:
            src_component[int(src_idx)] = component_id
        for tgt_idx in tgt_nodes:
            tgt_component[int(tgt_idx)] = component_id
    for src_idx, tgt_idx in assignments:
        src_idx = int(src_idx)
        tgt_idx = int(tgt_idx)
        retained.append(0 <= src_idx < mask.shape[0] and 0 <= tgt_idx < mask.shape[1] and bool(mask[src_idx, tgt_idx]))
        same_component.append(src_component.get(src_idx) == tgt_component.get(tgt_idx))
    return float(np.mean(retained)), float(np.mean(same_component))


def frame_diagnostics(
    sequence: str,
    frame: int,
    mode: str,
    strategy: str,
    k: int,
    context: Optional[FgapContext],
    mask: Optional[np.ndarray],
    source_assignments: Sequence[Tuple[int, int]],
    baseline_source_assignments: Sequence[Tuple[int, int]],
    repair_count: int,
    invariant_passed: bool,
    assignment_subset: bool,
    has_nan: bool,
    has_inf: bool,
) -> Dict[str, object]:
    if context is None or mask is None:
        return {
            "sequence": sequence,
            "frame": frame,
            "mode": mode,
            "fgap_strategy": strategy,
            "k": k,
            "n_tracks": 0,
            "n_detections": 0,
            "rectangular_global": False,
            "candidate_before": 0,
            "candidate_after": 0,
            "candidate_reduction_ratio": 0.0,
            "component_count": 0,
            "rectangular_component_count": 0,
            "singleton_component_count": 0,
            "isolated_track_count": 0,
            "isolated_detection_count": 0,
            "max_component_tracks": 0,
            "max_component_detections": 0,
            "mean_component_tracks": 0.0,
            "mean_component_detections": 0.0,
            "components_with_no_perfect_matching_count": 0,
            "baseline_match_count": 0,
            "baseline_matches_retained_by_candidates": 1.0,
            "baseline_matches_same_component": 1.0,
            "full_gm_match_count": 0,
            "full_gm_matches_retained_by_candidates": 1.0,
            "full_gm_matches_same_component": 1.0,
            "repair_used": False,
            "repair_type": "",
            "repair_assignment_count": 0,
            "invariant_passed": invariant_passed,
            "assignment_subset_of_candidates": assignment_subset,
            "has_nan": has_nan,
            "has_inf": has_inf,
        }
    n_src, n_tgt = mask.shape
    n_tracks = n_tgt if context.swapped else n_src
    n_dets = n_src if context.swapped else n_tgt
    components = connected_components(mask)
    track_sizes = [len(tgt) if context.swapped else len(src) for src, tgt, _ in components]
    det_sizes = [len(src) if context.swapped else len(tgt) for src, tgt, _ in components]
    no_cover = [not component_has_covering_matching(mask, src, tgt) for src, tgt, _ in components]
    base_retained, base_same = source_assignment_retention(mask, baseline_source_assignments)
    full_retained, full_same = source_assignment_retention(mask, source_assignments)
    return {
        "sequence": sequence,
        "frame": frame,
        "mode": mode,
        "fgap_strategy": strategy,
        "k": k,
        "n_tracks": n_tracks,
        "n_detections": n_dets,
        "rectangular_global": bool(n_tracks != n_dets),
        "candidate_before": int(n_src * n_tgt),
        "candidate_after": int(mask.sum()),
        "candidate_reduction_ratio": float(1.0 - int(mask.sum()) / max(1, n_src * n_tgt)),
        "component_count": len(components),
        "rectangular_component_count": int(sum(1 for src, tgt, _ in components if len(src) != len(tgt))),
        "singleton_component_count": int(sum(1 for src, tgt, _ in components if len(src) == 1 and len(tgt) == 1)),
        "isolated_track_count": int(sum(1 for value in track_sizes if value == 0)),
        "isolated_detection_count": int(sum(1 for value in det_sizes if value == 0)),
        "max_component_tracks": int(max(track_sizes) if track_sizes else 0),
        "max_component_detections": int(max(det_sizes) if det_sizes else 0),
        "mean_component_tracks": float(np.mean(track_sizes)) if track_sizes else 0.0,
        "mean_component_detections": float(np.mean(det_sizes)) if det_sizes else 0.0,
        "components_with_no_perfect_matching_count": int(sum(no_cover)),
        "baseline_match_count": len(baseline_source_assignments),
        "baseline_matches_retained_by_candidates": base_retained,
        "baseline_matches_same_component": base_same,
        "full_gm_match_count": len(source_assignments),
        "full_gm_matches_retained_by_candidates": full_retained,
        "full_gm_matches_same_component": full_same,
        "repair_used": bool(repair_count),
        "repair_type": "no_covering_matching" if repair_count else "",
        "repair_assignment_count": int(repair_count),
        "invariant_passed": invariant_passed,
        "assignment_subset_of_candidates": assignment_subset,
        "has_nan": has_nan,
        "has_inf": has_inf,
    }
