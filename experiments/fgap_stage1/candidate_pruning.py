from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None

from experiments.fgap_stage1.forgetting_probe import compute_probe_metrics, perturb_node_features
from experiments.fgap_stage1.gmtracker_debug_adapter import run_graphnet_debug
from experiments.fgap_stage1.graphpack import MatchResult
from experiments.fgap_stage1.sensitivity_metrics import (
    add_composite_sensitivity,
    assignment_to_src_mapping,
    minmax_normalize,
)


@dataclass
class ComponentMatchResult:
    assignment: List[Tuple[int, int]]
    details: List[Dict[str, object]]
    solver_time_ms: float
    solver_status_counts: Counter
    local_gm_component_count: int
    local_gm_score_masked_count: int
    hungarian_repair_component_count: int
    final_repair_used_count: int
    method_component_cost_proxy: float


def deterministic_random_scores(seed: int, method: str, shape: Tuple[int, int]) -> np.ndarray:
    method_offset = sum((idx + 1) * ord(ch) for idx, ch in enumerate(method))
    rng = np.random.RandomState((int(seed) * 1000003 + method_offset) % (2**32 - 1))
    return rng.uniform(0.0, 1.0, size=shape).astype(np.float64)


def normalized_matrix(matrix: np.ndarray) -> np.ndarray:
    return minmax_normalize(np.asarray(matrix, dtype=np.float64).reshape(-1)).reshape(matrix.shape)


def compute_node_sensitivity_scores(
    src_features: np.ndarray,
    tgt_features: np.ndarray,
    gt_perm: np.ndarray,
    baseline: MatchResult,
    seed: int,
    operators: Sequence[str],
    checkpoint_dir: Optional[str] = None,
    use_reranking: bool = False,
    sigma: float = 0.25,
    aggregation: str = "mean",
    sensitivity_field: str = "sensitivity_score",
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, object]], Counter]:
    if aggregation not in {"mean", "max"}:
        raise ValueError(f"Unsupported sensitivity aggregation: {aggregation}")
    n_src, n_tgt = src_features.shape[0], tgt_features.shape[0]
    side_operator_scores: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    probe_rows: List[Dict[str, object]] = []
    solver_counts = Counter()

    for operator in operators:
        for side, node_count in (("src", n_src), ("tgt", n_tgt)):
            rows = side_operator_scores[(side, operator)]
            for node_idx in range(node_count):
                perturbation = perturb_node_features(
                    src_features,
                    tgt_features,
                    side=side,
                    node_idx=node_idx,
                    operator=operator,
                    case_seed=seed,
                    sigma=sigma,
                )
                perturbed = run_graphnet_debug(
                    perturbation.src_features,
                    perturbation.tgt_features,
                    checkpoint_dir=checkpoint_dir,
                    seq_name="MOT17-05",
                    reid_thr=-1.1,
                    use_reranking=use_reranking,
                )
                solver_counts.update([perturbed.solver_status])
                metrics = compute_probe_metrics(baseline, perturbed, gt_perm)
                row = {
                    "side": side,
                    "operator": operator,
                    "node_idx": node_idx,
                    "sensitivity_score": 0.0,
                    **metrics,
                }
                rows.append(row)
                probe_rows.append(row)

    for rows in side_operator_scores.values():
        add_composite_sensitivity(rows)

    def aggregate_side(side: str, node_count: int) -> np.ndarray:
        per_operator = []
        for operator in operators:
            rows = sorted(side_operator_scores[(side, operator)], key=lambda item: int(item["node_idx"]))
            values = np.asarray([float(row[sensitivity_field]) for row in rows], dtype=np.float64)
            if len(values) != node_count:
                raise RuntimeError(f"Expected {node_count} sensitivity values for {side}/{operator}, got {len(values)}")
            per_operator.append(values)
        stacked = np.vstack(per_operator)
        return np.max(stacked, axis=0) if aggregation == "max" else np.mean(stacked, axis=0)

    return aggregate_side("src", n_src), aggregate_side("tgt", n_tgt), probe_rows, solver_counts


def build_candidate_scores(
    affinity_matrix: np.ndarray,
    src_sensitivity: np.ndarray,
    tgt_sensitivity: np.ndarray,
    alpha: float = 1.0,
    beta: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    affinity = normalized_matrix(affinity_matrix)
    src_norm = minmax_normalize(src_sensitivity)
    tgt_norm = minmax_normalize(tgt_sensitivity)
    sensitivity_pair = 0.5 * src_norm[:, None] + 0.5 * tgt_norm[None, :]
    candidate_score = alpha * affinity + beta * sensitivity_pair
    return affinity, sensitivity_pair, candidate_score


def _topk_indices(values: np.ndarray, k: int) -> np.ndarray:
    k = max(1, min(int(k), len(values)))
    return np.argsort(-values, kind="mergesort")[:k]


def _topk_union_mask(score: np.ndarray, k: int) -> np.ndarray:
    n_src, n_tgt = score.shape
    mask = np.zeros((n_src, n_tgt), dtype=bool)
    for src_idx in range(n_src):
        mask[src_idx, _topk_indices(score[src_idx], k)] = True
    for tgt_idx in range(n_tgt):
        mask[_topk_indices(score[:, tgt_idx], k), tgt_idx] = True
    return mask


def apply_candidate_pruning(
    method: str,
    k: int,
    affinity: np.ndarray,
    sensitivity_pair: np.ndarray,
    candidate_score: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, object]]:
    n_src, n_tgt = affinity.shape
    if method == "full_gm":
        mask = np.ones((n_src, n_tgt), dtype=bool)
    elif method == "random_topk":
        mask = _topk_union_mask(deterministic_random_scores(seed, method, affinity.shape), k)
    elif method == "affinity_topk":
        mask = _topk_union_mask(affinity, k)
    elif method == "sensitivity_topk":
        mask = _topk_union_mask(candidate_score, k)
    elif method == "sensitivity_only_topk":
        mask = _topk_union_mask(sensitivity_pair, k)
    else:
        raise ValueError(f"Unknown pruning method: {method}")

    isolated_src = np.where(mask.sum(axis=1) == 0)[0]
    isolated_tgt = np.where(mask.sum(axis=0) == 0)[0]
    repair_count = 0
    repair_score = candidate_score if method in {"sensitivity_topk", "sensitivity_only_topk"} else affinity
    if method == "random_topk":
        repair_score = deterministic_random_scores(seed, f"{method}_repair", affinity.shape)
    for src_idx in isolated_src:
        mask[src_idx, int(np.argmax(repair_score[src_idx]))] = True
        repair_count += 1
    for tgt_idx in isolated_tgt:
        mask[int(np.argmax(repair_score[:, tgt_idx])), tgt_idx] = True
        repair_count += 1

    return mask, {
        "isolated_src_count_before_repair": int(len(isolated_src)),
        "isolated_tgt_count_before_repair": int(len(isolated_tgt)),
        "candidate_validity_repair_count": int(repair_count),
    }


def connected_components(mask: np.ndarray) -> List[Tuple[List[int], List[int], int]]:
    n_src, n_tgt = mask.shape
    src_neighbors = {idx: np.where(mask[idx])[0].tolist() for idx in range(n_src)}
    tgt_neighbors = {idx: np.where(mask[:, idx])[0].tolist() for idx in range(n_tgt)}
    seen_src = set()
    seen_tgt = set()
    components = []

    for start_src in range(n_src):
        if start_src in seen_src:
            continue
        src_nodes = set()
        tgt_nodes = set()
        queue = deque([("src", start_src)])
        while queue:
            kind, idx = queue.popleft()
            if kind == "src":
                if idx in seen_src:
                    continue
                seen_src.add(idx)
                src_nodes.add(idx)
                for tgt_idx in src_neighbors[idx]:
                    if tgt_idx not in seen_tgt:
                        queue.append(("tgt", tgt_idx))
            else:
                if idx in seen_tgt:
                    continue
                seen_tgt.add(idx)
                tgt_nodes.add(idx)
                for src_idx in tgt_neighbors[idx]:
                    if src_idx not in seen_src:
                        queue.append(("src", src_idx))
        if src_nodes or tgt_nodes:
            src_sorted = sorted(src_nodes)
            tgt_sorted = sorted(tgt_nodes)
            edge_count = int(mask[np.ix_(src_sorted, tgt_sorted)].sum()) if src_sorted and tgt_sorted else 0
            components.append((src_sorted, tgt_sorted, edge_count))

    for start_tgt in range(n_tgt):
        if start_tgt not in seen_tgt:
            components.append(([], [start_tgt], 0))
    return components


def component_lookup(mask: np.ndarray) -> Tuple[Dict[int, int], Dict[int, int]]:
    src_component: Dict[int, int] = {}
    tgt_component: Dict[int, int] = {}
    for component_id, (src_nodes, tgt_nodes, _) in enumerate(connected_components(mask)):
        for src_idx in src_nodes:
            src_component[src_idx] = component_id
        for tgt_idx in tgt_nodes:
            tgt_component[tgt_idx] = component_id
    return src_component, tgt_component


def gt_pair_retention(mask: np.ndarray, gt_perm: np.ndarray) -> float:
    gt = np.asarray(gt_perm, dtype=np.int64)
    retained = [bool(mask[src_idx, int(tgt_idx)]) for src_idx, tgt_idx in enumerate(gt)]
    return float(np.mean(retained)) if retained else 0.0


def gt_same_component_retention(mask: np.ndarray, gt_perm: np.ndarray) -> float:
    src_component, tgt_component = component_lookup(mask)
    gt = np.asarray(gt_perm, dtype=np.int64)
    retained = [
        src_component.get(src_idx) == tgt_component.get(int(tgt_idx))
        for src_idx, tgt_idx in enumerate(gt)
    ]
    return float(np.mean(retained)) if retained else 0.0


def assignment_subset_of_candidates(assignments: np.ndarray, mask: np.ndarray) -> bool:
    for src_idx, tgt_idx in np.asarray(assignments, dtype=np.int64):
        if src_idx < 0 or tgt_idx < 0 or src_idx >= mask.shape[0] or tgt_idx >= mask.shape[1]:
            return False
        if not bool(mask[int(src_idx), int(tgt_idx)]):
            return False
    return True


def _linear_assign(
    src_indices: Sequence[int],
    tgt_indices: Sequence[int],
    scores: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[int, int]], str]:
    if not src_indices or not tgt_indices:
        return [], ""
    score = np.asarray(scores, dtype=np.float64)
    if valid_mask is None:
        valid = np.ones_like(score, dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
    if not valid.any():
        return [], "no_valid_candidate_edges"

    masked_score = score.copy()
    masked_score[~valid] = -1e9
    warning = ""
    if linear_sum_assignment is None:
        assignments = []
        used_tgt = set()
        for row in np.argsort(-np.max(masked_score, axis=1), kind="mergesort"):
            for col in np.argsort(-masked_score[row], kind="mergesort"):
                if int(col) not in used_tgt and valid[row, col]:
                    assignments.append((int(src_indices[int(row)]), int(tgt_indices[int(col)])))
                    used_tgt.add(int(col))
                    break
        if len(assignments) < min(len(src_indices), len(tgt_indices)):
            warning = "partial_masked_assignment"
        return assignments, warning

    row_ind, col_ind = linear_sum_assignment(-masked_score)
    assignments = []
    invalid_count = 0
    for row, col in zip(row_ind, col_ind):
        if valid[row, col]:
            assignments.append((int(src_indices[int(row)]), int(tgt_indices[int(col)])))
        else:
            invalid_count += 1
    if invalid_count:
        warning = f"filtered_invalid_assignments:{invalid_count}"
    if len(assignments) < min(len(src_indices), len(tgt_indices)):
        warning = ";".join(item for item in [warning, "partial_masked_assignment"] if item)
    return assignments, warning


def _local_accuracy(assignments: Sequence[Tuple[int, int]], gt_perm: np.ndarray) -> object:
    if not assignments:
        return ""
    correct = sum(1 for src_idx, tgt_idx in assignments if int(gt_perm[int(src_idx)]) == int(tgt_idx))
    return float(correct / len(assignments))


def _detail_row(
    case_id: str,
    method: str,
    evaluation_mode: str,
    k: int,
    component_id: int,
    src_indices: Sequence[int],
    tgt_indices: Sequence[int],
    edge_count: int,
    local_solver: str,
    hard_mask_enforced: bool,
    local_assignments: Sequence[Tuple[int, int]],
    mask: np.ndarray,
    gt_perm: np.ndarray,
    warning: str,
) -> Dict[str, object]:
    n_src_c = len(src_indices)
    n_tgt_c = len(tgt_indices)
    denom = n_src_c * n_tgt_c
    return {
        "case_id": case_id,
        "method": method,
        "evaluation_mode": evaluation_mode,
        "k": k,
        "component_id": component_id,
        "n_src_component": n_src_c,
        "n_tgt_component": n_tgt_c,
        "num_candidate_edges_component": edge_count,
        "candidate_density_component": float(edge_count / denom) if denom else 0.0,
        "local_solver": local_solver,
        "hard_mask_enforced": bool(hard_mask_enforced),
        "local_assignment_count": len(local_assignments),
        "local_assignment_subset_of_candidates": assignment_subset_of_candidates(assignment_array(local_assignments), mask),
        "local_warning": warning,
    }


def run_component_matching(
    src_features: np.ndarray,
    tgt_features: np.ndarray,
    affinity: np.ndarray,
    mask: np.ndarray,
    gt_perm: np.ndarray,
    case_id: str,
    method: str,
    k: int,
    evaluation_mode: str,
    checkpoint_dir: Optional[str] = None,
    use_reranking: bool = False,
) -> ComponentMatchResult:
    if evaluation_mode not in {"partition_only", "strict_masked_pruning"}:
        raise ValueError(f"Unknown evaluation_mode: {evaluation_mode}")

    assignments: List[Tuple[int, int]] = []
    details: List[Dict[str, object]] = []
    solver_time_ms = 0.0
    solver_counts = Counter()
    local_gm_count = 0
    local_gm_score_masked_count = 0
    hungarian_count = 0
    component_cost = 0.0
    hard_mask = evaluation_mode == "strict_masked_pruning"

    for component_id, (src_indices, tgt_indices, edge_count) in enumerate(connected_components(mask)):
        n_src_c = len(src_indices)
        n_tgt_c = len(tgt_indices)
        component_cost += float((n_src_c**3) * (n_tgt_c**3))
        local_assignments: List[Tuple[int, int]] = []
        warning = ""

        if n_src_c == 1 and n_tgt_c == 1:
            local_solver = "direct_1x1"
            local_assignments = [(src_indices[0], tgt_indices[0])]
            solver_counts.update([local_solver])
        elif evaluation_mode == "partition_only" and n_src_c == n_tgt_c and n_src_c > 1:
            local_solver = "local_graphnet"
            local_result = run_graphnet_debug(
                src_features[src_indices],
                tgt_features[tgt_indices],
                checkpoint_dir=checkpoint_dir,
                seq_name="MOT17-05",
                reid_thr=-1.1,
                use_reranking=use_reranking,
            )
            solver_time_ms += float(local_result.solver_time_ms)
            solver_counts.update([local_result.solver_status])
            local_gm_count += 1
            local_assignments = [
                (src_indices[int(local_src)], tgt_indices[int(local_tgt)])
                for local_src, local_tgt in local_result.assignment
            ]
        elif evaluation_mode == "strict_masked_pruning" and n_src_c == n_tgt_c and n_src_c > 1:
            local_solver = "local_gm_score_masked"
            local_result = run_graphnet_debug(
                src_features[src_indices],
                tgt_features[tgt_indices],
                checkpoint_dir=checkpoint_dir,
                seq_name="MOT17-05",
                reid_thr=-1.1,
                use_reranking=use_reranking,
            )
            solver_time_ms += float(local_result.solver_time_ms)
            solver_counts.update([local_result.solver_status])
            local_gm_count += 1
            local_gm_score_masked_count += 1
            local_mask = mask[np.ix_(src_indices, tgt_indices)]
            local_assignments, warning = _linear_assign(
                src_indices,
                tgt_indices,
                local_result.score_map,
                valid_mask=local_mask,
            )
        else:
            local_solver = "masked_hungarian_repair" if hard_mask else "hungarian_repair"
            local_mask = mask[np.ix_(src_indices, tgt_indices)] if hard_mask else None
            local_assignments, warning = _linear_assign(
                src_indices,
                tgt_indices,
                affinity[np.ix_(src_indices, tgt_indices)] if src_indices and tgt_indices else np.zeros((0, 0)),
                valid_mask=local_mask,
            )
            hungarian_count += 1
            solver_counts.update([local_solver])

        assignments.extend(local_assignments)
        details.append(
            _detail_row(
                case_id,
                method,
                evaluation_mode,
                k,
                component_id,
                src_indices,
                tgt_indices,
                edge_count,
                local_solver,
                hard_mask,
                local_assignments,
                mask,
                gt_perm,
                warning,
            )
        )

    assigned_src = {src for src, _ in assignments}
    assigned_tgt = {tgt for _, tgt in assignments}
    remaining_src = [idx for idx in range(src_features.shape[0]) if idx not in assigned_src]
    remaining_tgt = [idx for idx in range(tgt_features.shape[0]) if idx not in assigned_tgt]
    final_repair = 0
    if hard_mask and remaining_src and remaining_tgt:
        local_solver = "final_masked_hungarian_repair" if hard_mask else "final_hungarian_repair"
        local_mask = mask[np.ix_(remaining_src, remaining_tgt)] if hard_mask else None
        repair_assignments, warning = _linear_assign(
            remaining_src,
            remaining_tgt,
            affinity[np.ix_(remaining_src, remaining_tgt)],
            valid_mask=local_mask,
        )
        assignments.extend(repair_assignments)
        final_repair = 1
        hungarian_count += 1
        solver_counts.update([local_solver])
        details.append(
            _detail_row(
                case_id,
                method,
                evaluation_mode,
                k,
                len(details),
                remaining_src,
                remaining_tgt,
                int(mask[np.ix_(remaining_src, remaining_tgt)].sum()),
                local_solver,
                hard_mask,
                repair_assignments,
                mask,
                gt_perm,
                warning,
            )
        )

    return ComponentMatchResult(
        assignment=assignments,
        details=details,
        solver_time_ms=solver_time_ms,
        solver_status_counts=solver_counts,
        local_gm_component_count=local_gm_count,
        local_gm_score_masked_count=local_gm_score_masked_count,
        hungarian_repair_component_count=hungarian_count,
        final_repair_used_count=final_repair,
        method_component_cost_proxy=component_cost,
    )


def assignment_array(assignments: Iterable[Tuple[int, int]]) -> np.ndarray:
    values = list(assignments)
    if not values:
        return np.zeros((0, 2), dtype=np.int64)
    values = sorted((int(src), int(tgt)) for src, tgt in values)
    return np.asarray(values, dtype=np.int64)


def count_correct(assignments: np.ndarray, gt_perm: np.ndarray) -> int:
    mapping = assignment_to_src_mapping(assignments, len(gt_perm))
    return int(np.sum(mapping == np.asarray(gt_perm, dtype=np.int64)))


def solver_counts_to_string(counts: Counter) -> str:
    return ";".join(f"{key}:{counts[key]}" for key in sorted(counts))
