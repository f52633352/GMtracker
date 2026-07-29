from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None

from experiments.fgap_stage1.candidate_pruning import connected_components
from experiments.fgap_stage1.forgetting_probe import compute_probe_metrics, perturb_node_features
from experiments.fgap_stage1.gmtracker_debug_adapter import run_graphnet_debug
from experiments.fgap_stage1.sensitivity_metrics import add_composite_sensitivity, has_nan_inf, minmax_normalize
from experiments.fgap_stage2.mot_pairwise_dataset import bbox_iou_matrix
from experiments.fgap_stage2.repair_diagnostics import component_has_covering_matching


METHODS = [
    "fgap_no_llm",
    "llm_probe_selection",
    "llm_candidate_prior",
    "llm_strategy_gate",
    "llm_hybrid",
]


@dataclass
class BaseCase:
    case_id: str
    sequence: str
    frame: int
    src_features: np.ndarray
    tgt_features: np.ndarray
    affinity: np.ndarray
    score_map: np.ndarray
    baseline_assignment: np.ndarray
    iou_matrix: np.ndarray
    baseline_solver_status: str
    baseline_solver_time_ms: float


def topk_mask(score: np.ndarray, k: int) -> np.ndarray:
    values = np.asarray(score, dtype=np.float64)
    n_src, n_tgt = values.shape
    mask = np.zeros((n_src, n_tgt), dtype=bool)
    row_k = max(1, min(int(k), n_tgt))
    col_k = max(1, min(int(k), n_src))
    for src_idx in range(n_src):
        mask[src_idx, np.argsort(-values[src_idx], kind="mergesort")[:row_k]] = True
    for tgt_idx in range(n_tgt):
        mask[np.argsort(-values[:, tgt_idx], kind="mergesort")[:col_k], tgt_idx] = True
    return mask


def component_cost(mask: np.ndarray) -> float:
    return float(sum((len(src) ** 3) * (len(tgt) ** 3) for src, tgt, _ in connected_components(mask)))


def assignment_agreement(a: Sequence[Tuple[int, int]], b: Sequence[Tuple[int, int]]) -> float:
    set_a = set((int(x), int(y)) for x, y in a)
    set_b = set((int(x), int(y)) for x, y in b)
    return float(len(set_a & set_b) / max(1, len(set_a | set_b)))


def _linear_assign(score: np.ndarray, mask: np.ndarray) -> List[Tuple[int, int]]:
    score = np.asarray(score, dtype=np.float64)
    valid = np.asarray(mask, dtype=bool)
    if score.size == 0 or not valid.any():
        return []
    masked = score.copy()
    masked[~valid] = -1e9
    if linear_sum_assignment is None:
        assignments = []
        used_tgt = set()
        for row in np.argsort(-np.max(masked, axis=1), kind="mergesort"):
            for col in np.argsort(-masked[int(row)], kind="mergesort"):
                if int(col) not in used_tgt and valid[int(row), int(col)]:
                    assignments.append((int(row), int(col)))
                    used_tgt.add(int(col))
                    break
        return assignments
    rows, cols = linear_sum_assignment(-masked)
    return [(int(row), int(col)) for row, col in zip(rows, cols) if valid[int(row), int(col)]]


def assign_with_mask(score_map: np.ndarray, affinity: np.ndarray, mask: np.ndarray) -> Tuple[List[Tuple[int, int]], int]:
    assignments = _linear_assign(score_map, mask)
    repair_count = 0
    if len(assignments) < min(mask.shape):
        repair_count += 1
        missing_src = [idx for idx in range(mask.shape[0]) if idx not in {src for src, _ in assignments}]
        missing_tgt = [idx for idx in range(mask.shape[1]) if idx not in {tgt for _, tgt in assignments}]
        if missing_src and missing_tgt:
            repair_mask = mask[np.ix_(missing_src, missing_tgt)]
            extra = _linear_assign(np.asarray(affinity)[np.ix_(missing_src, missing_tgt)], repair_mask)
            assignments.extend((missing_src[src], missing_tgt[tgt]) for src, tgt in extra)
    return sorted(set(assignments)), repair_count


def proxy_node_scores(affinity: np.ndarray, iou_matrix: Optional[np.ndarray], candidate_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    affinity = np.asarray(affinity, dtype=np.float64)
    n_src, n_tgt = affinity.shape
    src_sorted = np.sort(affinity, axis=1)
    tgt_sorted = np.sort(affinity, axis=0)
    src_margin = src_sorted[:, -1] - (src_sorted[:, -2] if n_tgt > 1 else 0.0)
    tgt_margin = tgt_sorted[-1, :] - (tgt_sorted[-2, :] if n_src > 1 else 0.0)
    src_risk = 1.0 - minmax_normalize(src_margin)
    tgt_risk = 1.0 - minmax_normalize(tgt_margin)
    if candidate_mask is not None:
        mask = np.asarray(candidate_mask, dtype=bool)
        src_risk += 0.25 * minmax_normalize(mask.sum(axis=1))
        tgt_risk += 0.25 * minmax_normalize(mask.sum(axis=0))
    if iou_matrix is not None and np.asarray(iou_matrix).shape == affinity.shape:
        iou = np.asarray(iou_matrix, dtype=np.float64)
        src_risk += 0.25 * (1.0 - minmax_normalize(np.max(iou, axis=1)))
        tgt_risk += 0.25 * (1.0 - minmax_normalize(np.max(iou, axis=0)))
    return src_risk, tgt_risk


def select_proxy_nodes(src_scores: np.ndarray, tgt_scores: np.ndarray, budget: int) -> Tuple[List[int], List[int]]:
    entries = [("src", idx, float(value)) for idx, value in enumerate(src_scores)]
    entries.extend(("tgt", idx, float(value)) for idx, value in enumerate(tgt_scores))
    entries.sort(key=lambda item: (-item[2], item[0], item[1]))
    src: List[int] = []
    tgt: List[int] = []
    for side, idx, _ in entries[: max(0, int(budget))]:
        if side == "src":
            src.append(int(idx))
        else:
            tgt.append(int(idx))
    return src, tgt


def fill_probe_budget(
    llm_src: Sequence[int],
    llm_tgt: Sequence[int],
    src_proxy: np.ndarray,
    tgt_proxy: np.ndarray,
    budget: int,
) -> Tuple[List[int], List[int]]:
    src = []
    tgt = []
    for idx in llm_src:
        if 0 <= int(idx) < len(src_proxy) and int(idx) not in src and len(src) + len(tgt) < budget:
            src.append(int(idx))
    for idx in llm_tgt:
        if 0 <= int(idx) < len(tgt_proxy) and int(idx) not in tgt and len(src) + len(tgt) < budget:
            tgt.append(int(idx))
    proxy_src, proxy_tgt = select_proxy_nodes(src_proxy, tgt_proxy, budget=len(src_proxy) + len(tgt_proxy))
    for side, idx in [("src", idx) for idx in proxy_src] + [("tgt", idx) for idx in proxy_tgt]:
        if len(src) + len(tgt) >= budget:
            break
        if side == "src" and idx not in src:
            src.append(int(idx))
        if side == "tgt" and idx not in tgt:
            tgt.append(int(idx))
    return src, tgt


def compute_budgeted_sensitivity(
    base: BaseCase,
    selected_src: Sequence[int],
    selected_tgt: Sequence[int],
    operator: str,
    checkpoint_dir: Optional[str],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, object]], Counter]:
    n_src, n_tgt = base.affinity.shape
    src_sens = np.zeros((n_src,), dtype=np.float64)
    tgt_sens = np.zeros((n_tgt,), dtype=np.float64)
    rows: List[Dict[str, object]] = []
    counts = Counter()
    dummy_gt = np.asarray([idx % max(1, n_tgt) for idx in range(n_src)], dtype=np.int64)

    for side, selected in (("src", selected_src), ("tgt", selected_tgt)):
        side_rows: List[Dict[str, object]] = []
        for node_idx in selected:
            perturbation = perturb_node_features(
                base.src_features,
                base.tgt_features,
                side=side,
                node_idx=int(node_idx),
                operator=operator,
                case_seed=seed,
                sigma=0.25,
            )
            perturbed = run_graphnet_debug(
                perturbation.src_features,
                perturbation.tgt_features,
                checkpoint_dir=checkpoint_dir,
                seq_name="MOT17-05",
                reid_thr=-1.1,
                use_reranking=False,
            )
            counts.update([perturbed.solver_status])
            metrics = compute_probe_metrics(
                baseline=type("Baseline", (), {"score_map": base.score_map, "assignment": base.baseline_assignment, "graphpack": None})(),
                perturbed=perturbed,
                gt_perm=dummy_gt,
            )
            row = {"side": side, "node_idx": int(node_idx), "operator": operator, **metrics}
            side_rows.append(row)
            rows.append(row)
        if side_rows:
            add_composite_sensitivity(side_rows)
            for row in side_rows:
                if side == "src":
                    src_sens[int(row["node_idx"])] = float(row["sensitivity_score"])
                else:
                    tgt_sens[int(row["node_idx"])] = float(row["sensitivity_score"])
    return src_sens, tgt_sens, rows, counts


def candidate_score(
    affinity: np.ndarray,
    src_sensitivity: np.ndarray,
    tgt_sensitivity: np.ndarray,
    iou_matrix: Optional[np.ndarray],
    llm_edges: Sequence[Sequence[int]],
    alpha: float = 1.0,
    beta: float = 0.5,
    gamma: float = 0.25,
    delta: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    aff = minmax_normalize(np.asarray(affinity, dtype=np.float64).reshape(-1)).reshape(np.asarray(affinity).shape)
    src_norm = minmax_normalize(src_sensitivity)
    tgt_norm = minmax_normalize(tgt_sensitivity)
    sens_pair = 0.5 * src_norm[:, None] + 0.5 * tgt_norm[None, :]
    if iou_matrix is not None and np.asarray(iou_matrix).shape == aff.shape:
        motion = minmax_normalize(np.asarray(iou_matrix, dtype=np.float64).reshape(-1)).reshape(aff.shape)
    else:
        motion = np.zeros_like(aff)
    prior = np.zeros_like(aff)
    for edge in llm_edges:
        if len(edge) != 2:
            continue
        src_idx, tgt_idx = int(edge[0]), int(edge[1])
        if 0 <= src_idx < prior.shape[0] and 0 <= tgt_idx < prior.shape[1]:
            prior[src_idx, tgt_idx] = 1.0
    return sens_pair, prior, alpha * aff + beta * sens_pair + gamma * motion + delta * prior


def strategy_mask(
    strategy: str,
    score: np.ndarray,
    affinity: np.ndarray,
    iou_matrix: np.ndarray,
    k: int,
    max_k: int = 4,
) -> Tuple[np.ndarray, int, bool]:
    if strategy == "fullgm_fallback":
        return np.ones_like(score, dtype=bool), int(max(k, score.shape[0], score.shape[1])), True
    if strategy == "fixed_k":
        return topk_mask(score, k), int(k), False
    if strategy == "affinity_union":
        return topk_mask(score, k) | topk_mask(affinity, k), int(k), False
    if strategy == "motion_union":
        return topk_mask(score, k) | topk_mask(iou_matrix, k), int(k), False
    if strategy != "adaptive_k":
        strategy = "adaptive_k"
    last = topk_mask(score, k)
    final_k = int(k)
    for cur_k in range(int(k), int(max_k) + 1):
        last = topk_mask(score, cur_k)
        final_k = int(cur_k)
        if all(component_has_covering_matching(last, src, tgt) for src, tgt, _ in connected_components(last)):
            break
    return last, final_k, False


def method_strategy(method: str, prediction: Dict[str, object]) -> str:
    if method == "fgap_no_llm":
        return "adaptive_k"
    if method in {"llm_strategy_gate", "llm_hybrid"}:
        return str(prediction.get("recommended_strategy", "adaptive_k"))
    if method == "llm_candidate_prior":
        return "adaptive_k"
    if method == "llm_probe_selection":
        return "adaptive_k"
    return "adaptive_k"


def run_base_case(case, checkpoint_dir: Optional[str], reid_thr: float = -1.1) -> BaseCase:
    iou = bbox_iou_matrix(case.src_bboxes, case.tgt_bboxes)
    result = run_graphnet_debug(
        case.src_features,
        case.tgt_features,
        checkpoint_dir=checkpoint_dir,
        seq_name="MOT17-05",
        iou=iou,
        kf_gate=np.zeros_like(iou, dtype=np.float32),
        reid_thr=reid_thr,
        use_reranking=False,
    )
    graphpack = result.graphpack
    if graphpack is None:
        raise RuntimeError("GraphPack output is required for Stage 7A.")
    affinity = graphpack.B_solver if graphpack.B_solver is not None else graphpack.B_raw
    return BaseCase(
        case_id=case.case_id,
        sequence=case.sequence,
        frame=int(case.frame),
        src_features=case.src_features,
        tgt_features=case.tgt_features,
        affinity=np.asarray(affinity, dtype=np.float64),
        score_map=np.asarray(result.score_map, dtype=np.float64),
        baseline_assignment=np.asarray(result.assignment, dtype=np.int64),
        iou_matrix=iou,
        baseline_solver_status=result.solver_status,
        baseline_solver_time_ms=float(result.solver_time_ms),
    )


def run_method(
    method: str,
    base: BaseCase,
    prediction: Dict[str, object],
    proxy_src: np.ndarray,
    proxy_tgt: np.ndarray,
    probe_budget_nodes: int,
    operator: str,
    checkpoint_dir: Optional[str],
    k: int,
    delta: float,
    sensitivity_cache: Optional[Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Tuple[np.ndarray, np.ndarray, List[Dict[str, object]], Counter]]] = None,
) -> Dict[str, object]:
    if method in {"llm_probe_selection", "llm_hybrid"}:
        selected_src, selected_tgt = fill_probe_budget(
            prediction.get("probe_nodes_src", []),
            prediction.get("probe_nodes_tgt", []),
            proxy_src,
            proxy_tgt,
            probe_budget_nodes,
        )
    else:
        selected_src, selected_tgt = select_proxy_nodes(proxy_src, proxy_tgt, probe_budget_nodes)

    cache_key = (tuple(selected_src), tuple(selected_tgt))
    if sensitivity_cache is not None and cache_key in sensitivity_cache:
        src_sens, tgt_sens, probe_rows, sensitivity_counts = sensitivity_cache[cache_key]
    else:
        src_sens, tgt_sens, probe_rows, sensitivity_counts = compute_budgeted_sensitivity(
            base,
            selected_src,
            selected_tgt,
            operator=operator,
            checkpoint_dir=checkpoint_dir,
            seed=int(base.frame),
        )
        if sensitivity_cache is not None:
            sensitivity_cache[cache_key] = (src_sens, tgt_sens, probe_rows, sensitivity_counts)
    edges = prediction.get("candidate_priority_edges", []) if method in {"llm_candidate_prior", "llm_hybrid"} else []
    sensitivity_pair, llm_prior, score = candidate_score(
        base.affinity,
        src_sens,
        tgt_sens,
        base.iou_matrix,
        edges,
        delta=delta if edges else 0.0,
    )
    strategy = method_strategy(method, prediction)
    if method == "fgap_no_llm":
        mask, final_k, fallback = strategy_mask("adaptive_k", score, base.affinity, base.iou_matrix, k, max_k=4)
        mask = mask | topk_mask(base.affinity, k) | topk_mask(base.iou_matrix, k)
    else:
        mask, final_k, fallback = strategy_mask(strategy, score, base.affinity, base.iou_matrix, k, max_k=4)
    assignments, repair_count = assign_with_mask(base.score_map, base.affinity, mask)
    has_nan, has_inf = has_nan_inf(base.affinity, sensitivity_pair, llm_prior, score, base.score_map)
    full_cost = float((mask.shape[0] ** 3) * (mask.shape[1] ** 3)) if mask.size else 1.0
    comp_cost = component_cost(mask)
    graphnet_calls = 1 + len(probe_rows)
    scs_calls = int("scs" in base.baseline_solver_status.lower()) + sum(
        int("scs" in str(key).lower()) * int(value) for key, value in sensitivity_counts.items()
    )
    return {
        "method": method,
        "case_id": base.case_id,
        "sequence": base.sequence,
        "frame": int(base.frame),
        "n_src": int(mask.shape[0]),
        "n_tgt": int(mask.shape[1]),
        "k": int(k),
        "final_k": int(final_k),
        "strategy": strategy,
        "probe_nodes_src": " ".join(str(idx) for idx in selected_src),
        "probe_nodes_tgt": " ".join(str(idx) for idx in selected_tgt),
        "probe_count": int(len(probe_rows)),
        "graphnet_call_count": int(graphnet_calls),
        "scs_call_count": int(scs_calls),
        "candidate_before": int(mask.shape[0] * mask.shape[1]),
        "candidate_after": int(mask.sum()),
        "candidate_reduction": float(1.0 - int(mask.sum()) / max(1, mask.shape[0] * mask.shape[1])),
        "component_cost_reduction": float(1.0 - comp_cost / full_cost) if full_cost else 0.0,
        "assignments": assignments,
        "assignment_count": int(len(assignments)),
        "fallback_used": bool(fallback),
        "fallback_rate": float(bool(fallback)),
        "repair_count": int(repair_count),
        "repair_rate": float(bool(repair_count)),
        "invariant_passed": bool(not has_nan and not has_inf),
        "invariant_pass_rate": float(not has_nan and not has_inf),
        "has_nan": bool(has_nan),
        "has_inf": bool(has_inf),
        "llm_prior_edge_count": int(np.sum(llm_prior > 0)),
        "sensitivity_src": src_sens,
        "sensitivity_tgt": tgt_sens,
        "mask": mask,
        "runtime_ms": 0.0,
    }
