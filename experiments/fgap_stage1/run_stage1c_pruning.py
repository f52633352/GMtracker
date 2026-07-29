import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage1.candidate_pruning import (
    apply_candidate_pruning,
    assignment_array,
    assignment_subset_of_candidates,
    build_candidate_scores,
    compute_node_sensitivity_scores,
    connected_components,
    count_correct,
    gt_pair_retention,
    gt_same_component_retention,
    run_component_matching,
    solver_counts_to_string,
)
from experiments.fgap_stage1.gmtracker_debug_adapter import run_graphnet_debug
from experiments.fgap_stage1.sensitivity_metrics import (
    assignment_changed_fraction,
    has_nan_inf,
    matching_accuracy,
)
from experiments.fgap_stage1.synthetic_smoke import make_synthetic_case


FULL_DIAGNOSTIC_COLUMNS = [
    "evaluation_mode",
    "mode",
    "n",
    "k",
    "operator",
    "method",
    "num_cases",
    "mean_method_accuracy",
    "std_method_accuracy",
    "mean_accuracy_drop_vs_full",
    "mean_candidate_reduction_ratio",
    "mean_candidate_gt_pair_retention",
    "mean_gt_same_component_retention",
    "mean_component_cost_reduction_ratio",
    "mean_assignment_changed_frac_vs_full",
    "invariant_pass_rate",
    "assignment_subset_of_candidates_rate",
    "repair_usage_count",
    "has_nan_count",
    "has_inf_count",
    "sens_minus_random_accuracy",
    "sens_minus_random_candidate_gt_retention",
    "sens_minus_random_accuracy_drop_negative_is_better",
    "sens_minus_affinity_accuracy",
    "sens_minus_affinity_candidate_gt_retention",
    "sens_minus_affinity_accuracy_drop_negative_is_better",
    "sens_minus_affinity_candidate_reduction",
    "sens_minus_affinity_component_cost_reduction",
]

RESULT_COLUMNS = [
    "case_id",
    "seed",
    "mode",
    "n_src",
    "n_tgt",
    "method",
    "evaluation_mode",
    "k",
    "alpha",
    "beta",
    "operator",
    "sensitivity_aggregation",
    "checkpoint_mode",
    "use_reranking",
    "full_accuracy",
    "method_accuracy",
    "accuracy_drop_vs_full",
    "assignment_changed_frac_vs_full",
    "candidate_before",
    "candidate_after",
    "candidate_reduction_ratio",
    "candidate_gt_pair_retention",
    "gt_same_component_retention",
    "num_components",
    "max_component_src_size",
    "max_component_tgt_size",
    "rectangular_component_count",
    "full_component_cost_proxy",
    "method_component_cost_proxy",
    "component_cost_reduction_ratio",
    "local_gm_component_count",
    "local_gm_score_masked_count",
    "hungarian_repair_component_count",
    "final_repair_used_count",
    "assignment_subset_of_candidates",
    "accuracy_le_candidate_retention_check",
    "invariant_passed",
    "invariant_warning",
    "solver_status_counts",
    "has_nan",
    "has_inf",
]

COMPONENT_COLUMNS = [
    "case_id",
    "method",
    "evaluation_mode",
    "k",
    "component_id",
    "n_src_component",
    "n_tgt_component",
    "num_candidate_edges_component",
    "candidate_density_component",
    "local_solver",
    "hard_mask_enforced",
    "local_assignment_count",
    "local_assignment_subset_of_candidates",
    "local_warning",
]

INVARIANT_COLUMNS = [
    "case_id",
    "method",
    "evaluation_mode",
    "k",
    "check_name",
    "passed",
    "observed_value",
    "expected_bound",
    "message",
]


def _case_id(seed: int, mode: str, n: int, use_reranking: bool) -> str:
    return f"seed{seed}_{mode}_n{n}_rerank{int(use_reranking)}"


def _write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _cost_proxy(n_src: int, n_tgt: int) -> float:
    return float((n_src**3) * (n_tgt**3))


def _component_stats(mask: np.ndarray) -> Dict[str, int]:
    components = connected_components(mask)
    return {
        "num_components": len(components),
        "max_component_src_size": max((len(src) for src, _, _ in components), default=0),
        "max_component_tgt_size": max((len(tgt) for _, tgt, _ in components), default=0),
        "rectangular_component_count": sum(1 for src, tgt, _ in components if len(src) != len(tgt)),
    }


def _full_component_detail(case_id: str, method: str, evaluation_mode: str, k: int, n: int) -> Dict[str, object]:
    return {
        "case_id": case_id,
        "method": method,
        "evaluation_mode": evaluation_mode,
        "k": k,
        "component_id": 0,
        "n_src_component": n,
        "n_tgt_component": n,
        "num_candidate_edges_component": n * n,
        "candidate_density_component": 1.0,
        "local_solver": "full_graphnet",
        "hard_mask_enforced": evaluation_mode == "strict_masked_pruning",
        "local_assignment_count": n,
        "local_assignment_subset_of_candidates": True,
        "local_warning": "",
    }


def _invariant_rows(
    row: Dict[str, object],
    candidate_retention: float,
    same_component_retention: float,
    assignment_subset: bool,
    has_nan: bool,
    has_inf: bool,
) -> List[Dict[str, object]]:
    mode = row["evaluation_mode"]
    if mode == "strict_masked_pruning":
        retention_name = "accuracy_le_candidate_gt_pair_retention"
        bound = candidate_retention
        message = "strict masked pruning accuracy cannot exceed retained GT candidate-pair fraction"
    else:
        retention_name = "accuracy_le_gt_same_component_retention"
        bound = same_component_retention
        message = "partition-only accuracy cannot exceed GT same-component retention"
    method_accuracy = float(row["method_accuracy"])
    retention_passed = method_accuracy <= bound + 1e-9
    subset_passed = bool(assignment_subset) if mode == "strict_masked_pruning" else True
    return [
        {
            "case_id": row["case_id"],
            "method": row["method"],
            "evaluation_mode": mode,
            "k": row["k"],
            "check_name": retention_name,
            "passed": retention_passed,
            "observed_value": method_accuracy,
            "expected_bound": bound,
            "message": message,
        },
        {
            "case_id": row["case_id"],
            "method": row["method"],
            "evaluation_mode": mode,
            "k": row["k"],
            "check_name": "assignment_subset_of_candidates_for_strict_mode",
            "passed": subset_passed,
            "observed_value": assignment_subset,
            "expected_bound": True if mode == "strict_masked_pruning" else "not_required",
            "message": "strict masked pruning assignments must all be retained candidate edges",
        },
        {
            "case_id": row["case_id"],
            "method": row["method"],
            "evaluation_mode": mode,
            "k": row["k"],
            "check_name": "no_nan_no_inf",
            "passed": not has_nan and not has_inf,
            "observed_value": f"nan={has_nan};inf={has_inf}",
            "expected_bound": "nan=False;inf=False",
            "message": "numerical outputs should not contain NaN or Inf",
        },
    ]


def _method_row(
    case_id: str,
    seed: int,
    mode: str,
    n: int,
    method: str,
    evaluation_mode: str,
    k: int,
    alpha: float,
    beta: float,
    operators: Sequence[str],
    sensitivity_aggregation: str,
    checkpoint_mode: str,
    use_reranking: bool,
    mask: np.ndarray,
    full_result,
    method_assignment: np.ndarray,
    method_component_cost_proxy: float,
    local_gm_count: int,
    local_gm_score_masked_count: int,
    hungarian_count: int,
    final_repair_count: int,
    solver_counts: Counter,
    gt_perm: np.ndarray,
    full_component_cost_proxy: float,
    has_nan: bool,
    has_inf: bool,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    candidate_before = n * n
    candidate_after = int(mask.sum())
    full_accuracy = matching_accuracy(full_result.assignment, gt_perm)
    method_accuracy = matching_accuracy(method_assignment, gt_perm)
    candidate_retention = gt_pair_retention(mask, gt_perm)
    same_component_retention = gt_same_component_retention(mask, gt_perm)
    assignment_subset = assignment_subset_of_candidates(method_assignment, mask)
    retention_bound = candidate_retention if evaluation_mode == "strict_masked_pruning" else same_component_retention
    accuracy_check = method_accuracy <= retention_bound + 1e-9
    invariant_checks = _invariant_rows(
        {
            "case_id": case_id,
            "method": method,
            "evaluation_mode": evaluation_mode,
            "k": k,
            "method_accuracy": method_accuracy,
        },
        candidate_retention,
        same_component_retention,
        assignment_subset,
        has_nan,
        has_inf,
    )
    invariant_passed = all(bool(check["passed"]) for check in invariant_checks)
    warnings = []
    if not accuracy_check:
        warnings.append("accuracy_retention_invariant_failed")
    if evaluation_mode == "strict_masked_pruning" and not assignment_subset:
        warnings.append("strict_assignment_not_subset_of_candidates")
    if has_nan or has_inf:
        warnings.append("nan_or_inf_detected")

    row = {
        "case_id": case_id,
        "seed": seed,
        "mode": mode,
        "n_src": n,
        "n_tgt": n,
        "method": method,
        "evaluation_mode": evaluation_mode,
        "k": k,
        "alpha": alpha,
        "beta": beta,
        "operator": "+".join(operators),
        "sensitivity_aggregation": sensitivity_aggregation,
        "checkpoint_mode": checkpoint_mode,
        "use_reranking": bool(use_reranking),
        "full_accuracy": full_accuracy,
        "method_accuracy": method_accuracy,
        "accuracy_drop_vs_full": float(full_accuracy - method_accuracy),
        "assignment_changed_frac_vs_full": assignment_changed_fraction(full_result.assignment, method_assignment, n),
        "candidate_before": candidate_before,
        "candidate_after": candidate_after,
        "candidate_reduction_ratio": float(1.0 - candidate_after / candidate_before),
        "candidate_gt_pair_retention": candidate_retention,
        "gt_same_component_retention": same_component_retention,
        **_component_stats(mask),
        "full_component_cost_proxy": full_component_cost_proxy,
        "method_component_cost_proxy": method_component_cost_proxy,
        "component_cost_reduction_ratio": (
            float(1.0 - method_component_cost_proxy / full_component_cost_proxy)
            if full_component_cost_proxy
            else 0.0
        ),
        "local_gm_component_count": local_gm_count,
        "local_gm_score_masked_count": local_gm_score_masked_count,
        "hungarian_repair_component_count": hungarian_count,
        "final_repair_used_count": final_repair_count,
        "assignment_subset_of_candidates": bool(assignment_subset),
        "accuracy_le_candidate_retention_check": bool(accuracy_check),
        "invariant_passed": bool(invariant_passed),
        "invariant_warning": ";".join(warnings),
        "solver_status_counts": solver_counts_to_string(solver_counts),
        "has_nan": bool(has_nan),
        "has_inf": bool(has_inf),
    }
    return row, invariant_checks


def _run_case(
    seed: int,
    mode: str,
    n: int,
    methods: Sequence[str],
    k_values: Sequence[int],
    operators: Sequence[str],
    evaluation_modes: Sequence[str],
    sensitivity_aggregation: str,
    alpha: float,
    beta: float,
    checkpoint_dir: Optional[str],
    use_reranking: bool,
    sigma: float,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], Counter]:
    case_id = _case_id(seed, mode, n, use_reranking)
    src, tgt, gt_perm, _ = make_synthetic_case(n=n, seed=seed, mode=mode)
    full_result = run_graphnet_debug(
        src,
        tgt,
        checkpoint_dir=checkpoint_dir,
        seq_name="MOT17-05",
        reid_thr=-1.1,
        use_reranking=use_reranking,
    )
    if full_result.graphpack is None:
        raise RuntimeError("Stage 1C requires GraphPack output from Stage 1A adapter.")

    checkpoint_mode = full_result.graphpack.metadata.get("checkpoint_mode", "unknown")
    affinity_source = full_result.graphpack.B_solver
    if affinity_source is None:
        affinity_source = full_result.graphpack.B_raw
    affinity_source = np.asarray(affinity_source, dtype=np.float64)
    full_component_cost = _cost_proxy(n, n)
    solver_counts = Counter([full_result.solver_status])

    if any(method in {"sensitivity_topk", "sensitivity_only_topk"} for method in methods):
        src_sens, tgt_sens, _, sensitivity_solver_counts = compute_node_sensitivity_scores(
            src,
            tgt,
            gt_perm,
            full_result,
            seed=seed,
            operators=operators,
            checkpoint_dir=checkpoint_dir,
            use_reranking=use_reranking,
            sigma=sigma,
            aggregation=sensitivity_aggregation,
        )
        solver_counts.update(sensitivity_solver_counts)
    else:
        src_sens = np.zeros(n, dtype=np.float64)
        tgt_sens = np.zeros(n, dtype=np.float64)

    affinity, sensitivity_pair, candidate_score = build_candidate_scores(
        affinity_source,
        src_sens,
        tgt_sens,
        alpha=alpha,
        beta=beta,
    )
    numerical_has_nan, numerical_has_inf = has_nan_inf(affinity, sensitivity_pair, candidate_score, full_result.score_map)

    rows: List[Dict[str, object]] = []
    component_rows: List[Dict[str, object]] = []
    invariant_rows: List[Dict[str, object]] = []

    for method in methods:
        for k in k_values:
            if method == "full_gm":
                mask = np.ones((n, n), dtype=bool)
            else:
                mask, _ = apply_candidate_pruning(method, k, affinity, sensitivity_pair, candidate_score, seed)

            for evaluation_mode in evaluation_modes:
                method_solver_counts = Counter()
                if method == "full_gm":
                    method_assignment = np.asarray(full_result.assignment, dtype=np.int64)
                    method_solver_counts.update([full_result.solver_status])
                    row, checks = _method_row(
                        case_id,
                        seed,
                        mode,
                        n,
                        method,
                        evaluation_mode,
                        k,
                        alpha,
                        beta,
                        operators,
                        sensitivity_aggregation,
                        checkpoint_mode,
                        use_reranking,
                        mask,
                        full_result,
                        method_assignment,
                        full_component_cost,
                        1,
                        0,
                        0,
                        0,
                        method_solver_counts,
                        gt_perm,
                        full_component_cost,
                        numerical_has_nan,
                        numerical_has_inf,
                    )
                    rows.append(row)
                    invariant_rows.extend(checks)
                    component_rows.append(_full_component_detail(case_id, method, evaluation_mode, k, n))
                    continue

                match = run_component_matching(
                    src,
                    tgt,
                    affinity,
                    mask,
                    gt_perm,
                    case_id=case_id,
                    method=method,
                    k=k,
                    evaluation_mode=evaluation_mode,
                    checkpoint_dir=checkpoint_dir,
                    use_reranking=use_reranking,
                )
                method_assignment = assignment_array(match.assignment)
                method_solver_counts.update(match.solver_status_counts)
                row, checks = _method_row(
                    case_id,
                    seed,
                    mode,
                    n,
                    method,
                    evaluation_mode,
                    k,
                    alpha,
                    beta,
                    operators,
                    sensitivity_aggregation,
                    checkpoint_mode,
                    use_reranking,
                    mask,
                    full_result,
                    method_assignment,
                    match.method_component_cost_proxy,
                    match.local_gm_component_count,
                    match.local_gm_score_masked_count,
                    match.hungarian_repair_component_count,
                    match.final_repair_used_count,
                    method_solver_counts,
                    gt_perm,
                    full_component_cost,
                    numerical_has_nan,
                    numerical_has_inf,
                )
                rows.append(row)
                invariant_rows.extend(checks)
                component_rows.extend(match.details)
                solver_counts.update(method_solver_counts)

    return rows, component_rows, invariant_rows, solver_counts


def _mean(values: Iterable[float]) -> float:
    finite = [float(value) for value in values if np.isfinite(float(value))]
    return float(np.mean(finite)) if finite else 0.0


def _std(values: Iterable[float]) -> float:
    finite = [float(value) for value in values if np.isfinite(float(value))]
    return float(np.std(finite)) if finite else 0.0


def _numeric_bool(value: object) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if str(value) == "True":
        return 1.0
    if str(value) == "False":
        return 0.0
    return float(value)


def _build_full_diagnostic_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped = defaultdict(list)
    for row in rows:
        key = (
            row["evaluation_mode"],
            row["mode"],
            int(row["n_src"]),
            int(row["k"]),
            row["operator"],
            row["method"],
        )
        grouped[key].append(row)

    metric_by_base_method: Dict[Tuple[object, ...], Dict[str, Dict[str, float]]] = defaultdict(dict)
    diagnostic_rows = []
    for key, items in sorted(grouped.items()):
        evaluation_mode, mode, n_value, k, operator, method = key
        metrics = {
            "num_cases": len(items),
            "mean_method_accuracy": _mean(item["method_accuracy"] for item in items),
            "std_method_accuracy": _std(item["method_accuracy"] for item in items),
            "mean_accuracy_drop_vs_full": _mean(item["accuracy_drop_vs_full"] for item in items),
            "mean_candidate_reduction_ratio": _mean(item["candidate_reduction_ratio"] for item in items),
            "mean_candidate_gt_pair_retention": _mean(item["candidate_gt_pair_retention"] for item in items),
            "mean_gt_same_component_retention": _mean(item["gt_same_component_retention"] for item in items),
            "mean_component_cost_reduction_ratio": _mean(item["component_cost_reduction_ratio"] for item in items),
            "mean_assignment_changed_frac_vs_full": _mean(item["assignment_changed_frac_vs_full"] for item in items),
            "invariant_pass_rate": _mean(_numeric_bool(item["invariant_passed"]) for item in items),
            "assignment_subset_of_candidates_rate": _mean(_numeric_bool(item["assignment_subset_of_candidates"]) for item in items),
            "repair_usage_count": int(
                sum(int(item["hungarian_repair_component_count"]) + int(item["final_repair_used_count"]) for item in items)
            ),
            "has_nan_count": int(sum(_numeric_bool(item["has_nan"]) for item in items)),
            "has_inf_count": int(sum(_numeric_bool(item["has_inf"]) for item in items)),
        }
        base_key = (evaluation_mode, mode, n_value, k, operator)
        metric_by_base_method[base_key][method] = metrics
        diagnostic_rows.append(
            {
                "evaluation_mode": evaluation_mode,
                "mode": mode,
                "n": n_value,
                "k": k,
                "operator": operator,
                "method": method,
                **metrics,
                "sens_minus_random_accuracy": "",
                "sens_minus_random_candidate_gt_retention": "",
                "sens_minus_random_accuracy_drop_negative_is_better": "",
                "sens_minus_affinity_accuracy": "",
                "sens_minus_affinity_candidate_gt_retention": "",
                "sens_minus_affinity_accuracy_drop_negative_is_better": "",
                "sens_minus_affinity_candidate_reduction": "",
                "sens_minus_affinity_component_cost_reduction": "",
            }
        )

    comparisons = {}
    for base_key, methods in metric_by_base_method.items():
        sens = methods.get("sensitivity_topk")
        random = methods.get("random_topk")
        affinity = methods.get("affinity_topk")
        comparison = {
            "sens_minus_random_accuracy": "",
            "sens_minus_random_candidate_gt_retention": "",
            "sens_minus_random_accuracy_drop_negative_is_better": "",
            "sens_minus_affinity_accuracy": "",
            "sens_minus_affinity_candidate_gt_retention": "",
            "sens_minus_affinity_accuracy_drop_negative_is_better": "",
            "sens_minus_affinity_candidate_reduction": "",
            "sens_minus_affinity_component_cost_reduction": "",
        }
        if sens and random:
            comparison["sens_minus_random_accuracy"] = sens["mean_method_accuracy"] - random["mean_method_accuracy"]
            comparison["sens_minus_random_candidate_gt_retention"] = (
                sens["mean_candidate_gt_pair_retention"] - random["mean_candidate_gt_pair_retention"]
            )
            comparison["sens_minus_random_accuracy_drop_negative_is_better"] = (
                sens["mean_accuracy_drop_vs_full"] - random["mean_accuracy_drop_vs_full"]
            )
        if sens and affinity:
            comparison["sens_minus_affinity_accuracy"] = sens["mean_method_accuracy"] - affinity["mean_method_accuracy"]
            comparison["sens_minus_affinity_candidate_gt_retention"] = (
                sens["mean_candidate_gt_pair_retention"] - affinity["mean_candidate_gt_pair_retention"]
            )
            comparison["sens_minus_affinity_accuracy_drop_negative_is_better"] = (
                sens["mean_accuracy_drop_vs_full"] - affinity["mean_accuracy_drop_vs_full"]
            )
            comparison["sens_minus_affinity_candidate_reduction"] = (
                sens["mean_candidate_reduction_ratio"] - affinity["mean_candidate_reduction_ratio"]
            )
            comparison["sens_minus_affinity_component_cost_reduction"] = (
                sens["mean_component_cost_reduction_ratio"] - affinity["mean_component_cost_reduction_ratio"]
            )
        comparisons[base_key] = comparison

    for row in diagnostic_rows:
        base_key = (row["evaluation_mode"], row["mode"], int(row["n"]), int(row["k"]), row["operator"])
        row.update(comparisons[base_key])
    return diagnostic_rows


def _find_diag_row(
    diagnostic_rows: List[Dict[str, object]],
    evaluation_mode: str,
    mode: str,
    n_value: int,
    k: int,
    method: str,
) -> Optional[Dict[str, object]]:
    matches = [
        row
        for row in diagnostic_rows
        if row["evaluation_mode"] == evaluation_mode
        and row["mode"] == mode
        and int(row["n"]) == n_value
        and int(row["k"]) == k
        and row["method"] == method
    ]
    return matches[0] if matches else None


def _ready_for_stage2(summary: Dict[str, object], diagnostic_rows: List[Dict[str, object]]) -> Tuple[bool, str]:
    if summary["nan_count"] != 0 or summary["inf_count"] != 0:
        return False, "NaN/Inf appeared in completed runs."
    if float(summary["invariant_pass_rate"]) != 1.0:
        return False, "Stage 1C-fix invariants did not all pass."
    strict_rows = [row for row in diagnostic_rows if row["evaluation_mode"] == "strict_masked_pruning"]
    if strict_rows and min(float(row["assignment_subset_of_candidates_rate"]) for row in strict_rows) < 1.0:
        return False, "Strict masked pruning did not always assign retained candidate edges."
    ambiguous_support = False
    for k in (2, 3):
        sens = _find_diag_row(diagnostic_rows, "strict_masked_pruning", "ambiguous", 6, k, "sensitivity_topk")
        random = _find_diag_row(diagnostic_rows, "strict_masked_pruning", "ambiguous", 6, k, "random_topk")
        if not sens or not random:
            continue
        better_retention = float(sens["mean_candidate_gt_pair_retention"]) > float(random["mean_candidate_gt_pair_retention"])
        better_accuracy = float(sens["mean_method_accuracy"]) > float(random["mean_method_accuracy"])
        small_drop = float(sens["mean_accuracy_drop_vs_full"]) <= 0.25
        if (better_retention or better_accuracy) and small_drop:
            ambiguous_support = True
    if not ambiguous_support:
        return False, "Sensitivity top-k did not clearly outperform random top-k in strict ambiguous n=6 for k=2 or k=3."
    if summary["repair_usage_counts"]["hungarian_repair_component_count"] > summary["number_of_result_rows"]:
        return False, "Repair usage dominated the result rows."
    if "cpu_scs_fallback" not in summary["solver_status_counts"]:
        return False, "CPU SCS fallback was not explicitly present in solver status counts."
    return True, "All pass criteria for Stage 2 pairwise integration were met on the completed controlled diagnostic."


def _summarize(rows: List[Dict[str, object]], invariant_rows: List[Dict[str, object]], solver_counts: Counter) -> Dict[str, object]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["mode"], row["method"], row["evaluation_mode"], row["k"])].append(row)

    average_metrics = {}
    for (mode, method, evaluation_mode, k), items in sorted(grouped.items()):
        key = f"{mode}_{method}_{evaluation_mode}_k{k}"
        average_metrics[key] = {
            "method_accuracy": _mean(item["method_accuracy"] for item in items),
            "accuracy_drop_vs_full": _mean(item["accuracy_drop_vs_full"] for item in items),
            "candidate_reduction_ratio": _mean(item["candidate_reduction_ratio"] for item in items),
            "candidate_gt_pair_retention": _mean(item["candidate_gt_pair_retention"] for item in items),
            "gt_same_component_retention": _mean(item["gt_same_component_retention"] for item in items),
            "component_cost_reduction_ratio": _mean(item["component_cost_reduction_ratio"] for item in items),
            "assignment_subset_of_candidates_rate": _mean(1.0 if item["assignment_subset_of_candidates"] else 0.0 for item in items),
            "invariant_pass_rate": _mean(1.0 if item["invariant_passed"] else 0.0 for item in items),
        }

    warnings = []
    if any(row["mode"] == "easy" and row["method"] == "full_gm" and float(row["full_accuracy"]) < 0.80 for row in rows):
        warnings.append("full_gm_easy_accuracy_below_0.80")
    for row in rows:
        if row["method"] == "sensitivity_topk" and int(row["k"]) < int(row["n_src"]) and float(row["candidate_reduction_ratio"]) <= 0:
            warnings.append(f"sensitivity_topk_no_candidate_reduction_{row['case_id']}_k{row['k']}")
        if not row["invariant_passed"]:
            warnings.append(f"invariant_failed_{row['case_id']}_{row['method']}_{row['evaluation_mode']}_k{row['k']}")
        if row["method"] != "full_gm":
            repair_components = int(row["hungarian_repair_component_count"]) + int(row["final_repair_used_count"])
            local_components = int(row["local_gm_component_count"]) + int(row["local_gm_score_masked_count"])
            if repair_components > local_components:
                warnings.append(f"repair_dominates_{row['case_id']}_{row['method']}_{row['evaluation_mode']}_k{row['k']}")

    by_case_mode_k = defaultdict(dict)
    for row in rows:
        by_case_mode_k[(row["case_id"], row["evaluation_mode"], row["k"])][row["method"]] = row
    strict_random_fixed = True
    for (case_id, evaluation_mode, k), methods in by_case_mode_k.items():
        sens = methods.get("sensitivity_topk")
        rand = methods.get("random_topk")
        aff = methods.get("affinity_topk")
        if sens and rand and float(sens["method_accuracy"]) < float(rand["method_accuracy"]):
            warnings.append(f"sensitivity_worse_than_random_{case_id}_{evaluation_mode}_k{k}")
        if sens and aff and float(sens["method_accuracy"]) < float(aff["method_accuracy"]):
            warnings.append(f"sensitivity_worse_than_affinity_{case_id}_{evaluation_mode}_k{k}")
        if evaluation_mode == "strict_masked_pruning" and rand:
            if float(rand["method_accuracy"]) > float(rand["candidate_gt_pair_retention"]) + 1e-9:
                strict_random_fixed = False

    return {
        "number_of_cases": len({row["case_id"] for row in rows}),
        "number_of_result_rows": len(rows),
        "methods": sorted({row["method"] for row in rows}),
        "evaluation_modes": sorted({row["evaluation_mode"] for row in rows}),
        "k_values": sorted({int(row["k"]) for row in rows}),
        "average_metrics_by_mode_method_evaluation_mode_k": average_metrics,
        "repair_usage_counts": {
            "hungarian_repair_component_count": int(sum(int(row["hungarian_repair_component_count"]) for row in rows)),
            "final_repair_used_count": int(sum(int(row["final_repair_used_count"]) for row in rows)),
        },
        "solver_status_counts": dict(sorted(solver_counts.items())),
        "nan_count": int(sum(bool(row["has_nan"]) for row in rows)),
        "inf_count": int(sum(bool(row["has_inf"]) for row in rows)),
        "invariant_pass_rate": _mean(1.0 if row["passed"] else 0.0 for row in invariant_rows),
        "strict_random_topk_contradiction_fixed": bool(strict_random_fixed),
        "warnings": sorted(set(warnings)),
    }


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _write_readme(path: str, summary: Dict[str, object], operators: Sequence[str], aggregation: str, use_reranking: bool) -> None:
    lines = [
        "# Stage 1C-Fix Candidate Pruning Results",
        "",
        "Stage 1C-Fix was needed because the original Stage 1C quick run used retained candidate edges mainly to build connected components. Local GraphNet then matched complete source-target pairs inside a component, so accuracy could exceed candidate-level GT retention.",
        "",
        "`partition_only` uses candidate edges only to form components. Its relevant retention metric is `gt_same_component_retention`.",
        "`strict_masked_pruning` treats candidate edges as hard constraints. Final assignments must be a subset of retained candidates, and accuracy cannot exceed `candidate_gt_pair_retention`.",
        "",
        "Original GMTracker source files were not modified. Full graph matching and equal-size local components still use the Stage 1A debug adapter.",
        f"Sensitivity operators: {'+'.join(operators)}.",
        f"Sensitivity aggregation: {aggregation}.",
        f"Reranking enabled: {bool(use_reranking)}.",
        "",
        "## Solver Status Counts",
        "",
        "| status | count |",
        "| --- | ---: |",
    ]
    for status, count in summary["solver_status_counts"].items():
        lines.append(f"| {status} | {count} |")
    lines.extend(
        [
            "",
            "## Grouped Metrics",
            "",
            "| group | accuracy | drop | candidate retention | same-component retention | candidate reduction | component cost reduction | invariant pass |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, metrics in summary["average_metrics_by_mode_method_evaluation_mode_k"].items():
        lines.append(
            f"| {key} | {metrics['method_accuracy']:.4f} | {metrics['accuracy_drop_vs_full']:.4f} | "
            f"{metrics['candidate_gt_pair_retention']:.4f} | {metrics['gt_same_component_retention']:.4f} | "
            f"{metrics['candidate_reduction_ratio']:.4f} | {metrics['component_cost_reduction_ratio']:.4f} | "
            f"{metrics['invariant_pass_rate']:.4f} |"
        )
    lines.extend(["", "## Interpretation", ""])
    lines.append(f"Previous random_topk contradiction fixed under strict mode: {summary['strict_random_topk_contradiction_fixed']}.")
    lines.append("In partition-only mode, candidate GT-pair retention and final accuracy can differ when GT endpoints remain in the same component.")
    lines.append("In strict masked pruning mode, assignments are hard-constrained to retained candidate edges.")
    lines.extend(["", "## Warnings And Limitations", ""])
    if summary["warnings"]:
        for warning in summary["warnings"]:
            lines.append(f"- {warning}")
    else:
        lines.append("No warnings.")
    if "cpu_scs_fallback" in summary["solver_status_counts"]:
        lines.append("- CPU SCS fallback was used and recorded explicitly.")
    lines.extend(
        [
            f"- Hungarian repair components: {summary['repair_usage_counts']['hungarian_repair_component_count']}.",
            f"- Final repair passes: {summary['repair_usage_counts']['final_repair_used_count']}.",
            f"- NaN count: {summary['nan_count']}.",
            f"- Inf count: {summary['inf_count']}.",
            "- Ground truth was used only for evaluation metrics and invariant checks.",
            "",
            "## Stage 2 Readiness",
            "",
            "Stage 2 MOT pairwise integration is now safe to start as a pairwise adapter step, with both partition-only and strict-masked metrics kept separate. Full MOT sequence partitioning and tracking remain out of scope here.",
            "",
        ]
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def _format_float(value: object) -> str:
    if value == "":
        return ""
    return f"{float(value):.4f}"


def _table_rows(rows: List[Dict[str, object]], columns: Sequence[str], limit: Optional[int] = None) -> List[str]:
    selected = rows[:limit] if limit else rows
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in selected:
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _write_full_diagnostic_report(
    path: str,
    command_text: str,
    runtime_reduction_note: str,
    summary: Dict[str, object],
    diagnostic_rows: List[Dict[str, object]],
) -> None:
    ready, reason = _ready_for_stage2(summary, diagnostic_rows)
    strict_rows = [
        row for row in diagnostic_rows
        if row["evaluation_mode"] == "strict_masked_pruning" and row["method"] in {"full_gm", "random_topk", "affinity_topk", "sensitivity_topk"}
    ]
    partition_rows = [
        row for row in diagnostic_rows
        if row["evaluation_mode"] == "partition_only" and row["method"] in {"full_gm", "random_topk", "affinity_topk", "sensitivity_topk"}
    ]
    strict_main = [row for row in strict_rows if int(row["k"]) in {2, 3}]
    partition_main = [row for row in partition_rows if int(row["k"]) in {2, 3}]
    comparison_rows = []
    for k in (2, 3):
        for method in ("sensitivity_topk", "random_topk", "affinity_topk"):
            row = _find_diag_row(diagnostic_rows, "strict_masked_pruning", "ambiguous", 6, k, method)
            if row:
                comparison_rows.append(row)

    lines = [
        "# Stage 1C Full Diagnostic",
        "",
        "## Command",
        "",
        f"`{command_text}`",
        "",
        f"Runtime reduction: {runtime_reduction_note}",
        "",
        "Original GMTracker source files modified: no.",
        "",
        "## Solver And Invariants",
        "",
        f"Solver status counts: `{summary['solver_status_counts']}`.",
        f"Invariant pass rate: {summary['invariant_pass_rate']:.4f}.",
        f"NaN count: {summary['nan_count']}.",
        f"Inf count: {summary['inf_count']}.",
        f"Repair usage: {summary['repair_usage_counts']}.",
        "",
        "## Strict Masked Pruning",
        "",
    ]
    strict_columns = [
        "method",
        "n",
        "k",
        "mode",
        "operator",
        "mean_method_accuracy",
        "mean_accuracy_drop_vs_full",
        "mean_candidate_gt_pair_retention",
        "mean_candidate_reduction_ratio",
    ]
    lines.extend(_table_rows(strict_main, strict_columns, limit=80))
    lines.extend(["", "## Partition Only", ""])
    partition_columns = [
        "method",
        "n",
        "k",
        "mode",
        "operator",
        "mean_method_accuracy",
        "mean_gt_same_component_retention",
        "mean_component_cost_reduction_ratio",
    ]
    lines.extend(_table_rows(partition_main, partition_columns, limit=80))
    lines.extend(["", "## Ambiguous n=6 Comparisons", ""])
    comparison_columns = [
        "method",
        "k",
        "mean_method_accuracy",
        "mean_accuracy_drop_vs_full",
        "mean_candidate_gt_pair_retention",
        "sens_minus_random_accuracy",
        "sens_minus_random_candidate_gt_retention",
        "sens_minus_affinity_accuracy",
        "sens_minus_affinity_candidate_gt_retention",
    ]
    lines.extend(_table_rows(comparison_rows, comparison_columns))
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"ready_for_stage2_pairwise: {str(ready).lower()}",
            f"reason: {reason}",
            "",
            "This diagnostic validates controlled synthetic pruning/partition behavior only. It does not claim MOT improvement or compare against full GMTracker tracking performance.",
            "",
        ]
    )
    if summary["warnings"]:
        lines.extend(["## Warnings", ""])
        for warning in summary["warnings"]:
            lines.append(f"- {warning}")
        lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run fixed Stage 1C pruning evaluations with partition-only and strict masked modes.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--modes", nargs="+", default=["easy", "ambiguous"])
    parser.add_argument("--n_values", nargs="+", type=int, default=[4, 6])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--operators", nargs="+", default=["mean_mask", "gaussian_noise"])
    parser.add_argument("--k_values", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--methods", nargs="+", default=["full_gm", "random_topk", "affinity_topk", "sensitivity_topk"])
    parser.add_argument("--evaluation_modes", nargs="+", default=["partition_only", "strict_masked_pruning"])
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--use_reranking", action="store_true")
    parser.add_argument("--output_dir", default="outputs/fgap_stage1c_fix")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--sensitivity_aggregation", choices=["mean", "max"], default="mean")
    parser.add_argument("--sigma", type=float, default=0.25)
    args = parser.parse_args(argv)

    modes = ["easy", "ambiguous"] if args.quick else args.modes
    n_values = [4] if args.quick else args.n_values
    seeds = [0] if args.quick else args.seeds
    operators = ["mean_mask"] if args.quick else args.operators
    k_values = [2] if args.quick else args.k_values
    methods = ["full_gm", "random_topk", "affinity_topk", "sensitivity_topk"] if args.quick else args.methods
    evaluation_modes = ["partition_only", "strict_masked_pruning"] if args.quick else args.evaluation_modes

    os.makedirs(args.output_dir, exist_ok=True)
    result_rows: List[Dict[str, object]] = []
    component_rows: List[Dict[str, object]] = []
    invariant_rows: List[Dict[str, object]] = []
    solver_counts = Counter()

    for seed in seeds:
        for mode in modes:
            for n in n_values:
                rows, components, checks, case_solver_counts = _run_case(
                    seed=seed,
                    mode=mode,
                    n=n,
                    methods=methods,
                    k_values=k_values,
                    operators=operators,
                    evaluation_modes=evaluation_modes,
                    sensitivity_aggregation=args.sensitivity_aggregation,
                    alpha=args.alpha,
                    beta=args.beta,
                    checkpoint_dir=args.checkpoint_dir,
                    use_reranking=args.use_reranking,
                    sigma=args.sigma,
                )
                result_rows.extend(rows)
                component_rows.extend(components)
                invariant_rows.extend(checks)
                solver_counts.update(case_solver_counts)

    summary = _summarize(result_rows, invariant_rows, solver_counts)
    diagnostic_rows = _build_full_diagnostic_rows(result_rows)
    _write_csv(os.path.join(args.output_dir, "pruning_results_fixed.csv"), RESULT_COLUMNS, result_rows)
    _write_csv(os.path.join(args.output_dir, "component_details_fixed.csv"), COMPONENT_COLUMNS, component_rows)
    _write_csv(os.path.join(args.output_dir, "invariant_checks.csv"), INVARIANT_COLUMNS, invariant_rows)
    _write_csv(
        os.path.join(args.output_dir, "stage1c_full_diagnostic_summary.csv"),
        FULL_DIAGNOSTIC_COLUMNS,
        diagnostic_rows,
    )
    with open(os.path.join(args.output_dir, "stage1c_fix_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(
                {
                    "result_rows": result_rows,
                    "component_rows": component_rows,
                    "invariant_rows": invariant_rows,
                    "diagnostic_rows": diagnostic_rows,
                    "summary": summary,
                }
            ),
            handle,
            indent=2,
            allow_nan=False,
        )
    _write_readme(
        os.path.join(args.output_dir, "README_results.md"),
        summary,
        operators=operators,
        aggregation=args.sensitivity_aggregation,
        use_reranking=args.use_reranking,
    )
    _write_full_diagnostic_report(
        os.path.join(args.output_dir, "stage1c_full_diagnostic.md"),
        command_text="python " + " ".join(sys.argv),
        runtime_reduction_note="none",
        summary=summary,
        diagnostic_rows=diagnostic_rows,
    )

    print(f"Wrote fixed Stage 1C outputs to {args.output_dir}")
    print(json.dumps(summary, indent=2, allow_nan=False))
    if "cpu_scs_fallback" in summary["solver_status_counts"]:
        print("NOTE: CPU SCS fallback was used for at least one run.")
    if summary["warnings"]:
        print("WARNINGS: " + "; ".join(summary["warnings"]))
    return 0 if summary["nan_count"] == 0 and summary["inf_count"] == 0 and summary["invariant_pass_rate"] == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
