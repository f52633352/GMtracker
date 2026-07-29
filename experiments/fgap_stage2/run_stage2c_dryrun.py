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
from experiments.fgap_stage2.mot_pairwise_dataset import bbox_iou_matrix, compute_affinity_ambiguity
from experiments.fgap_stage2.run_stage2a_pairwise import (
    MOVING_SEQUENCES,
    STATIC_SEQUENCES,
    _checkpoint_has_params,
    _checkpoint_mode,
    _default_moving_checkpoint,
    _default_static_checkpoint,
    _json_safe,
)
from experiments.fgap_stage2.sequence_dryrun_dataset import (
    build_sequence_dryrun_cases_from_npy,
    find_gt_npy,
)


CASE_COLUMNS = [
    "case_id",
    "sequence",
    "frame",
    "n_src",
    "n_tgt",
    "selected_ids",
    "history_window",
    "frame_stride",
    "feature_dim",
    "checkpoint_dir",
    "geometry_mode",
    "mean_iou",
    "min_iou",
    "max_iou",
    "mean_affinity_margin",
    "min_affinity_margin",
    "gt_not_top1_count",
]

RESULT_COLUMNS = [
    "case_id",
    "sequence",
    "frame",
    "method",
    "evaluation_mode",
    "k",
    "operator",
    "n_src",
    "n_tgt",
    "full_accuracy",
    "method_accuracy",
    "accuracy_drop_vs_full",
    "assignment_agreement_with_full",
    "assignment_changed_frac_vs_full",
    "candidate_reduction_ratio",
    "candidate_gt_pair_retention",
    "gt_same_component_retention",
    "component_cost_reduction_ratio",
    "assignment_subset_of_candidates",
    "invariant_passed",
    "repair_usage_count",
    "solver_status_counts",
    "has_nan",
    "has_inf",
    "checkpoint_dir",
    "geometry_mode",
]

SUMMARY_COLUMNS = [
    "sequence",
    "method",
    "evaluation_mode",
    "k",
    "operator",
    "num_cases",
    "mean_full_accuracy",
    "mean_method_accuracy",
    "mean_accuracy_drop_vs_full",
    "mean_assignment_agreement_with_full",
    "mean_candidate_reduction_ratio",
    "mean_candidate_gt_pair_retention",
    "mean_gt_same_component_retention",
    "mean_component_cost_reduction_ratio",
    "invariant_pass_rate",
    "strict_assignment_subset_rate",
    "total_repair_usage",
    "nan_count",
    "inf_count",
]


def _write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: Iterable[float]) -> float:
    values = [float(v) for v in values]
    return float(np.mean(values)) if values else 0.0


def _select_checkpoint(args: argparse.Namespace, sequence: str) -> Optional[str]:
    if args.checkpoint_policy != "sequence_aware":
        return args.checkpoint_dir
    if sequence in STATIC_SEQUENCES:
        return args.static_checkpoint_dir or _default_static_checkpoint()
    if sequence in MOVING_SEQUENCES:
        return args.moving_checkpoint_dir or _default_moving_checkpoint()
    return args.checkpoint_dir


def _assert_checkpoint_allowed(args: argparse.Namespace, sequence: str, checkpoint_dir: Optional[str]) -> None:
    if _checkpoint_has_params(checkpoint_dir):
        return
    if args.allow_identity_checkpoint:
        return
    raise RuntimeError(
        f"Missing checkpoint for {sequence}: {checkpoint_dir}. "
        "Stage 2C is checkpoint-backed by default; pass --allow_identity_checkpoint only for smoke diagnostics."
    )


def _component_cost(mask: np.ndarray) -> float:
    return float(sum((len(src) ** 3) * (len(tgt) ** 3) for src, tgt, _ in connected_components(mask)))


def _case_seed(case) -> int:
    seq_value = sum((idx + 1) * ord(ch) for idx, ch in enumerate(case.sequence))
    return int((seq_value * 1000003 + int(case.frame)) % (2**32 - 1))


def _run_case(
    case,
    checkpoint_dir: Optional[str],
    operators: Sequence[str],
    methods: Sequence[str],
    evaluation_modes: Sequence[str],
    k_values: Sequence[int],
    geometry_mode: str,
    reid_thr: float,
    use_reranking: bool,
    sigma: float,
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]], Counter]:
    n = case.src_features.shape[0]
    iou = bbox_iou_matrix(case.src_bboxes, case.tgt_bboxes) if geometry_mode == "bbox_iou" else np.ones((n, n), dtype=np.float32)
    full_result = run_graphnet_debug(
        case.src_features,
        case.tgt_features,
        checkpoint_dir=checkpoint_dir,
        seq_name="MOT17-05",
        iou=iou,
        kf_gate=np.zeros((n, n), dtype=np.float32),
        reid_thr=reid_thr,
        use_reranking=use_reranking,
    )
    if full_result.graphpack is None:
        raise RuntimeError("Stage 2C requires GraphPack output.")
    affinity_source = full_result.graphpack.B_solver if full_result.graphpack.B_solver is not None else full_result.graphpack.B_raw
    ambiguity = compute_affinity_ambiguity(affinity_source, case.gt_perm)
    full_accuracy = matching_accuracy(full_result.assignment, case.gt_perm)
    full_component_cost = float((n**3) * (n**3))
    solver_counts = Counter([full_result.solver_status])

    case_row = {
        "case_id": case.case_id,
        "sequence": case.sequence,
        "frame": case.frame,
        "n_src": n,
        "n_tgt": n,
        "selected_ids": " ".join(str(item) for item in case.selected_ids),
        "history_window": case.metadata.get("history_window", ""),
        "frame_stride": case.metadata.get("frame_stride", ""),
        "feature_dim": case.metadata.get("feature_dim", ""),
        "checkpoint_dir": checkpoint_dir or "",
        "geometry_mode": geometry_mode,
        "mean_iou": float(np.mean(iou)) if iou.size else 0.0,
        "min_iou": float(np.min(iou)) if iou.size else 0.0,
        "max_iou": float(np.max(iou)) if iou.size else 0.0,
        "mean_affinity_margin": ambiguity["mean_affinity_margin"],
        "min_affinity_margin": ambiguity["min_affinity_margin"],
        "gt_not_top1_count": ambiguity["gt_not_top1_count"],
    }

    src_sens, tgt_sens, _, sensitivity_solver_counts = compute_node_sensitivity_scores(
        case.src_features,
        case.tgt_features,
        case.gt_perm,
        full_result,
        seed=_case_seed(case),
        operators=operators,
        checkpoint_dir=checkpoint_dir,
        use_reranking=use_reranking,
        sigma=sigma,
        aggregation="mean",
    )
    solver_counts.update(sensitivity_solver_counts)
    affinity, sensitivity_pair, candidate_score = build_candidate_scores(affinity_source, src_sens, tgt_sens)
    numerical_has_nan, numerical_has_inf = has_nan_inf(affinity, sensitivity_pair, candidate_score, full_result.score_map)

    result_rows: List[Dict[str, object]] = []
    component_rows: List[Dict[str, object]] = []
    for method in methods:
        for k in k_values:
            if method == "full_gm":
                mask = np.ones((n, n), dtype=bool)
            else:
                mask, _ = apply_candidate_pruning(method, k, affinity, sensitivity_pair, candidate_score, seed=_case_seed(case))
            for evaluation_mode in evaluation_modes:
                local_counts = Counter()
                if method == "full_gm":
                    method_assignment = np.asarray(full_result.assignment, dtype=np.int64)
                    method_component_cost = full_component_cost
                    repair_count = 0
                    local_counts.update([full_result.solver_status])
                    local_components = []
                else:
                    match = run_component_matching(
                        case.src_features,
                        case.tgt_features,
                        affinity,
                        mask,
                        case.gt_perm,
                        case_id=case.case_id,
                        method=method,
                        k=k,
                        evaluation_mode=evaluation_mode,
                        checkpoint_dir=checkpoint_dir,
                        use_reranking=use_reranking,
                    )
                    method_assignment = assignment_array(match.assignment)
                    method_component_cost = match.method_component_cost_proxy
                    repair_count = match.hungarian_repair_component_count + match.final_repair_used_count
                    local_counts.update(match.solver_status_counts)
                    local_components = match.details

                solver_counts.update(local_counts)
                method_accuracy = matching_accuracy(method_assignment, case.gt_perm)
                changed_frac = assignment_changed_fraction(full_result.assignment, method_assignment, n)
                candidate_retention = gt_pair_retention(mask, case.gt_perm)
                same_component_retention = gt_same_component_retention(mask, case.gt_perm)
                subset = assignment_subset_of_candidates(method_assignment, mask)
                bound = candidate_retention if evaluation_mode == "strict_masked_pruning" else same_component_retention
                invariant_passed = bool(
                    method_accuracy <= bound + 1e-9
                    and (subset if evaluation_mode == "strict_masked_pruning" else True)
                    and not numerical_has_nan
                    and not numerical_has_inf
                )
                result_rows.append(
                    {
                        "case_id": case.case_id,
                        "sequence": case.sequence,
                        "frame": case.frame,
                        "method": method,
                        "evaluation_mode": evaluation_mode,
                        "k": k,
                        "operator": "+".join(operators),
                        "n_src": n,
                        "n_tgt": n,
                        "full_accuracy": full_accuracy,
                        "method_accuracy": method_accuracy,
                        "accuracy_drop_vs_full": float(full_accuracy - method_accuracy),
                        "assignment_agreement_with_full": float(1.0 - changed_frac),
                        "assignment_changed_frac_vs_full": changed_frac,
                        "candidate_reduction_ratio": float(1.0 - int(mask.sum()) / (n * n)),
                        "candidate_gt_pair_retention": candidate_retention,
                        "gt_same_component_retention": same_component_retention,
                        "component_cost_reduction_ratio": float(1.0 - method_component_cost / full_component_cost),
                        "assignment_subset_of_candidates": subset,
                        "invariant_passed": invariant_passed,
                        "repair_usage_count": repair_count,
                        "solver_status_counts": solver_counts_to_string(local_counts),
                        "has_nan": numerical_has_nan,
                        "has_inf": numerical_has_inf,
                        "checkpoint_dir": checkpoint_dir or "",
                        "geometry_mode": geometry_mode,
                    }
                )
                for detail in local_components:
                    detail = dict(detail)
                    detail["sequence"] = case.sequence
                    detail["frame"] = case.frame
                    component_rows.append(detail)

    return case_row, result_rows, component_rows, solver_counts


def _summary_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped = defaultdict(list)
    for row in rows:
        for sequence_key in (row["sequence"], "ALL"):
            grouped[(sequence_key, row["method"], row["evaluation_mode"], int(row["k"]), row["operator"])].append(row)
    out = []
    for (sequence, method, evaluation_mode, k, operator), items in sorted(grouped.items()):
        strict_items = [item for item in items if item["evaluation_mode"] == "strict_masked_pruning"]
        out.append(
            {
                "sequence": sequence,
                "method": method,
                "evaluation_mode": evaluation_mode,
                "k": k,
                "operator": operator,
                "num_cases": len({item["case_id"] for item in items}),
                "mean_full_accuracy": _mean(item["full_accuracy"] for item in items),
                "mean_method_accuracy": _mean(item["method_accuracy"] for item in items),
                "mean_accuracy_drop_vs_full": _mean(item["accuracy_drop_vs_full"] for item in items),
                "mean_assignment_agreement_with_full": _mean(item["assignment_agreement_with_full"] for item in items),
                "mean_candidate_reduction_ratio": _mean(item["candidate_reduction_ratio"] for item in items),
                "mean_candidate_gt_pair_retention": _mean(item["candidate_gt_pair_retention"] for item in items),
                "mean_gt_same_component_retention": _mean(item["gt_same_component_retention"] for item in items),
                "mean_component_cost_reduction_ratio": _mean(item["component_cost_reduction_ratio"] for item in items),
                "invariant_pass_rate": _mean(1.0 if item["invariant_passed"] else 0.0 for item in items),
                "strict_assignment_subset_rate": _mean(1.0 if item["assignment_subset_of_candidates"] else 0.0 for item in strict_items)
                if strict_items
                else 0.0,
                "total_repair_usage": int(sum(int(item["repair_usage_count"]) for item in items)),
                "nan_count": int(sum(bool(item["has_nan"]) for item in items)),
                "inf_count": int(sum(bool(item["has_inf"]) for item in items)),
            }
        )
    return out


def _failure_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    failures = []
    for row in rows:
        if row["method"] != "sensitivity_topk":
            continue
        reasons = []
        if float(row["accuracy_drop_vs_full"]) > 0:
            reasons.append("accuracy_drop")
        if float(row["assignment_agreement_with_full"]) < 1:
            reasons.append("assignment_changed")
        if not bool(row["invariant_passed"]):
            reasons.append("invariant_failed")
        if int(row["repair_usage_count"]) > 0:
            reasons.append("repair_used")
        if bool(row["has_nan"]) or bool(row["has_inf"]):
            reasons.append("nan_or_inf")
        if reasons:
            item = dict(row)
            item["failure_reasons"] = ";".join(reasons)
            failures.append(item)
    return failures


def _method_comparisons(summary_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_key = defaultdict(dict)
    for row in summary_rows:
        if row["sequence"] != "ALL":
            continue
        by_key[(row["evaluation_mode"], int(row["k"]), row["operator"])][row["method"]] = row
    out = []
    for (evaluation_mode, k, operator), methods in sorted(by_key.items()):
        sens = methods.get("sensitivity_topk")
        rand = methods.get("random_topk")
        affinity = methods.get("affinity_topk")
        if not sens:
            continue
        row = {"evaluation_mode": evaluation_mode, "k": k, "operator": operator, "num_cases": sens["num_cases"]}
        if rand:
            row.update(
                {
                    "sens_minus_random_accuracy": sens["mean_method_accuracy"] - rand["mean_method_accuracy"],
                    "sens_minus_random_gt_retention": sens["mean_candidate_gt_pair_retention"] - rand["mean_candidate_gt_pair_retention"],
                    "sens_minus_random_agreement": sens["mean_assignment_agreement_with_full"]
                    - rand["mean_assignment_agreement_with_full"],
                }
            )
        if affinity:
            row.update(
                {
                    "sens_minus_affinity_accuracy": sens["mean_method_accuracy"] - affinity["mean_method_accuracy"],
                    "sens_minus_affinity_gt_retention": sens["mean_candidate_gt_pair_retention"]
                    - affinity["mean_candidate_gt_pair_retention"],
                    "sens_minus_affinity_candidate_reduction": sens["mean_candidate_reduction_ratio"]
                    - affinity["mean_candidate_reduction_ratio"],
                    "sens_minus_affinity_component_cost_reduction": sens["mean_component_cost_reduction_ratio"]
                    - affinity["mean_component_cost_reduction_ratio"],
                }
            )
        out.append(row)
    return out


def _write_report(
    path: str,
    args: argparse.Namespace,
    command: str,
    case_rows: List[Dict[str, object]],
    summary_rows: List[Dict[str, object]],
    comparison_rows: List[Dict[str, object]],
    failure_rows: List[Dict[str, object]],
    solver_counts: Counter,
) -> None:
    all_rows = [row for row in summary_rows if row["sequence"] == "ALL"]
    strict_rows = [row for row in all_rows if row["evaluation_mode"] == "strict_masked_pruning"]
    partition_rows = [row for row in all_rows if row["evaluation_mode"] == "partition_only"]
    invariant_rate = _mean(row["invariant_pass_rate"] for row in all_rows) if all_rows else 0.0
    strict_subset_rate = _mean(row["strict_assignment_subset_rate"] for row in strict_rows) if strict_rows else 0.0
    nan_count = int(sum(int(row["nan_count"]) for row in all_rows))
    inf_count = int(sum(int(row["inf_count"]) for row in all_rows))
    non_random_repair = int(sum(int(row["total_repair_usage"]) for row in all_rows if row["method"] != "random_topk"))
    full_rows = [row for row in all_rows if row["method"] == "full_gm"]
    avg_full = _mean(row["mean_full_accuracy"] for row in full_rows)
    checkpoint_loaded = all(_checkpoint_has_params(row["checkpoint_dir"]) for row in case_rows) if case_rows else False
    sens_k2 = [row for row in strict_rows if row["method"] == "sensitivity_topk" and int(row["k"]) == 2]
    ready = (
        len(case_rows) >= 40
        and checkpoint_loaded
        and invariant_rate == 1.0
        and strict_subset_rate == 1.0
        and nan_count == 0
        and inf_count == 0
        and non_random_repair == 0
        and bool(sens_k2)
        and _mean(row["mean_assignment_agreement_with_full"] for row in sens_k2) >= 0.95
    )

    lines = [
        "# Stage 2C Sequence Dry-Run Report",
        "",
        f"Command: `{command}`",
        "Runtime reduction: none.",
        "Original GMTracker source files modified: no.",
        "",
        "## Data Source",
        "",
        f"- MOT root: `{args.mot_root}`",
        f"- NPY root: `{args.npy_root}`",
        f"- Sequences: `{', '.join(args.sequences)}`",
        "",
        "## Checkpoints",
        "",
        f"- Policy: `{args.checkpoint_policy}`",
        f"- Static checkpoint: `{args.static_checkpoint_dir or _default_static_checkpoint()}`",
        f"- Moving checkpoint: `{args.moving_checkpoint_dir or _default_moving_checkpoint()}`",
        "",
        "## Overall",
        "",
        f"- Sequence dry-run cases: {len(case_rows)}",
        f"- Average full_gm accuracy: {avg_full:.4f}",
        f"- Invariant pass rate: {invariant_rate:.4f}",
        f"- Strict assignment subset rate: {strict_subset_rate:.4f}",
        f"- NaN/Inf count: {nan_count}/{inf_count}",
        f"- Non-random repair usage: {non_random_repair}",
        f"- Failure rows for sensitivity_topk: {len(failure_rows)}",
        "",
        "## Solver Status Counts",
        "",
    ]
    for key, value in sorted(solver_counts.items()):
        lines.append(f"- `{key}`: {value}")

    def append_table(title: str, rows: List[Dict[str, object]], columns: Sequence[str]) -> None:
        lines.extend(["", title, ""])
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("| " + " | ".join("---" for _ in columns) + " |")
        for row in rows:
            values = []
            for column in columns:
                value = row[column]
                if isinstance(value, float):
                    values.append(f"{value:.4f}")
                else:
                    values.append(str(value))
            lines.append("| " + " | ".join(values) + " |")

    append_table(
        "## Strict Masked Pruning Summary",
        strict_rows,
        [
            "method",
            "k",
            "num_cases",
            "mean_method_accuracy",
            "mean_accuracy_drop_vs_full",
            "mean_assignment_agreement_with_full",
            "mean_candidate_reduction_ratio",
            "mean_component_cost_reduction_ratio",
            "total_repair_usage",
        ],
    )
    append_table(
        "## Partition Only Summary",
        partition_rows,
        [
            "method",
            "k",
            "num_cases",
            "mean_method_accuracy",
            "mean_gt_same_component_retention",
            "mean_candidate_reduction_ratio",
            "mean_component_cost_reduction_ratio",
            "total_repair_usage",
        ],
    )
    append_table(
        "## Method Comparisons",
        comparison_rows,
        [
            "evaluation_mode",
            "k",
            "num_cases",
            "sens_minus_random_accuracy",
            "sens_minus_random_gt_retention",
            "sens_minus_affinity_accuracy",
            "sens_minus_affinity_gt_retention",
        ],
    )
    lines.extend(["", "## Failure Examples", ""])
    if failure_rows:
        lines.append("| case_id | method | mode | k | accuracy_drop | agreement | reasons |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | --- |")
        for row in failure_rows[:20]:
            lines.append(
                f"| {row['case_id']} | {row['method']} | {row['evaluation_mode']} | {row['k']} | "
                f"{float(row['accuracy_drop_vs_full']):.4f} | {float(row['assignment_agreement_with_full']):.4f} | "
                f"{row['failure_reasons']} |"
            )
    else:
        lines.append("No sensitivity_topk failure rows.")
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"ready_for_stage2D_tracking_integration: {str(ready).lower()}",
            "This is an oracle-state sequence dry-run. It does not run a drifting tracker and does not evaluate IDF1, MOTA, or HOTA.",
        ]
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2C sequence-level oracle-state dry-run.")
    parser.add_argument("--mot_root", default="D:\\coding\\C\\MOT17\\train")
    parser.add_argument("--npy_root", default="npytrain_gt")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-05", "MOT17-09"])
    parser.add_argument("--max_frames_per_sequence", type=int, default=40)
    parser.add_argument("--frame_stride", type=int, default=5)
    parser.add_argument("--min_nodes", type=int, default=3)
    parser.add_argument("--max_nodes", type=int, default=10)
    parser.add_argument("--history_window", type=int, default=30)
    parser.add_argument("--operators", nargs="+", default=["mean_mask"])
    parser.add_argument("--k_values", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--methods", nargs="+", default=["full_gm", "random_topk", "affinity_topk", "sensitivity_topk"])
    parser.add_argument("--evaluation_modes", nargs="+", default=["strict_masked_pruning", "partition_only"])
    parser.add_argument("--geometry_mode", choices=["ones", "bbox_iou"], default="ones")
    parser.add_argument("--reid_thr", type=float, default=-1.1)
    parser.add_argument("--checkpoint_policy", choices=["single", "sequence_aware"], default="sequence_aware")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    parser.add_argument("--allow_identity_checkpoint", action="store_true")
    parser.add_argument("--use_reranking", action="store_true")
    parser.add_argument("--sigma", type=float, default=0.25)
    parser.add_argument("--output_dir", default="outputs/fgap_stage2c_dryrun")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    cases = []
    dataset_metadata = []
    for sequence in args.sequences:
        path = find_gt_npy(args.npy_root, sequence)
        if path is None:
            raise RuntimeError(f"No labeled GT npy found for {sequence} under {args.npy_root}")
        checkpoint_dir = _select_checkpoint(args, sequence)
        _assert_checkpoint_allowed(args, sequence, checkpoint_dir)
        seq_cases, metadata = build_sequence_dryrun_cases_from_npy(
            path,
            min_nodes=args.min_nodes,
            max_nodes=args.max_nodes,
            history_window=args.history_window,
            frame_stride=args.frame_stride,
            max_frames_per_sequence=args.max_frames_per_sequence,
        )
        dataset_metadata.append({**metadata, "checkpoint_dir": checkpoint_dir, "checkpoint_mode": _checkpoint_mode(checkpoint_dir)})
        cases.extend(seq_cases)

    case_rows: List[Dict[str, object]] = []
    result_rows: List[Dict[str, object]] = []
    component_rows: List[Dict[str, object]] = []
    solver_counts = Counter()
    for case in cases:
        checkpoint_dir = _select_checkpoint(args, case.sequence)
        case_row, rows, components, counts = _run_case(
            case,
            checkpoint_dir=checkpoint_dir,
            operators=args.operators,
            methods=args.methods,
            evaluation_modes=args.evaluation_modes,
            k_values=args.k_values,
            geometry_mode=args.geometry_mode,
            reid_thr=args.reid_thr,
            use_reranking=args.use_reranking,
            sigma=args.sigma,
        )
        case_rows.append(case_row)
        result_rows.extend(rows)
        component_rows.extend(components)
        solver_counts.update(counts)

    summary_rows = _summary_rows(result_rows)
    failure_rows = _failure_rows(result_rows)
    comparison_rows = _method_comparisons(summary_rows)
    component_columns = sorted({key for row in component_rows for key in row.keys()})
    failure_columns = list(RESULT_COLUMNS) + ["failure_reasons"]
    comparison_columns = sorted({key for row in comparison_rows for key in row.keys()})

    _write_csv(os.path.join(args.output_dir, "sequence_cases.csv"), CASE_COLUMNS, case_rows)
    _write_csv(os.path.join(args.output_dir, "sequence_dryrun_results.csv"), RESULT_COLUMNS, result_rows)
    _write_csv(os.path.join(args.output_dir, "sequence_component_details.csv"), component_columns, component_rows)
    _write_csv(os.path.join(args.output_dir, "sequence_summary_by_method.csv"), SUMMARY_COLUMNS, summary_rows)
    _write_csv(os.path.join(args.output_dir, "failure_cases.csv"), failure_columns, failure_rows)
    _write_csv(os.path.join(args.output_dir, "method_comparisons.csv"), comparison_columns, comparison_rows)

    overall_summary = {
        "command": "python " + " ".join(sys.argv),
        "dataset_metadata": dataset_metadata,
        "num_cases": len(case_rows),
        "num_result_rows": len(result_rows),
        "solver_status_counts": dict(sorted(solver_counts.items())),
        "summary_by_method": summary_rows,
        "method_comparisons": comparison_rows,
        "failure_case_count": len(failure_rows),
        "nan_count": int(sum(bool(row["has_nan"]) for row in result_rows)),
        "inf_count": int(sum(bool(row["has_inf"]) for row in result_rows)),
        "original_gmtracker_source_modified": False,
    }
    with open(os.path.join(args.output_dir, "stage2c_dryrun_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(overall_summary), handle, indent=2)
    _write_report(
        os.path.join(args.output_dir, "stage2c_dryrun_report.md"),
        args,
        "python " + " ".join(sys.argv),
        case_rows,
        summary_rows,
        comparison_rows,
        failure_rows,
        solver_counts,
    )
    print(json.dumps(_json_safe({
        "num_cases": len(case_rows),
        "num_result_rows": len(result_rows),
        "solver_status_counts": dict(sorted(solver_counts.items())),
        "failure_case_count": len(failure_rows),
        "nan_count": overall_summary["nan_count"],
        "inf_count": overall_summary["inf_count"],
    }), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
