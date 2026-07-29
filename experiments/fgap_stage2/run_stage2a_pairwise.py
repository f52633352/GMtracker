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
from experiments.fgap_stage2.mot_data_audit import run_data_audit
from experiments.fgap_stage2.mot_pairwise_dataset import (
    bbox_iou_matrix,
    build_pairwise_cases_from_npy,
    compute_affinity_ambiguity,
)


PAIRWISE_CASE_COLUMNS = [
    "case_id",
    "sequence",
    "frame",
    "n_src",
    "n_tgt",
    "selected_ids",
    "history_window",
    "feature_dim",
    "feature_start",
    "source_file",
    "geometry_mode",
    "mean_iou",
    "min_iou",
    "max_iou",
    "mean_affinity_margin",
    "min_affinity_margin",
    "gt_not_top1_count",
    "checkpoint_mode",
    "checkpoint_dir",
]

RESULT_COLUMNS = [
    "case_id",
    "sequence",
    "frame",
    "method",
    "evaluation_mode",
    "k",
    "operator",
    "geometry_mode",
    "n_src",
    "n_tgt",
    "full_accuracy",
    "method_accuracy",
    "accuracy_drop_vs_full",
    "candidate_reduction_ratio",
    "candidate_gt_pair_retention",
    "gt_same_component_retention",
    "component_cost_reduction_ratio",
    "assignment_changed_frac_vs_full",
    "assignment_subset_of_candidates",
    "invariant_passed",
    "repair_usage_count",
    "solver_status_counts",
    "has_nan",
    "has_inf",
    "checkpoint_mode",
    "checkpoint_dir",
]

STATIC_SEQUENCES = {"MOT17-02", "MOT17-04", "MOT17-09"}
MOVING_SEQUENCES = {"MOT17-05", "MOT17-10", "MOT17-11", "MOT17-13"}


def _write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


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


def _checkpoint_has_params(path: Optional[str]) -> bool:
    return bool(path and os.path.exists(os.path.join(path, "params.pt")))


def _checkpoint_mode(path: Optional[str]) -> str:
    return "checkpoint" if _checkpoint_has_params(path) else "identity_cross_graph_no_checkpoint"


def _first_existing_checkpoint(candidates: Sequence[str]) -> Optional[str]:
    for path in candidates:
        if _checkpoint_has_params(path):
            return path
    return None


def _default_static_checkpoint() -> Optional[str]:
    return _first_existing_checkpoint(
        [
            os.path.join("experiments", "static", "params", "0001", "fold2"),
            os.path.join("experiments", "static", "params", "0001", "fold1"),
            os.path.join("experiments", "static", "params", "0001", "fold0"),
            os.path.join("experiments", "static", "params", "0001"),
        ]
    )


def _default_moving_checkpoint() -> Optional[str]:
    return _first_existing_checkpoint(
        [
            os.path.join("experiments", "moving", "params", "0001", "fold2"),
            os.path.join("experiments", "moving", "params", "0001", "fold1"),
            os.path.join("experiments", "moving", "params", "0001", "fold0"),
            os.path.join("experiments", "moving", "params", "0001"),
        ]
    )


def _select_checkpoint_dir(args: argparse.Namespace, sequence: str) -> Optional[str]:
    if args.checkpoint_policy != "sequence_aware":
        return args.checkpoint_dir
    if sequence in STATIC_SEQUENCES:
        return args.static_checkpoint_dir or _default_static_checkpoint()
    if sequence in MOVING_SEQUENCES:
        return args.moving_checkpoint_dir or _default_moving_checkpoint()
    return args.checkpoint_dir


def _checkpoint_audit(args: argparse.Namespace) -> Dict[str, object]:
    found = []
    for root, _, files in os.walk("experiments"):
        if "params.pt" in files:
            params_path = os.path.join(root, "params.pt")
            found.append({"checkpoint_dir": root, "params_path": params_path, "size": os.path.getsize(params_path)})
    static_dir = args.static_checkpoint_dir or _default_static_checkpoint()
    moving_dir = args.moving_checkpoint_dir or _default_moving_checkpoint()
    selected = {
        "checkpoint_policy": args.checkpoint_policy,
        "single_checkpoint_dir": args.checkpoint_dir,
        "static_checkpoint_dir": static_dir,
        "moving_checkpoint_dir": moving_dir,
        "static_checkpoint_found": _checkpoint_has_params(static_dir),
        "moving_checkpoint_found": _checkpoint_has_params(moving_dir),
        "single_checkpoint_found": _checkpoint_has_params(args.checkpoint_dir),
    }
    return {"found_checkpoints": sorted(found, key=lambda item: item["checkpoint_dir"]), "selected": selected}


def _write_checkpoint_audit(output_dir: str, audit: Dict[str, object]) -> None:
    with open(os.path.join(output_dir, "checkpoint_audit.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(audit), handle, indent=2)
    lines = ["# Stage 2B Checkpoint Audit", "", "## Selected", ""]
    for key, value in audit["selected"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Found Checkpoints", ""])
    for item in audit["found_checkpoints"]:
        lines.append(f"- `{item['checkpoint_dir']}` ({item['size']} bytes)")
    with open(os.path.join(output_dir, "checkpoint_audit.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def _component_cost(mask: np.ndarray) -> float:
    return float(sum((len(src) ** 3) * (len(tgt) ** 3) for src, tgt, _ in connected_components(mask)))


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
    kf_gate = np.zeros((n, n), dtype=np.float32)
    full_result = run_graphnet_debug(
        case.src_features,
        case.tgt_features,
        checkpoint_dir=checkpoint_dir,
        seq_name="MOT17-05",
        iou=iou,
        kf_gate=kf_gate,
        reid_thr=reid_thr,
        use_reranking=use_reranking,
    )
    graphpack = full_result.graphpack
    if graphpack is None:
        raise RuntimeError("Stage 2A requires GraphPack output.")
    affinity_source = graphpack.B_solver if graphpack.B_solver is not None else graphpack.B_raw
    ambiguity = compute_affinity_ambiguity(affinity_source, case.gt_perm)
    case_row = {
        "case_id": case.case_id,
        "sequence": case.sequence,
        "frame": case.frame,
        "n_src": n,
        "n_tgt": n,
        "selected_ids": " ".join(str(item) for item in case.selected_ids),
        "history_window": case.metadata.get("history_window", ""),
        "feature_dim": case.metadata.get("feature_dim", ""),
        "feature_start": case.metadata.get("feature_start", ""),
        "source_file": case.metadata.get("source_file", ""),
        "geometry_mode": geometry_mode,
        "mean_iou": float(np.mean(iou)) if iou.size else 0.0,
        "min_iou": float(np.min(iou)) if iou.size else 0.0,
        "max_iou": float(np.max(iou)) if iou.size else 0.0,
        "mean_affinity_margin": ambiguity["mean_affinity_margin"],
        "min_affinity_margin": ambiguity["min_affinity_margin"],
        "gt_not_top1_count": ambiguity["gt_not_top1_count"],
        "checkpoint_mode": _checkpoint_mode(checkpoint_dir),
        "checkpoint_dir": checkpoint_dir or "",
    }

    src_sens, tgt_sens, _, sensitivity_solver_counts = compute_node_sensitivity_scores(
        case.src_features,
        case.tgt_features,
        case.gt_perm,
        full_result,
        seed=int(case.frame),
        operators=operators,
        checkpoint_dir=checkpoint_dir,
        use_reranking=use_reranking,
        sigma=sigma,
        aggregation="mean",
    )
    affinity, sensitivity_pair, candidate_score = build_candidate_scores(affinity_source, src_sens, tgt_sens)
    numerical_has_nan, numerical_has_inf = has_nan_inf(affinity, sensitivity_pair, candidate_score, full_result.score_map)
    full_accuracy = matching_accuracy(full_result.assignment, case.gt_perm)
    full_component_cost = float((n ** 3) * (n ** 3))
    solver_counts = Counter([full_result.solver_status])
    solver_counts.update(sensitivity_solver_counts)
    result_rows: List[Dict[str, object]] = []
    component_rows: List[Dict[str, object]] = []

    for method in methods:
        for k in k_values:
            if method == "full_gm":
                mask = np.ones((n, n), dtype=bool)
            else:
                mask, _ = apply_candidate_pruning(method, k, affinity, sensitivity_pair, candidate_score, seed=int(case.frame))
            for evaluation_mode in evaluation_modes:
                local_counts = Counter()
                if method == "full_gm":
                    method_assignment = np.asarray(full_result.assignment, dtype=np.int64)
                    local_counts.update([full_result.solver_status])
                    method_component_cost = full_component_cost
                    local_components = []
                    repair_count = 0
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
                    local_counts.update(match.solver_status_counts)
                    method_component_cost = match.method_component_cost_proxy
                    local_components = match.details
                    repair_count = match.hungarian_repair_component_count + match.final_repair_used_count
                solver_counts.update(local_counts)
                method_accuracy = matching_accuracy(method_assignment, case.gt_perm)
                candidate_retention = gt_pair_retention(mask, case.gt_perm)
                same_component_retention = gt_same_component_retention(mask, case.gt_perm)
                subset = assignment_subset_of_candidates(method_assignment, mask)
                bound = candidate_retention if evaluation_mode == "strict_masked_pruning" else same_component_retention
                invariant_passed = bool(
                    (method_accuracy <= bound + 1e-9)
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
                        "geometry_mode": geometry_mode,
                        "n_src": n,
                        "n_tgt": n,
                        "full_accuracy": full_accuracy,
                        "method_accuracy": method_accuracy,
                        "accuracy_drop_vs_full": float(full_accuracy - method_accuracy),
                        "candidate_reduction_ratio": float(1.0 - int(mask.sum()) / (n * n)),
                        "candidate_gt_pair_retention": candidate_retention,
                        "gt_same_component_retention": same_component_retention,
                        "component_cost_reduction_ratio": float(1.0 - method_component_cost / full_component_cost),
                        "assignment_changed_frac_vs_full": assignment_changed_fraction(full_result.assignment, method_assignment, n),
                        "assignment_subset_of_candidates": subset,
                        "invariant_passed": invariant_passed,
                        "repair_usage_count": repair_count,
                        "solver_status_counts": solver_counts_to_string(local_counts),
                        "has_nan": numerical_has_nan,
                        "has_inf": numerical_has_inf,
                        "checkpoint_mode": _checkpoint_mode(checkpoint_dir),
                        "checkpoint_dir": checkpoint_dir or "",
                    }
                )
                for detail in local_components:
                    detail = dict(detail)
                    detail["sequence"] = case.sequence
                    detail["frame"] = case.frame
                    component_rows.append(detail)
    return case_row, result_rows, component_rows, solver_counts


def _mean(values: Iterable[float]) -> float:
    values = [float(v) for v in values]
    return float(np.mean(values)) if values else 0.0


def _summarize(rows: List[Dict[str, object]], case_rows: List[Dict[str, object]], solver_counts: Counter) -> Dict[str, object]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["evaluation_mode"], row["method"])].append(row)
    grouped_metrics = {
        f"{mode}_{method}": {
            "accuracy": _mean(item["method_accuracy"] for item in items),
            "accuracy_drop": _mean(item["accuracy_drop_vs_full"] for item in items),
            "candidate_gt_pair_retention": _mean(item["candidate_gt_pair_retention"] for item in items),
            "candidate_reduction_ratio": _mean(item["candidate_reduction_ratio"] for item in items),
            "component_cost_reduction_ratio": _mean(item["component_cost_reduction_ratio"] for item in items),
            "repair_usage_count": int(sum(int(item["repair_usage_count"]) for item in items)),
        }
        for (mode, method), items in sorted(grouped.items())
    }
    strict = [row for row in rows if row["evaluation_mode"] == "strict_masked_pruning"]
    strict_subset_rate = _mean(1.0 if row["assignment_subset_of_candidates"] else 0.0 for row in strict) if strict else 0.0
    invariant_pass_rate = _mean(1.0 if row["invariant_passed"] else 0.0 for row in rows) if rows else 0.0
    warnings = []
    if any(row["has_nan"] or row["has_inf"] for row in rows):
        warnings.append("nan_or_inf_detected")
    if strict and strict_subset_rate < 1.0:
        warnings.append("strict_assignment_subset_failed")
    return {
        "num_pairwise_cases": len(case_rows),
        "num_result_rows": len(rows),
        "average_full_gm_accuracy": _mean(row["full_accuracy"] for row in rows if row["method"] == "full_gm") if rows else 0.0,
        "grouped_metrics": grouped_metrics,
        "solver_status_counts": dict(sorted(solver_counts.items())),
        "invariant_pass_rate": invariant_pass_rate,
        "strict_assignment_subset_rate": strict_subset_rate,
        "nan_count": int(sum(bool(row["has_nan"]) for row in rows)),
        "inf_count": int(sum(bool(row["has_inf"]) for row in rows)),
        "repair_usage_count": int(sum(int(row["repair_usage_count"]) for row in rows)),
        "warnings": warnings,
    }


def _grouped_stage2b_metrics(rows: List[Dict[str, object]], case_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    case_by_id = {row["case_id"]: row for row in case_rows}
    grouped = defaultdict(list)
    for row in rows:
        for sequence_key in ("", row.get("sequence", "")):
            grouped[
                (
                    row.get("checkpoint_mode", ""),
                    row.get("checkpoint_dir", ""),
                    row["geometry_mode"],
                    row["evaluation_mode"],
                    row["method"],
                    int(row["k"]),
                    row["operator"],
                    sequence_key,
                )
            ].append(row)
    out = []
    for (checkpoint_mode, checkpoint_dir, geometry_mode, evaluation_mode, method, k, operator, sequence), items in sorted(grouped.items()):
        out.append(
            {
                "checkpoint_mode": checkpoint_mode,
                "checkpoint_dir": checkpoint_dir,
                "geometry_mode": geometry_mode,
                "evaluation_mode": evaluation_mode,
                "method": method,
                "k": k,
                "operator": operator,
                "sequence": sequence,
                "num_cases": len({item["case_id"] for item in items}),
                "mean_full_accuracy": _mean(item["full_accuracy"] for item in items),
                "mean_method_accuracy": _mean(item["method_accuracy"] for item in items),
                "mean_accuracy_drop_vs_full": _mean(item["accuracy_drop_vs_full"] for item in items),
                "mean_candidate_gt_pair_retention": _mean(item["candidate_gt_pair_retention"] for item in items),
                "mean_gt_same_component_retention": _mean(item["gt_same_component_retention"] for item in items),
                "mean_candidate_reduction_ratio": _mean(item["candidate_reduction_ratio"] for item in items),
                "mean_component_cost_reduction_ratio": _mean(item["component_cost_reduction_ratio"] for item in items),
                "mean_assignment_changed_frac_vs_full": _mean(item["assignment_changed_frac_vs_full"] for item in items),
                "invariant_pass_rate": _mean(1.0 if item["invariant_passed"] else 0.0 for item in items),
                "strict_assignment_subset_rate": _mean(
                    1.0 if item["assignment_subset_of_candidates"] else 0.0
                    for item in items
                    if item["evaluation_mode"] == "strict_masked_pruning"
                )
                if evaluation_mode == "strict_masked_pruning"
                else 0.0,
                "repair_usage_count": int(sum(int(item["repair_usage_count"]) for item in items)),
                "nan_count": int(sum(bool(item["has_nan"]) for item in items)),
                "inf_count": int(sum(bool(item["has_inf"]) for item in items)),
                "hard_case_count": int(sum(1 for item in items if int(case_by_id.get(item["case_id"], {}).get("gt_not_top1_count", 0)) > 0)),
            }
        )
    return out


def _comparison_rows(grouped_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_key = {}
    for row in grouped_rows:
        key = (
            row["checkpoint_mode"],
            row["geometry_mode"],
            row["evaluation_mode"],
            row["k"],
            row["operator"],
            row["sequence"],
        )
        by_key.setdefault(key, {})[row["method"]] = row
    comparisons = []
    for key, methods in sorted(by_key.items()):
        sensitivity = methods.get("sensitivity_topk")
        random = methods.get("random_topk")
        affinity = methods.get("affinity_topk")
        if not sensitivity:
            continue
        checkpoint_mode, geometry_mode, evaluation_mode, k, operator, sequence = key
        base = {
            "checkpoint_mode": checkpoint_mode,
            "geometry_mode": geometry_mode,
            "evaluation_mode": evaluation_mode,
            "k": k,
            "operator": operator,
            "sequence": sequence,
            "num_cases": sensitivity["num_cases"],
        }
        if random:
            base.update(
                {
                    "sens_minus_random_accuracy": sensitivity["mean_method_accuracy"] - random["mean_method_accuracy"],
                    "sens_minus_random_candidate_gt_retention": sensitivity["mean_candidate_gt_pair_retention"]
                    - random["mean_candidate_gt_pair_retention"],
                    "sens_minus_random_accuracy_drop_negative_is_better": sensitivity["mean_accuracy_drop_vs_full"]
                    - random["mean_accuracy_drop_vs_full"],
                }
            )
        if affinity:
            base.update(
                {
                    "sens_minus_affinity_accuracy": sensitivity["mean_method_accuracy"] - affinity["mean_method_accuracy"],
                    "sens_minus_affinity_candidate_gt_retention": sensitivity["mean_candidate_gt_pair_retention"]
                    - affinity["mean_candidate_gt_pair_retention"],
                    "sens_minus_affinity_accuracy_drop_negative_is_better": sensitivity["mean_accuracy_drop_vs_full"]
                    - affinity["mean_accuracy_drop_vs_full"],
                    "sens_minus_affinity_candidate_reduction": sensitivity["mean_candidate_reduction_ratio"]
                    - affinity["mean_candidate_reduction_ratio"],
                    "sens_minus_affinity_component_cost_reduction": sensitivity["mean_component_cost_reduction_ratio"]
                    - affinity["mean_component_cost_reduction_ratio"],
                }
            )
        comparisons.append(base)
    return comparisons


def _hard_case_summary(rows: List[Dict[str, object]], case_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    case_by_id = {row["case_id"]: row for row in case_rows}
    margins = [float(row["mean_affinity_margin"]) for row in case_rows]
    margin_cutoff = float(np.median(margins)) if margins else 0.0
    grouped = defaultdict(list)
    for row in rows:
        case = case_by_id.get(row["case_id"], {})
        hard = int(case.get("gt_not_top1_count", 0)) > 0 or float(case.get("mean_affinity_margin", 0.0)) <= margin_cutoff
        bucket = "hard" if hard else "easy"
        grouped[(bucket, row["evaluation_mode"], row["method"], int(row["k"]), row["operator"])].append(row)
    return [
        {
            "bucket": bucket,
            "evaluation_mode": evaluation_mode,
            "method": method,
            "k": k,
            "operator": operator,
            "num_cases": len({item["case_id"] for item in items}),
            "mean_method_accuracy": _mean(item["method_accuracy"] for item in items),
            "mean_accuracy_drop_vs_full": _mean(item["accuracy_drop_vs_full"] for item in items),
            "mean_candidate_gt_pair_retention": _mean(item["candidate_gt_pair_retention"] for item in items),
        }
        for (bucket, evaluation_mode, method, k, operator), items in sorted(grouped.items())
    ]


def _write_stage2b_outputs(
    output_dir: str,
    audit: Dict[str, object],
    checkpoint_audit: Dict[str, object],
    summary: Dict[str, object],
    case_rows: List[Dict[str, object]],
    result_rows: List[Dict[str, object]],
    command: str,
) -> None:
    grouped_rows = _grouped_stage2b_metrics(result_rows, case_rows)
    comparison_rows = _comparison_rows(grouped_rows)
    hard_rows = _hard_case_summary(result_rows, case_rows)
    grouped_columns = sorted({key for row in grouped_rows for key in row.keys()})
    comparison_columns = sorted({key for row in comparison_rows for key in row.keys()})
    hard_columns = sorted({key for row in hard_rows for key in row.keys()})
    _write_csv(os.path.join(output_dir, "stage2b_grouped_metrics.csv"), grouped_columns, grouped_rows)
    _write_csv(os.path.join(output_dir, "stage2b_method_comparison.csv"), comparison_columns, comparison_rows)
    _write_csv(os.path.join(output_dir, "stage2b_hard_case_summary.csv"), hard_columns, hard_rows)
    stage2b_summary = {
        "audit": audit,
        "checkpoint_audit": checkpoint_audit,
        "summary": summary,
        "grouped_metrics": grouped_rows,
        "method_comparison": comparison_rows,
        "hard_case_summary": hard_rows,
    }
    with open(os.path.join(output_dir, "stage2b_pairwise_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(stage2b_summary), handle, indent=2)

    non_random_repair_count = sum(
        int(row.get("repair_usage_count", 0))
        for row in result_rows
        if row.get("method") != "random_topk"
    )
    ready = (
        summary["num_pairwise_cases"] >= 20
        and any(row.get("checkpoint_mode") == "checkpoint" for row in result_rows)
        and summary["nan_count"] == 0
        and summary["inf_count"] == 0
        and summary["invariant_pass_rate"] == 1.0
        and summary["strict_assignment_subset_rate"] == 1.0
        and non_random_repair_count == 0
    )
    strict_rows = [
        row
        for row in grouped_rows
        if row["evaluation_mode"] == "strict_masked_pruning" and row["sequence"] == ""
    ]
    if not strict_rows:
        strict_rows = [row for row in grouped_rows if row["evaluation_mode"] == "strict_masked_pruning"]
    partition_rows = [
        row
        for row in grouped_rows
        if row["evaluation_mode"] == "partition_only" and row["sequence"] == ""
    ]
    if not partition_rows:
        partition_rows = [row for row in grouped_rows if row["evaluation_mode"] == "partition_only"]

    lines = [
        "# Stage 2B Pairwise Report",
        "",
        f"Command: `{command}`",
        "Runtime reduction: none.",
        "Original GMTracker source files modified: no.",
        "",
        "## Data Source",
        "",
        f"- MOT root: `{audit['mot_roots'][0]['path'] if audit.get('mot_roots') else ''}`",
        f"- NPY root: `{audit['npy_roots'][0]['path'] if audit.get('npy_roots') else ''}`",
        f"- Labeled npy files: {len(audit.get('usable_labeled_files', []))}",
        "",
        "## Checkpoints",
        "",
        f"- Policy: `{checkpoint_audit['selected']['checkpoint_policy']}`",
        f"- Static checkpoint: `{checkpoint_audit['selected']['static_checkpoint_dir']}`",
        f"- Moving checkpoint: `{checkpoint_audit['selected']['moving_checkpoint_dir']}`",
        "",
        "## Overall",
        "",
        f"- Pairwise cases: {summary['num_pairwise_cases']}",
        f"- Average full_gm accuracy: {summary['average_full_gm_accuracy']:.4f}",
        f"- Invariant pass rate: {summary['invariant_pass_rate']:.4f}",
        f"- Strict assignment subset rate: {summary['strict_assignment_subset_rate']:.4f}",
        f"- NaN/Inf count: {summary['nan_count']}/{summary['inf_count']}",
        f"- Repair usage count: {summary['repair_usage_count']}",
        f"- Non-random-method repair usage count: {non_random_repair_count}",
        "",
        "## Solver Status Counts",
        "",
    ]
    for key, value in summary["solver_status_counts"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Strict Masked Pruning Summary", ""])
    lines.append("| method | k | operator | cases | accuracy | drop | GT retention | candidate reduction | component cost reduction | repairs |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in strict_rows:
        lines.append(
            f"| {row['method']} | {row['k']} | {row['operator']} | {row['num_cases']} | "
            f"{row['mean_method_accuracy']:.4f} | {row['mean_accuracy_drop_vs_full']:.4f} | "
            f"{row['mean_candidate_gt_pair_retention']:.4f} | {row['mean_candidate_reduction_ratio']:.4f} | "
            f"{row['mean_component_cost_reduction_ratio']:.4f} | {row['repair_usage_count']} |"
        )
    lines.extend(["", "## Partition Only Summary", ""])
    lines.append("| method | k | operator | cases | accuracy | GT same-component retention | candidate reduction | component cost reduction | repairs |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in partition_rows:
        lines.append(
            f"| {row['method']} | {row['k']} | {row['operator']} | {row['num_cases']} | "
            f"{row['mean_method_accuracy']:.4f} | {row['mean_gt_same_component_retention']:.4f} | "
            f"{row['mean_candidate_reduction_ratio']:.4f} | {row['mean_component_cost_reduction_ratio']:.4f} | "
            f"{row['repair_usage_count']} |"
        )
    lines.extend(["", "## Method Comparisons", ""])
    lines.append("| mode | k | operator | sens-random acc | sens-random GT retention | sens-affinity acc | sens-affinity GT retention |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for row in comparison_rows:
        if row.get("sequence"):
            continue
        lines.append(
            f"| {row['evaluation_mode']} | {row['k']} | {row['operator']} | "
            f"{row.get('sens_minus_random_accuracy', 0.0):.4f} | "
            f"{row.get('sens_minus_random_candidate_gt_retention', 0.0):.4f} | "
            f"{row.get('sens_minus_affinity_accuracy', 0.0):.4f} | "
            f"{row.get('sens_minus_affinity_candidate_gt_retention', 0.0):.4f} |"
        )
    lines.extend(["", "## Hard Cases", ""])
    lines.append("| bucket | mode | method | k | operator | cases | accuracy | drop | GT retention |")
    lines.append("| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for row in hard_rows:
        lines.append(
            f"| {row['bucket']} | {row['evaluation_mode']} | {row['method']} | {row['k']} | {row['operator']} | "
            f"{row['num_cases']} | {row['mean_method_accuracy']:.4f} | {row['mean_accuracy_drop_vs_full']:.4f} | "
            f"{row['mean_candidate_gt_pair_retention']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"ready_for_stage2C_or_full_tracking: {str(ready).lower()}",
            "This is checkpoint-backed pairwise association only. It does not evaluate IDF1, MOTA, HOTA, or full tracking performance.",
        ]
    )
    with open(os.path.join(output_dir, "stage2b_pairwise_report.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def _write_report(path: str, audit: Dict[str, object], summary: Dict[str, object], checkpoint_mode: str, command: str) -> None:
    ready = (
        summary["num_pairwise_cases"] >= 10
        and summary["nan_count"] == 0
        and summary["inf_count"] == 0
        and summary["invariant_pass_rate"] == 1.0
        and summary["strict_assignment_subset_rate"] == 1.0
        and summary["repair_usage_count"] <= max(1, summary["num_result_rows"])
    )
    lines = [
        "# Stage 2A Pairwise Report",
        "",
        f"Command: `{command}`",
        "",
        f"Usable labeled data found: {audit['has_usable_labeled_pairwise_data']}.",
        f"Pairwise cases: {summary['num_pairwise_cases']}.",
        f"Original GMTracker source files modified: no.",
        f"Checkpoint mode: {checkpoint_mode}.",
        f"Average full_gm accuracy: {summary['average_full_gm_accuracy']:.4f}.",
        f"Invariant pass rate: {summary['invariant_pass_rate']:.4f}.",
        f"Strict assignment subset rate: {summary['strict_assignment_subset_rate']:.4f}.",
        f"NaN/Inf count: {summary['nan_count']}/{summary['inf_count']}.",
        f"Repair usage count: {summary['repair_usage_count']}.",
        "",
        "## Solver Status Counts",
        "",
    ]
    for key, value in summary["solver_status_counts"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Grouped Metrics", ""])
    if summary["grouped_metrics"]:
        lines.append("| group | accuracy | drop | GT retention | candidate reduction | component cost reduction | repairs |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for key, metrics in summary["grouped_metrics"].items():
            lines.append(
                f"| {key} | {metrics['accuracy']:.4f} | {metrics['accuracy_drop']:.4f} | "
                f"{metrics['candidate_gt_pair_retention']:.4f} | {metrics['candidate_reduction_ratio']:.4f} | "
                f"{metrics['component_cost_reduction_ratio']:.4f} | {metrics['repair_usage_count']} |"
            )
    else:
        lines.append("No pairwise results were produced.")
    lines.extend(["", "## Data Requirements", ""])
    if not audit["has_usable_labeled_pairwise_data"]:
        lines.extend(
            [
                "Stage 2A could not run labeled pairwise evaluation because no usable labeled MOT feature `.npy` file was found.",
                "Needed: MOT17 train sequence folders and labeled feature `.npy` files such as `*-gt.npy` with identity column and 512-D ReID features.",
            ]
        )
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"ready_for_stage2b: {str(ready).lower()}",
            "Stage 2A is pairwise-only. It does not evaluate full MOT tracking metrics.",
            "",
        ]
    )
    if summary["warnings"]:
        lines.extend(["## Warnings", ""])
        for warning in summary["warnings"]:
            lines.append(f"- {warning}")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2A real MOT pairwise graph matching/pruning diagnostic.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--mot_root", default=None)
    parser.add_argument("--npy_root", default=None)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--checkpoint_policy", choices=["single", "sequence_aware"], default="single")
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    parser.add_argument("--sequences", nargs="+", default=None)
    parser.add_argument("--max_cases", type=int, default=10)
    parser.add_argument("--min_nodes", type=int, default=3)
    parser.add_argument("--max_nodes", type=int, default=8)
    parser.add_argument("--history_window", type=int, default=30)
    parser.add_argument("--operators", nargs="+", default=["mean_mask"])
    parser.add_argument("--k_values", nargs="+", type=int, default=[2])
    parser.add_argument("--methods", nargs="+", default=["full_gm", "random_topk", "affinity_topk", "sensitivity_topk"])
    parser.add_argument("--evaluation_modes", nargs="+", default=["partition_only", "strict_masked_pruning"])
    parser.add_argument("--geometry_mode", choices=["ones", "bbox_iou"], default="ones")
    parser.add_argument("--reid_thr", type=float, default=-1.1)
    parser.add_argument("--use_reranking", action="store_true")
    parser.add_argument("--output_dir", default="outputs/fgap_stage2a_pairwise")
    parser.add_argument("--sigma", type=float, default=0.25)
    args = parser.parse_args(argv)

    if args.quick:
        args.max_cases = 10
        args.min_nodes = 3
        args.max_nodes = 8
        args.history_window = 30
        args.operators = ["mean_mask"]
        args.k_values = [2]
        args.geometry_mode = "ones"
        args.reid_thr = -1.1

    os.makedirs(args.output_dir, exist_ok=True)
    audit = run_data_audit(args.output_dir, mot_root=args.mot_root, npy_root=args.npy_root, checkpoint_dir=args.checkpoint_dir)
    checkpoint_audit = _checkpoint_audit(args)
    _write_checkpoint_audit(args.output_dir, checkpoint_audit)
    checkpoint_mode = (
        "sequence_aware"
        if args.checkpoint_policy == "sequence_aware"
        else _checkpoint_mode(args.checkpoint_dir)
    )

    if not audit["has_usable_labeled_pairwise_data"]:
        summary = {
            "num_pairwise_cases": 0,
            "num_result_rows": 0,
            "average_full_gm_accuracy": 0.0,
            "grouped_metrics": {},
            "solver_status_counts": {},
            "invariant_pass_rate": 0.0,
            "strict_assignment_subset_rate": 0.0,
            "nan_count": 0,
            "inf_count": 0,
            "repair_usage_count": 0,
            "warnings": ["no_usable_labeled_pairwise_data"],
        }
        _write_csv(os.path.join(args.output_dir, "pairwise_cases.csv"), PAIRWISE_CASE_COLUMNS, [])
        _write_csv(os.path.join(args.output_dir, "pairwise_pruning_results.csv"), RESULT_COLUMNS, [])
        _write_csv(os.path.join(args.output_dir, "pairwise_component_details.csv"), [], [])
        with open(os.path.join(args.output_dir, "stage2a_pairwise_summary.json"), "w", encoding="utf-8") as handle:
            json.dump(_json_safe({"audit": audit, "summary": summary}), handle, indent=2)
        _write_report(os.path.join(args.output_dir, "stage2a_pairwise_report.md"), audit, summary, checkpoint_mode, "python " + " ".join(sys.argv))
        _write_stage2b_outputs(args.output_dir, audit, checkpoint_audit, summary, [], [], "python " + " ".join(sys.argv))
        print("No usable labeled MOT feature file found. Wrote data audit and stopped.")
        return 0

    usable_files = [item["path"] for item in audit["usable_labeled_files"]]
    if args.sequences:
        usable_files = [path for path in usable_files if any(seq in os.path.basename(path) for seq in args.sequences)]

    cases = []
    if args.checkpoint_policy == "sequence_aware":
        case_groups = []
        for path in usable_files:
            new_cases, _ = build_pairwise_cases_from_npy(
                path,
                max_cases=args.max_cases,
                min_nodes=args.min_nodes,
                max_nodes=args.max_nodes,
                history_window=args.history_window,
            )
            case_groups.append(new_cases)
        for idx in range(args.max_cases):
            for group in case_groups:
                if idx < len(group) and len(cases) < args.max_cases:
                    cases.append(group[idx])
    else:
        for path in usable_files:
            if len(cases) >= args.max_cases:
                break
            new_cases, _ = build_pairwise_cases_from_npy(
                path,
                max_cases=args.max_cases - len(cases),
                min_nodes=args.min_nodes,
                max_nodes=args.max_nodes,
                history_window=args.history_window,
            )
            cases.extend(new_cases)

    case_rows: List[Dict[str, object]] = []
    result_rows: List[Dict[str, object]] = []
    component_rows: List[Dict[str, object]] = []
    solver_counts = Counter()
    for case in cases[: args.max_cases]:
        case_checkpoint_dir = _select_checkpoint_dir(args, case.sequence)
        case_row, rows, components, counts = _run_case(
            case,
            checkpoint_dir=case_checkpoint_dir,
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

    summary = _summarize(result_rows, case_rows, solver_counts)
    _write_csv(os.path.join(args.output_dir, "pairwise_cases.csv"), PAIRWISE_CASE_COLUMNS, case_rows)
    _write_csv(os.path.join(args.output_dir, "pairwise_pruning_results.csv"), RESULT_COLUMNS, result_rows)
    component_columns = sorted({key for row in component_rows for key in row.keys()})
    _write_csv(os.path.join(args.output_dir, "pairwise_component_details.csv"), component_columns, component_rows)
    with open(os.path.join(args.output_dir, "stage2a_pairwise_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe({"audit": audit, "cases": case_rows, "results": result_rows, "summary": summary}), handle, indent=2)
    _write_report(os.path.join(args.output_dir, "stage2a_pairwise_report.md"), audit, summary, checkpoint_mode, "python " + " ".join(sys.argv))
    _write_stage2b_outputs(args.output_dir, audit, checkpoint_audit, summary, case_rows, result_rows, "python " + " ".join(sys.argv))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
