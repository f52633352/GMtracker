import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage1.sensitivity_metrics import has_nan_inf
from experiments.fgap_stage2.run_stage2a_pairwise import _json_safe, _select_checkpoint_dir
from experiments.fgap_stage7.edge_forgetting import (
    compute_edge_sensitivity,
    edge_priority_matrix,
    evaluate_sensitivity_mask,
    node_sensitivity_result,
    score_from_sensitivity,
    select_edge_probes,
)
from experiments.fgap_stage7.llm_distillation_dataset import read_jsonl
from experiments.fgap_stage7.llm_guided_fgap import (
    assign_with_mask,
    assignment_agreement,
    candidate_score,
    component_cost,
    proxy_node_scores,
    run_base_case,
    run_method,
    select_proxy_nodes,
    strategy_mask,
    topk_mask,
)
from experiments.fgap_stage7.llm_graph_summary import build_graph_summary
from experiments.fgap_stage7.patch_overlap_penalty import patch_correct_score
from experiments.fgap_stage7.run_stage7a_llm_guided_fgap import load_cases
from experiments.fgap_stage7.student_guided_fgap import load_student_models, student_prediction_for_case


COMBINED_METHODS = [
    "frozen_fgap_no_llm",
    "llm_hybrid",
    "student_probe_selection",
    "student_candidate_prior",
    "node_only_sensitivity",
    "edge_only_sensitivity",
    "node_edge_sensitivity",
    "student_candidate_prior_patch",
    "node_edge_sensitivity_patch",
]


def write_csv(path: str, rows: Sequence[Dict[str, object]], columns: Optional[Sequence[str]] = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if columns is None:
        columns = sorted({key for row in rows for key in row.keys()}) if rows else ["status"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str, payload: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2, sort_keys=True)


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


def load_teacher_predictions(teacher_dir: str) -> Dict[str, Dict[str, object]]:
    rows = read_jsonl(os.path.join(teacher_dir, "llm_parsed_predictions.jsonl"))
    return {
        str(row.get("case_id")): row
        for row in rows
        if row.get("llm_prediction_available", False) and row.get("case_id")
    }


def load_summaries(teacher_dir: str) -> Dict[str, Dict[str, object]]:
    return {str(row.get("case_id")): row for row in read_jsonl(os.path.join(teacher_dir, "llm_graph_summaries.jsonl"))}


def full_assignments(base) -> List[Tuple[int, int]]:
    arr = np.asarray(base.baseline_assignment)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return [(int(row[0]), int(row[1])) for row in arr]
    return [(int(idx), int(tgt)) for idx, tgt in enumerate(arr.reshape(-1))]


def candidate_gt_retention(mask: np.ndarray, case) -> object:
    if not hasattr(case, "gt_perm"):
        return ""
    gt = np.asarray(case.gt_perm).reshape(-1)
    if gt.size == 0:
        return ""
    keep = 0
    total = 0
    for src_idx, tgt_idx in enumerate(gt):
        if src_idx < mask.shape[0] and 0 <= int(tgt_idx) < mask.shape[1]:
            keep += int(bool(mask[src_idx, int(tgt_idx)]))
            total += 1
    return float(keep / max(1, total))


def stage7a_to_common(
    method: str,
    result: Dict[str, object],
    frozen_assignments: Sequence[Tuple[int, int]],
    full_clean: Sequence[Tuple[int, int]],
    case,
) -> Dict[str, object]:
    mask = np.asarray(result.get("mask"), dtype=bool)
    return {
        "method": method,
        "case_id": result.get("case_id", ""),
        "sequence": result.get("sequence", ""),
        "frame": result.get("frame", ""),
        "candidate_before": result.get("candidate_before", 0),
        "candidate_after": result.get("candidate_after", 0),
        "candidate_reduction": result.get("candidate_reduction", 0.0),
        "component_cost_reduction": result.get("component_cost_reduction", 0.0),
        "agreement_with_full": assignment_agreement(result.get("assignments", []), full_clean),
        "agreement_with_frozen_fgap": assignment_agreement(result.get("assignments", []), frozen_assignments),
        "candidate_gt_retention": candidate_gt_retention(mask, case),
        "probe_count_node": result.get("probe_count", 0),
        "probe_count_edge": 0,
        "graphnet_call_count": result.get("graphnet_call_count", 0),
        "scs_call_count": result.get("scs_call_count", 0),
        "runtime_ms": result.get("runtime_ms", 0.0),
        "fallback_rate": result.get("fallback_rate", 0.0),
        "repair_rate": result.get("repair_rate", 0.0),
        "invariant_pass_rate": result.get("invariant_pass_rate", 0.0),
        "has_nan": bool(result.get("has_nan", False)),
        "has_inf": bool(result.get("has_inf", False)),
        "assignments": result.get("assignments", []),
        "mask": mask,
        "notes": "controlled internal edge-forgetting / patch-penalty experiment",
    }


def aggregate(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["method"])].append(row)
    out = []
    for method in COMBINED_METHODS:
        items = grouped.get(method, [])
        if not items:
            continue
        out.append(
            {
                "method": method,
                "cases": len(items),
                "candidate_reduction": mean(row.get("candidate_reduction") for row in items),
                "component_cost_reduction": mean(row.get("component_cost_reduction") for row in items),
                "agreement_with_full": mean(row.get("agreement_with_full") for row in items),
                "agreement_with_frozen_fgap": mean(row.get("agreement_with_frozen_fgap") for row in items),
                "candidate_gt_retention": mean(row.get("candidate_gt_retention") for row in items),
                "MOTA": "",
                "IDF1": "",
                "switches": "",
                "probe_count_node": mean(row.get("probe_count_node") for row in items),
                "probe_count_edge": mean(row.get("probe_count_edge") for row in items),
                "GraphNet/SCS calls": f"{mean(row.get('graphnet_call_count') for row in items):.2f}/{mean(row.get('scs_call_count') for row in items):.2f}",
                "runtime_ms": mean(row.get("runtime_ms") for row in items),
                "invariant_pass_rate": mean(row.get("invariant_pass_rate") for row in items),
                "repair_rate": mean(row.get("repair_rate") for row in items),
                "fallback_rate": mean(row.get("fallback_rate") for row in items),
                "NaN/Inf": f"{sum(int(bool(row.get('has_nan'))) for row in items)}/{sum(int(bool(row.get('has_inf'))) for row in items)}",
                "notes": "controlled internal; not official benchmark",
            }
        )
    return out


def patch_result_from_score(
    method: str,
    base,
    case,
    score: np.ndarray,
    frozen_assignments: Sequence[Tuple[int, int]],
    full_clean: Sequence[Tuple[int, int]],
    k: int,
    rho_protect: float,
    eta_overlap: float,
    probe_count_node: int,
    probe_count_edge: int,
    graphnet_calls: int,
    scs_calls: int,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    corrected, details = patch_correct_score(
        base,
        score,
        case.src_bboxes,
        case.tgt_bboxes,
        rho_protect=rho_protect,
        eta_overlap=eta_overlap,
    )
    mask, final_k, fallback = strategy_mask("adaptive_k", corrected, base.affinity, base.iou_matrix, k, max_k=4)
    mask = mask | topk_mask(base.affinity, k) | topk_mask(base.iou_matrix, k)
    assignments, repair_count = assign_with_mask(base.score_map, base.affinity, mask)
    full_cost = float((mask.shape[0] ** 3) * (mask.shape[1] ** 3)) if mask.size else 1.0
    comp_cost = component_cost(mask)
    has_nan, has_inf = has_nan_inf(corrected, base.affinity, base.score_map)
    result = {
        "method": method,
        "case_id": base.case_id,
        "sequence": base.sequence,
        "frame": int(base.frame),
        "candidate_before": int(mask.shape[0] * mask.shape[1]),
        "candidate_after": int(mask.sum()),
        "candidate_reduction": float(1.0 - int(mask.sum()) / max(1, mask.shape[0] * mask.shape[1])),
        "component_cost_reduction": float(1.0 - comp_cost / full_cost) if full_cost else 0.0,
        "agreement_with_full": assignment_agreement(assignments, full_clean),
        "agreement_with_frozen_fgap": assignment_agreement(assignments, frozen_assignments),
        "candidate_gt_retention": candidate_gt_retention(mask, case),
        "probe_count_node": int(probe_count_node),
        "probe_count_edge": int(probe_count_edge),
        "graphnet_call_count": int(graphnet_calls),
        "scs_call_count": int(scs_calls),
        "runtime_ms": 0.0,
        "fallback_rate": float(bool(fallback)),
        "repair_rate": float(bool(repair_count)),
        "invariant_pass_rate": float(not has_nan and not has_inf),
        "has_nan": bool(has_nan),
        "has_inf": bool(has_inf),
        "final_k": int(final_k),
        "assignments": assignments,
        "mask": mask,
        "notes": "patch score correction only; no neural patch training",
    }
    detail_row = {"case_id": base.case_id, "method": method, **details}
    return result, detail_row


def evaluate(args: argparse.Namespace) -> Dict[str, object]:
    os.makedirs(args.output_dir, exist_ok=True)
    edge_dir = os.path.join(args.output_dir, "stage7c_edge_forgetting")
    patch_dir = os.path.join(args.output_dir, "stage7d_patch_penalty")
    os.makedirs(edge_dir, exist_ok=True)
    os.makedirs(patch_dir, exist_ok=True)

    teacher_predictions = load_teacher_predictions(args.teacher_dir)
    summaries = load_summaries(args.teacher_dir)
    student_models = load_student_models(args.student_dir)
    cases = load_cases(args)[: int(args.max_cases)]

    all_rows: List[Dict[str, object]] = []
    edge_rows: List[Dict[str, object]] = []
    edge_probe_rows: List[Dict[str, object]] = []
    patch_rows: List[Dict[str, object]] = []
    patch_detail_rows: List[Dict[str, object]] = []

    for case_idx, case in enumerate(cases):
        started_case = time.perf_counter()
        checkpoint_dir = _select_checkpoint_dir(args, case.sequence)
        base = run_base_case(case, checkpoint_dir=checkpoint_dir)
        summary = summaries.get(case.case_id)
        if summary is None:
            summary = build_graph_summary(
                case.case_id,
                base.affinity,
                np.ones_like(base.affinity, dtype=bool),
                base.score_map,
                base.iou_matrix,
            )
        proxy_src, proxy_tgt = proxy_node_scores(base.affinity, base.iou_matrix)
        full_clean = full_assignments(base)
        sensitivity_cache: Dict[object, object] = {}
        node_edge_score = None

        t0 = time.perf_counter()
        frozen = run_method(
            "fgap_no_llm",
            base,
            {},
            proxy_src,
            proxy_tgt,
            args.probe_budget_nodes,
            operator="mean_mask",
            checkpoint_dir=checkpoint_dir,
            k=args.base_k,
            delta=0.0,
            sensitivity_cache=sensitivity_cache,
        )
        frozen["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
        frozen_common = stage7a_to_common("frozen_fgap_no_llm", frozen, frozen["assignments"], full_clean, case)
        all_rows.append(frozen_common)
        edge_rows.append(frozen_common)

        if args.run_edge_forgetting:
            node = node_sensitivity_result(
                base,
                proxy_src,
                proxy_tgt,
                args.probe_budget_nodes,
                checkpoint_dir,
                args.base_k,
                sensitivity_cache,
            )
            node_score_parts = score_from_sensitivity(
                base,
                src_sens=node["sensitivity_src"],
                tgt_sens=node["sensitivity_tgt"],
                edge_sens=None,
                beta_n=0.5,
                beta_e=0.0,
                gamma=0.25,
            )
            t0 = time.perf_counter()
            node_eval = evaluate_sensitivity_mask(
                "node_only_sensitivity",
                base,
                node_score_parts[-1],
                frozen["assignments"],
                full_clean,
                args.base_k,
                probe_count_node=int(node["probe_count"]),
                probe_count_edge=0,
                graphnet_calls=int(node["graphnet_call_count"]),
                scs_calls=int(node.get("scs_call_count", 0)),
            )
            node_eval["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
            node_eval["candidate_gt_retention"] = candidate_gt_retention(node_eval["mask"], case)
            all_rows.append(node_eval)
            edge_rows.append(node_eval)

            priority = edge_priority_matrix(base, summary, student_models)
            edge_probes = select_edge_probes(priority, args.max_edge_probes)
            t0 = time.perf_counter()
            edge_sens, probe_details, edge_counts = compute_edge_sensitivity(base, edge_probes, operator="edge_mean_mask")
            edge_runtime_ms = (time.perf_counter() - t0) * 1000.0
            for detail in probe_details:
                detail["edge_priority"] = float(priority[int(detail["src_idx"]), int(detail["tgt_idx"])])
                edge_probe_rows.append(detail)

            edge_score = score_from_sensitivity(
                base,
                src_sens=None,
                tgt_sens=None,
                edge_sens=edge_sens,
                beta_n=0.0,
                beta_e=0.25,
                gamma=0.25,
            )[-1]
            edge_eval = evaluate_sensitivity_mask(
                "edge_only_sensitivity",
                base,
                edge_score,
                frozen["assignments"],
                full_clean,
                args.base_k,
                probe_count_node=0,
                probe_count_edge=len(edge_probes),
                graphnet_calls=1,
                scs_calls=0,
            )
            edge_eval["runtime_ms"] = edge_runtime_ms
            edge_eval["candidate_gt_retention"] = candidate_gt_retention(edge_eval["mask"], case)
            all_rows.append(edge_eval)
            edge_rows.append(edge_eval)

            node_edge_score = score_from_sensitivity(
                base,
                src_sens=node["sensitivity_src"],
                tgt_sens=node["sensitivity_tgt"],
                edge_sens=edge_sens,
                beta_n=0.5,
                beta_e=0.25,
                gamma=0.25,
            )[-1]
            node_edge_eval = evaluate_sensitivity_mask(
                "node_edge_sensitivity",
                base,
                node_edge_score,
                frozen["assignments"],
                full_clean,
                args.base_k,
                probe_count_node=int(node["probe_count"]),
                probe_count_edge=len(edge_probes),
                graphnet_calls=int(node["graphnet_call_count"]),
                scs_calls=int(node.get("scs_call_count", 0)),
            )
            node_edge_eval["runtime_ms"] = edge_runtime_ms
            node_edge_eval["candidate_gt_retention"] = candidate_gt_retention(node_edge_eval["mask"], case)
            all_rows.append(node_edge_eval)
            edge_rows.append(node_edge_eval)
        else:
            edge_sens = np.zeros_like(base.affinity)
            node_edge_score = None

        if case.case_id in teacher_predictions:
            t0 = time.perf_counter()
            llm = run_method(
                "llm_hybrid",
                base,
                teacher_predictions[case.case_id],
                proxy_src,
                proxy_tgt,
                args.probe_budget_nodes,
                operator="mean_mask",
                checkpoint_dir=checkpoint_dir,
                k=args.base_k,
                delta=0.25,
                sensitivity_cache=sensitivity_cache,
            )
            llm["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
            all_rows.append(stage7a_to_common("llm_hybrid", llm, frozen["assignments"], full_clean, case))

        if student_models:
            student_pred = student_prediction_for_case(base, summary, student_models, args.probe_budget_nodes)
            for method, mapped in (
                ("student_probe_selection", "llm_probe_selection"),
                ("student_candidate_prior", "llm_candidate_prior"),
            ):
                t0 = time.perf_counter()
                result = run_method(
                    mapped,
                    base,
                    student_pred,
                    proxy_src,
                    proxy_tgt,
                    args.probe_budget_nodes,
                    operator="mean_mask",
                    checkpoint_dir=checkpoint_dir,
                    k=args.base_k,
                    delta=0.25,
                    sensitivity_cache=sensitivity_cache,
                )
                result["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
                all_rows.append(stage7a_to_common(method, result, frozen["assignments"], full_clean, case))

            if args.run_patch_penalty:
                selected_src, selected_tgt = select_proxy_nodes(proxy_src, proxy_tgt, args.probe_budget_nodes)
                node_cache_key = (tuple(selected_src), tuple(selected_tgt))
                if node_cache_key in sensitivity_cache:
                    src_sens, tgt_sens, _, _ = sensitivity_cache[node_cache_key]
                else:
                    src_sens = frozen["sensitivity_src"]
                    tgt_sens = frozen["sensitivity_tgt"]
                _, _, student_score = candidate_score(
                    base.affinity,
                    src_sens,
                    tgt_sens,
                    base.iou_matrix,
                    student_pred.get("candidate_priority_edges", []),
                    delta=0.25,
                )
                t0 = time.perf_counter()
                student_patch, student_patch_detail = patch_result_from_score(
                    "student_candidate_prior_patch",
                    base,
                    case,
                    student_score,
                    frozen["assignments"],
                    full_clean,
                    args.base_k,
                    args.rho_protect,
                    args.eta_overlap,
                    probe_count_node=int(frozen["probe_count"]),
                    probe_count_edge=0,
                    graphnet_calls=int(frozen["graphnet_call_count"]),
                    scs_calls=int(frozen.get("scs_call_count", 0)),
                )
                student_patch["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
                all_rows.append(student_patch)
                patch_rows.append(stage7a_to_common("frozen_fgap_no_llm", frozen, frozen["assignments"], full_clean, case))
                no_patch = [row for row in all_rows if row["case_id"] == base.case_id and row["method"] == "student_candidate_prior"][-1]
                patch_rows.append(no_patch)
                patch_rows.append(student_patch)
                patch_detail_rows.append(student_patch_detail)

                if node_edge_score is not None:
                    t0 = time.perf_counter()
                    node_edge_patch, node_edge_patch_detail = patch_result_from_score(
                        "node_edge_sensitivity_patch",
                        base,
                        case,
                        node_edge_score,
                        frozen["assignments"],
                        full_clean,
                        args.base_k,
                        args.rho_protect,
                        args.eta_overlap,
                        probe_count_node=int(frozen["probe_count"]),
                        probe_count_edge=int(min(args.max_edge_probes, base.affinity.size)),
                        graphnet_calls=int(frozen["graphnet_call_count"]),
                        scs_calls=int(frozen.get("scs_call_count", 0)),
                    )
                    node_edge_patch["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
                    all_rows.append(node_edge_patch)
                    node_edge_no_patch = [row for row in all_rows if row["case_id"] == base.case_id and row["method"] == "node_edge_sensitivity"][-1]
                    patch_rows.append(node_edge_no_patch)
                    patch_rows.append(node_edge_patch)
                    patch_detail_rows.append(node_edge_patch_detail)

        elapsed_ms = (time.perf_counter() - started_case) * 1000.0
        for row in all_rows:
            if row.get("case_id") == case.case_id and not row.get("case_runtime_ms"):
                row["case_runtime_ms"] = elapsed_ms

    for row in all_rows:
        row.pop("assignments", None)
        row.pop("mask", None)
    for row in edge_rows:
        row.pop("assignments", None)
        row.pop("mask", None)
    for row in patch_rows:
        row.pop("assignments", None)
        row.pop("mask", None)

    edge_summary = aggregate(edge_rows)
    patch_summary = aggregate(patch_rows)
    combined = aggregate(all_rows)

    write_csv(os.path.join(edge_dir, "edge_probe_details.csv"), edge_probe_rows)
    write_csv(os.path.join(edge_dir, "node_vs_edge_vs_both.csv"), edge_summary)
    write_csv(os.path.join(patch_dir, "patch_penalty_results.csv"), patch_summary)
    write_csv(os.path.join(patch_dir, "patch_overlap_details.csv"), patch_detail_rows)
    write_csv(os.path.join(args.output_dir, "stage7e_combined_comparison.csv"), combined)

    dashboard = {
        "experiment": "controlled internal edge-forgetting / patch-penalty experiment",
        "cases": len(cases),
        "edge_forgetting_rows": len(edge_probe_rows),
        "combined_methods": combined,
        "has_nan_count": int(sum(int(bool(row.get("has_nan"))) for row in all_rows)),
        "has_inf_count": int(sum(int(bool(row.get("has_inf"))) for row in all_rows)),
        "original_gmtracker_sources_modified": protected_sources_modified(),
        "llm_api_called": False,
    }
    write_json(os.path.join(args.output_dir, "stage7cd_dashboard.json"), dashboard)
    write_stage_reports(args, edge_summary, patch_summary, combined, dashboard)
    return dashboard


def protected_sources_modified() -> bool:
    import subprocess

    protected = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]
    completed = subprocess.run(
        ["git", "diff", "--name-only", "--"] + protected,
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return bool(completed.stdout.strip())


def _markdown_table(rows: Sequence[Dict[str, object]]) -> str:
    if not rows:
        return "_No rows._"
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows:
        vals = []
        for col in cols:
            val = row.get(col, "")
            if isinstance(val, float):
                vals.append(f"{val:.4f}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_stage_reports(
    args: argparse.Namespace,
    edge_summary: Sequence[Dict[str, object]],
    patch_summary: Sequence[Dict[str, object]],
    combined: Sequence[Dict[str, object]],
    dashboard: Dict[str, object],
) -> None:
    command = "python " + " ".join(sys.argv)
    protected = "yes" if dashboard["original_gmtracker_sources_modified"] else "no"
    caveat = "controlled internal edge-forgetting / patch-penalty experiment, not official benchmark"
    edge_path = os.path.join(args.output_dir, "stage7c_edge_forgetting", "stage7c_edge_forgetting_report.md")
    patch_path = os.path.join(args.output_dir, "stage7d_patch_penalty", "stage7d_patch_penalty_report.md")
    final_path = os.path.join(args.output_dir, "stage7cd_final_report.md")

    edge_text = f"""# Stage 7C Edge Forgetting

Exact command:
`{command}`

Original GMTracker source files modified: {protected}

Label: {caveat}

## Result
{_markdown_table(edge_summary)}

Edge forgetting uses budgeted score-level edge perturbations only. It does not use GT to select probes.
"""
    patch_text = f"""# Stage 7D Patch Overlap Penalty

Exact command:
`{command}`

Original GMTracker source files modified: {protected}

Label: {caveat}

## Result
{_markdown_table(patch_summary)}

Patch implementation: score correction only. No neural patch loss was trained.
"""
    final_text = f"""# Stage 7C/D Final Report

Exact command:
`{command}`

Original GMTracker source files modified: {protected}

LLM API called in this stage: no

Cases: {dashboard['cases']}

NaN/Inf count: {dashboard['has_nan_count']}/{dashboard['has_inf_count']}

Label: {caveat}

## Edge Forgetting Result
{_markdown_table(edge_summary)}

## Patch Penalty Result
{_markdown_table(patch_summary)}

## Combined Comparison
{_markdown_table(combined)}

## Interpretation

This run covers the two original-draft alignment gaps: edge-level forgetting and overlap-aware patch score correction.
Whether edge forgetting or patch correction improves pruning should be judged from the same-case candidate reduction and assignment agreement columns above. GT retention is reported only post-hoc when available.

## Limitations

This is a small controlled internal MOT subset. It is not an official benchmark, does not train the tracker, and does not claim SOTA.
"""
    for path, text in ((edge_path, edge_text), (patch_path, patch_text), (final_path, final_text)):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 7C/D edge forgetting and patch penalty experiment.")
    parser.add_argument("--mot_root", default="")
    parser.add_argument("--npy_root", required=True)
    parser.add_argument("--student_dir", required=True)
    parser.add_argument("--teacher_dir", required=True)
    parser.add_argument("--sequences", nargs="+", default=["MOT17-05", "MOT17-09", "MOT17-10"])
    parser.add_argument("--max_cases", type=int, default=20)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--min_nodes", type=int, default=3)
    parser.add_argument("--max_nodes", type=int, default=8)
    parser.add_argument("--history_window", type=int, default=30)
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--max_edge_probes", type=int, default=16)
    parser.add_argument("--base_k", type=int, default=2)
    parser.add_argument("--rho_protect", type=float, default=0.25)
    parser.add_argument("--eta_overlap", type=float, default=0.10)
    parser.add_argument("--run_edge_forgetting", action="store_true")
    parser.add_argument("--run_patch_penalty", action="store_true")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--checkpoint_policy", default="sequence_aware")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dashboard = evaluate(args)
    print(json.dumps(_json_safe({
        "status": "stage7cd_complete",
        "cases": dashboard["cases"],
        "llm_api_called": False,
        "original_gmtracker_sources_modified": dashboard["original_gmtracker_sources_modified"],
        "has_nan_count": dashboard["has_nan_count"],
        "has_inf_count": dashboard["has_inf_count"],
        "output_dir": args.output_dir,
    }), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
