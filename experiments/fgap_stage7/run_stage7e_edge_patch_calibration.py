import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage2.run_stage2a_pairwise import _json_safe, _select_checkpoint_dir
from experiments.fgap_stage7.edge_forgetting import (
    compute_edge_sensitivity,
    edge_priority_matrix,
    node_sensitivity_result,
    score_from_sensitivity,
    select_edge_probes,
)
from experiments.fgap_stage7.edge_patch_calibration import (
    aggregate_rows,
    calibrated_score,
    evaluate_score,
    mean,
    patch_correct_score_triggered,
    select_best_edge,
    select_best_patch,
)
from experiments.fgap_stage7.llm_distillation_dataset import read_jsonl
from experiments.fgap_stage7.llm_guided_fgap import (
    assignment_agreement,
    candidate_score,
    proxy_node_scores,
    run_base_case,
    run_method,
)
from experiments.fgap_stage7.llm_graph_summary import build_graph_summary
from experiments.fgap_stage7.run_stage7a_llm_guided_fgap import load_cases
from experiments.fgap_stage7.run_stage7cd_edge_patch import candidate_gt_retention, full_assignments
from experiments.fgap_stage7.student_guided_fgap import load_student_models, student_prediction_for_case


EDGE_BETA_N = [0.25, 0.50, 0.75]
EDGE_BETA_E = [0.10, 0.25, 0.50, 0.75, 1.00]
EDGE_AGGREGATIONS = ["mean", "max", "topk_mean"]
NORMALIZATIONS = ["minmax", "rank_percentile"]
PATCH_RHO = [0.00, 0.05, 0.10, 0.15, 0.25]
PATCH_ETA = [0.00, 0.05, 0.10, 0.20, 0.40]
PATCH_TRIGGERS = ["always", "only_high_overlap_component", "only_low_margin_component"]


def write_csv(path: str, rows: Sequence[Dict[str, object]], columns: Sequence[str] = None) -> None:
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


def load_teacher_predictions(teacher_dir: str) -> Dict[str, Dict[str, object]]:
    rows = read_jsonl(os.path.join(teacher_dir, "llm_parsed_predictions.jsonl"))
    return {
        str(row.get("case_id")): row
        for row in rows
        if row.get("llm_prediction_available", False) and row.get("case_id")
    }


def load_summaries(teacher_dir: str) -> Dict[str, Dict[str, object]]:
    return {str(row.get("case_id")): row for row in read_jsonl(os.path.join(teacher_dir, "llm_graph_summaries.jsonl"))}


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


def stage7_result_to_row(method: str, result: Dict[str, object], frozen_assignments, full_clean, case) -> Dict[str, object]:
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
        "assignment_agreement_with_full": assignment_agreement(result.get("assignments", []), full_clean),
        "assignment_agreement_with_frozen": assignment_agreement(result.get("assignments", []), frozen_assignments),
        "candidate_gt_retention": candidate_gt_retention(mask, case),
        "overlap_score_before": "",
        "overlap_score_after": "",
        "overlap_reduction": "",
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
        "notes": "controlled internal edge/patch calibration experiment",
    }


def build_case_records(args: argparse.Namespace) -> List[Dict[str, object]]:
    teacher_predictions = load_teacher_predictions(args.teacher_dir)
    summaries = load_summaries(args.teacher_dir)
    student_models = load_student_models(args.student_dir)
    records: List[Dict[str, object]] = []
    for case in load_cases(args)[: int(args.max_cases)]:
        checkpoint_dir = _select_checkpoint_dir(args, case.sequence)
        base = run_base_case(case, checkpoint_dir=checkpoint_dir)
        summary = summaries.get(case.case_id)
        if summary is None:
            summary = build_graph_summary(case.case_id, base.affinity, np.ones_like(base.affinity, dtype=bool), base.score_map, base.iou_matrix)
        proxy_src, proxy_tgt = proxy_node_scores(base.affinity, base.iou_matrix)
        full_clean = full_assignments(base)
        sensitivity_cache: Dict[object, object] = {}

        started = time.perf_counter()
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
        frozen["runtime_ms"] = (time.perf_counter() - started) * 1000.0

        node = node_sensitivity_result(
            base,
            proxy_src,
            proxy_tgt,
            args.probe_budget_nodes,
            checkpoint_dir,
            args.base_k,
            sensitivity_cache,
        )
        priority = edge_priority_matrix(base, summary, student_models)
        edge_probes = select_edge_probes(priority, args.max_edge_probes)
        edge_started = time.perf_counter()
        edge_sens, edge_probe_rows, _ = compute_edge_sensitivity(base, edge_probes, operator="edge_mean_mask")
        edge_runtime_ms = (time.perf_counter() - edge_started) * 1000.0

        student_pred = student_prediction_for_case(base, summary, student_models, args.probe_budget_nodes) if student_models else {}
        records.append(
            {
                "case": case,
                "base": base,
                "summary": summary,
                "teacher_prediction": teacher_predictions.get(case.case_id),
                "student_prediction": student_pred,
                "proxy_src": proxy_src,
                "proxy_tgt": proxy_tgt,
                "full_clean": full_clean,
                "frozen": frozen,
                "node": node,
                "edge_sens": edge_sens,
                "edge_probes": edge_probes,
                "edge_probe_rows": edge_probe_rows,
                "edge_runtime_ms": edge_runtime_ms,
                "sensitivity_cache": sensitivity_cache,
                "checkpoint_dir": checkpoint_dir,
            }
        )
    return records


def run_edge_ablation(args: argparse.Namespace, records: Sequence[Dict[str, object]]) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for record in records:
        base = record["base"]
        case = record["case"]
        frozen_assignments = record["frozen"]["assignments"]
        full_clean = record["full_clean"]
        node = record["node"]
        edge_sens = record["edge_sens"]

        for beta_n in EDGE_BETA_N:
            for beta_e in EDGE_BETA_E:
                for aggregation in EDGE_AGGREGATIONS:
                    for normalization in NORMALIZATIONS:
                        started = time.perf_counter()
                        score, aux = calibrated_score(
                            base,
                            node["sensitivity_src"],
                            node["sensitivity_tgt"],
                            edge_sens,
                            beta_n=beta_n,
                            beta_e=beta_e,
                            edge_aggregation=aggregation,
                            normalization=normalization,
                            alpha=1.0,
                            gamma=0.25,
                        )
                        row = evaluate_score(
                            "node_edge_sensitivity_variant",
                            base,
                            case,
                            score,
                            frozen_assignments,
                            full_clean,
                            candidate_gt_retention,
                            args.base_k,
                            probe_count_node=int(node["probe_count"]),
                            probe_count_edge=len(record["edge_probes"]),
                            graphnet_calls=int(node["graphnet_call_count"]),
                            scs_calls=int(node.get("scs_call_count", 0)),
                            notes="controlled internal edge fusion ablation",
                        )
                        row.update(
                            {
                                "beta_n": beta_n,
                                "beta_e": beta_e,
                                "edge_aggregation": aggregation,
                                "normalization": normalization,
                                "runtime_ms": (time.perf_counter() - started) * 1000.0,
                                **aux,
                            }
                        )
                        rows.append(row)
    aggregate = aggregate_rows(rows, ["beta_n", "beta_e", "edge_aggregation", "normalization"])
    best = select_best_edge(aggregate)
    return aggregate, best


def row_score_from_params(record: Dict[str, object], params: Dict[str, object]) -> np.ndarray:
    return calibrated_score(
        record["base"],
        record["node"]["sensitivity_src"],
        record["node"]["sensitivity_tgt"],
        record["edge_sens"],
        beta_n=float(params["beta_n"]),
        beta_e=float(params["beta_e"]),
        edge_aggregation=str(params["edge_aggregation"]),
        normalization=str(params["normalization"]),
        alpha=1.0,
        gamma=0.25,
    )[0]


def run_patch_ablation(args: argparse.Namespace, records: Sequence[Dict[str, object]], best_edge: Dict[str, object], frozen_candidate_reduction: float) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for record in records:
        base = record["base"]
        case = record["case"]
        frozen_assignments = record["frozen"]["assignments"]
        full_clean = record["full_clean"]
        node = record["node"]

        _, _, student_score = candidate_score(
            base.affinity,
            node["sensitivity_src"],
            node["sensitivity_tgt"],
            base.iou_matrix,
            record["student_prediction"].get("candidate_priority_edges", []),
            delta=0.25,
        )
        edge_score = row_score_from_params(record, best_edge)
        bases = [
            ("student_candidate_prior_patch_variant", "student_candidate_prior_no_patch", student_score),
            ("best_node_edge_patch_variant", "best_node_edge_no_patch", edge_score),
        ]
        for method, source_method, source_score in bases:
            for rho in PATCH_RHO:
                for eta in PATCH_ETA:
                    for trigger in PATCH_TRIGGERS:
                        started = time.perf_counter()
                        corrected, detail = patch_correct_score_triggered(
                            base,
                            source_score,
                            case.src_bboxes,
                            case.tgt_bboxes,
                            rho_protect=rho,
                            eta_overlap=eta,
                            trigger=trigger,
                            overlap_threshold=args.overlap_threshold,
                            margin_threshold=args.low_margin_threshold,
                        )
                        row = evaluate_score(
                            method,
                            base,
                            case,
                            corrected,
                            frozen_assignments,
                            full_clean,
                            candidate_gt_retention,
                            args.base_k,
                            probe_count_node=int(node["probe_count"]),
                            probe_count_edge=len(record["edge_probes"]) if "node_edge" in method else 0,
                            graphnet_calls=int(node["graphnet_call_count"]),
                            scs_calls=int(node.get("scs_call_count", 0)),
                            notes=f"patch calibration source={source_method}",
                        )
                        row.update(
                            {
                                "source_method": source_method,
                                "rho_protect": rho,
                                "eta_overlap": eta,
                                "patch_trigger": trigger,
                                "runtime_ms": (time.perf_counter() - started) * 1000.0,
                                **detail,
                            }
                        )
                        rows.append(row)
    aggregate = aggregate_rows(rows, ["source_method", "rho_protect", "eta_overlap", "patch_trigger"])
    best = select_best_patch(aggregate, frozen_candidate_reduction=frozen_candidate_reduction)
    return aggregate, best


def run_final_comparison(args: argparse.Namespace, records: Sequence[Dict[str, object]], best_edge: Dict[str, object], best_patch: Dict[str, object]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for record in records:
        base = record["base"]
        case = record["case"]
        frozen_assignments = record["frozen"]["assignments"]
        full_clean = record["full_clean"]
        proxy_src = record["proxy_src"]
        proxy_tgt = record["proxy_tgt"]
        node = record["node"]

        rows.append(stage7_result_to_row("frozen_fgap_no_llm", record["frozen"], frozen_assignments, full_clean, case))

        if record["teacher_prediction"]:
            started = time.perf_counter()
            llm = run_method(
                "llm_hybrid",
                base,
                record["teacher_prediction"],
                proxy_src,
                proxy_tgt,
                args.probe_budget_nodes,
                operator="mean_mask",
                checkpoint_dir=record["checkpoint_dir"],
                k=args.base_k,
                delta=0.25,
                sensitivity_cache=record["sensitivity_cache"],
            )
            llm["runtime_ms"] = (time.perf_counter() - started) * 1000.0
            rows.append(stage7_result_to_row("llm_hybrid", llm, frozen_assignments, full_clean, case))

        for method, mapped in (
            ("student_probe_selection", "llm_probe_selection"),
            ("student_candidate_prior", "llm_candidate_prior"),
        ):
            started = time.perf_counter()
            result = run_method(
                mapped,
                base,
                record["student_prediction"],
                proxy_src,
                proxy_tgt,
                args.probe_budget_nodes,
                operator="mean_mask",
                checkpoint_dir=record["checkpoint_dir"],
                k=args.base_k,
                delta=0.25,
                sensitivity_cache=record["sensitivity_cache"],
            )
            result["runtime_ms"] = (time.perf_counter() - started) * 1000.0
            rows.append(stage7_result_to_row(method, result, frozen_assignments, full_clean, case))

        edge_score = row_score_from_params(record, best_edge)
        edge_row = evaluate_score(
            "best_edge_fusion",
            base,
            case,
            edge_score,
            frozen_assignments,
            full_clean,
            candidate_gt_retention,
            args.base_k,
            probe_count_node=int(node["probe_count"]),
            probe_count_edge=len(record["edge_probes"]),
            graphnet_calls=int(node["graphnet_call_count"]),
            scs_calls=int(node.get("scs_call_count", 0)),
            notes="best edge fusion selected without GT",
        )
        edge_row.update({"overlap_score_before": "", "overlap_score_after": "", "overlap_reduction": ""})
        rows.append(edge_row)

        _, _, student_score = candidate_score(
            base.affinity,
            node["sensitivity_src"],
            node["sensitivity_tgt"],
            base.iou_matrix,
            record["student_prediction"].get("candidate_priority_edges", []),
            delta=0.25,
        )
        best_patch_source = str(best_patch.get("source_method", "student_candidate_prior_no_patch"))
        student_corrected, student_detail = patch_correct_score_triggered(
            base,
            student_score,
            case.src_bboxes,
            case.tgt_bboxes,
            rho_protect=float(best_patch["rho_protect"]),
            eta_overlap=float(best_patch["eta_overlap"]),
            trigger=str(best_patch["patch_trigger"]),
            overlap_threshold=args.overlap_threshold,
            margin_threshold=args.low_margin_threshold,
        )
        student_patch_row = evaluate_score(
            "best_patch_student",
            base,
            case,
            student_corrected,
            frozen_assignments,
            full_clean,
            candidate_gt_retention,
            args.base_k,
            probe_count_node=int(node["probe_count"]),
            probe_count_edge=0,
            graphnet_calls=int(node["graphnet_call_count"]),
            scs_calls=int(node.get("scs_call_count", 0)),
            notes="best patch selected without GT",
        )
        student_patch_row.update(student_detail)
        rows.append(student_patch_row)

        edge_corrected, edge_detail = patch_correct_score_triggered(
            base,
            edge_score,
            case.src_bboxes,
            case.tgt_bboxes,
            rho_protect=float(best_patch["rho_protect"]),
            eta_overlap=float(best_patch["eta_overlap"]),
            trigger=str(best_patch["patch_trigger"]),
            overlap_threshold=args.overlap_threshold,
            margin_threshold=args.low_margin_threshold,
        )
        edge_patch_row = evaluate_score(
            "best_edge_patch_combined",
            base,
            case,
            edge_corrected,
            frozen_assignments,
            full_clean,
            candidate_gt_retention,
            args.base_k,
            probe_count_node=int(node["probe_count"]),
            probe_count_edge=len(record["edge_probes"]),
            graphnet_calls=int(node["graphnet_call_count"]),
            scs_calls=int(node.get("scs_call_count", 0)),
            notes="best patch selected without GT",
        )
        edge_patch_row.update(edge_detail)
        rows.append(edge_patch_row)

        if "student" not in best_patch_source:
            final_score = edge_corrected
            final_detail = edge_detail
        else:
            final_score = student_score
            if float(best_patch.get("candidate_reduction", 0.0)) >= mean([r.get("candidate_reduction", 0.0) for r in rows if r.get("method") == "student_candidate_prior"]):
                final_score = student_corrected
                final_detail = student_detail
            else:
                final_detail = {"overlap_score_before": "", "overlap_score_after": "", "overlap_reduction": ""}
        final_row = evaluate_score(
            "final_fapmatcher_calibrated",
            base,
            case,
            final_score,
            frozen_assignments,
            full_clean,
            candidate_gt_retention,
            args.base_k,
            probe_count_node=int(node["probe_count"]),
            probe_count_edge=len(record["edge_probes"]),
            graphnet_calls=int(node["graphnet_call_count"]),
            scs_calls=int(node.get("scs_call_count", 0)),
            notes="student prior + calibrated edge/patch decision; no LLM call",
        )
        final_row.update(final_detail)
        rows.append(final_row)
    return aggregate_rows(rows)


def _markdown_table(rows: Sequence[Dict[str, object]]) -> str:
    if not rows:
        return "_No rows._"
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows:
        vals = []
        for col in cols:
            value = row.get(col, "")
            vals.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_report(args, edge_rows, patch_rows, final_rows, best_edge, best_patch, dashboard):
    command = "python " + " ".join(sys.argv)
    path = os.path.join(args.output_dir, "stage7e_calibration_report.md")
    text = f"""# Stage 7E Edge/Patch Calibration Report

Exact command:
`{command}`

Original GMTracker source files modified: {'yes' if dashboard['original_gmtracker_sources_modified'] else 'no'}

LLM API called: no

Label: controlled internal edge/patch calibration experiment, not official benchmark

## Best Edge Fusion Parameters

```json
{json.dumps(_json_safe(best_edge), indent=2, sort_keys=True)}
```

## Best Patch Parameters

```json
{json.dumps(_json_safe(best_patch), indent=2, sort_keys=True)}
```

## Final Calibrated Comparison

{_markdown_table(final_rows)}

## Interpretation

Edge fusion is selected without GT labels, using assignment preservation, invariant pass rate, candidate reduction, and runtime. GT retention is reported only post-hoc.

Patch calibration is selected without GT labels, using assignment preservation, invariant pass rate, overlap reduction, and candidate reduction above the frozen baseline.

## Limitations

This is a 20-case controlled MOT calibration. It is not an official benchmark and does not claim SOTA.
"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 7E edge/patch calibration.")
    parser.add_argument("--mot_root", default="")
    parser.add_argument("--npy_root", required=True)
    parser.add_argument("--student_dir", required=True)
    parser.add_argument("--teacher_dir", required=True)
    parser.add_argument("--stage7cd_dir", required=True)
    parser.add_argument("--sequences", nargs="+", default=["MOT17-05", "MOT17-09", "MOT17-10"])
    parser.add_argument("--max_cases", type=int, default=20)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--min_nodes", type=int, default=3)
    parser.add_argument("--max_nodes", type=int, default=8)
    parser.add_argument("--history_window", type=int, default=30)
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--max_edge_probes", type=int, default=16)
    parser.add_argument("--base_k", type=int, default=2)
    parser.add_argument("--run_edge_fusion_ablation", action="store_true")
    parser.add_argument("--run_patch_ablation", action="store_true")
    parser.add_argument("--run_final_calibrated_comparison", action="store_true")
    parser.add_argument("--overlap_threshold", type=float, default=0.5)
    parser.add_argument("--low_margin_threshold", type=float, default=0.05)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--checkpoint_policy", default="sequence_aware")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    records = build_case_records(args)
    if not records:
        raise RuntimeError("No Stage 7E cases were loaded.")

    edge_rows: List[Dict[str, object]] = []
    patch_rows: List[Dict[str, object]] = []
    best_edge: Dict[str, object] = {}
    best_patch: Dict[str, object] = {}
    final_rows: List[Dict[str, object]] = []

    if args.run_edge_fusion_ablation:
        edge_rows, best_edge = run_edge_ablation(args, records)
        write_csv(os.path.join(args.output_dir, "edge_fusion_ablation.csv"), edge_rows)
    if not best_edge:
        raise RuntimeError("Stage 7E requires edge fusion ablation to select parameters.")

    frozen_candidate_reduction = mean(row["candidate_reduction"] for row in aggregate_rows([stage7_result_to_row("frozen_fgap_no_llm", r["frozen"], r["frozen"]["assignments"], r["full_clean"], r["case"]) for r in records]))
    if args.run_patch_ablation:
        patch_rows, best_patch = run_patch_ablation(args, records, best_edge, frozen_candidate_reduction)
        write_csv(os.path.join(args.output_dir, "patch_parameter_ablation.csv"), patch_rows)
    if not best_patch:
        best_patch = {"source_method": "student_candidate_prior_no_patch", "rho_protect": 0.0, "eta_overlap": 0.0, "patch_trigger": "always"}

    if args.run_final_calibrated_comparison:
        final_rows = run_final_comparison(args, records, best_edge, best_patch)
        write_csv(os.path.join(args.output_dir, "final_calibrated_comparison.csv"), final_rows)

    dashboard = {
        "experiment": "controlled internal edge/patch calibration experiment",
        "cases": len(records),
        "llm_api_called": False,
        "original_gmtracker_sources_modified": protected_sources_modified(),
        "best_edge_fusion": best_edge,
        "best_patch": best_patch,
        "final_comparison": final_rows,
        "has_nan_count": sum(int(str(row.get("NaN/Inf", "0/0")).split("/")[0]) for row in final_rows),
        "has_inf_count": sum(int(str(row.get("NaN/Inf", "0/0")).split("/")[1]) for row in final_rows),
        "selection_uses_gt": False,
    }
    write_json(os.path.join(args.output_dir, "stage7e_calibration_dashboard.json"), dashboard)
    write_report(args, edge_rows, patch_rows, final_rows, best_edge, best_patch, dashboard)
    print(json.dumps(_json_safe({"status": "stage7e_complete", "cases": len(records), "output_dir": args.output_dir, "llm_api_called": False, "original_gmtracker_sources_modified": dashboard["original_gmtracker_sources_modified"]}), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
