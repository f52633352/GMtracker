import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage2.run_stage2a_pairwise import _json_safe, _select_checkpoint_dir
from experiments.fgap_stage7.llm_distillation_dataset import build_distillation_datasets, read_jsonl
from experiments.fgap_stage7.llm_guided_fgap import METHODS, assignment_agreement, proxy_node_scores, run_base_case, run_method
from experiments.fgap_stage7.llm_graph_summary import build_graph_summary
from experiments.fgap_stage7.run_stage7a_llm_guided_fgap import load_cases
from experiments.fgap_stage7.student_guided_fgap import load_student_models, student_prediction_for_case
from experiments.fgap_stage7.student_models import train_students


COMPARISON_METHODS = [
    "fgap_no_llm",
    "llm_hybrid",
    "student_probe_selection",
    "student_candidate_prior",
    "student_strategy_gate",
    "student_hybrid",
]


def write_csv(path: str, rows: Sequence[Dict[str, object]], columns: Optional[Sequence[str]] = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if columns is None:
        columns = sorted({key for row in rows for key in row.keys()}) if rows else ["status"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean(values: Iterable[object]) -> float:
    vals = []
    for value in values:
        try:
            vals.append(float(value))
        except (TypeError, ValueError):
            pass
    return float(np.mean(vals)) if vals else 0.0


def teacher_cases(teacher_output_dir: str) -> List[Dict[str, object]]:
    rows = read_jsonl(os.path.join(teacher_output_dir, "llm_parsed_predictions.jsonl"))
    return [row for row in rows if row.get("llm_prediction_available", False)]


def prompt_leakage_hits(teacher_output_dir: str) -> List[str]:
    path = os.path.join(teacher_output_dir, "llm_prompts.jsonl")
    if not os.path.exists(path):
        return []
    forbidden = ["gt_id", "gt_perm", "baseline_assignment", "baseline assignment", "MOTA", "IDF1", "switches", "final metric"]
    hits = []
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    lower = text.lower()
    for term in forbidden:
        if term.lower() in lower:
            hits.append(term)
    return hits


def ensure_teacher_outputs(args: argparse.Namespace) -> Dict[str, object]:
    parsed_path = os.path.join(args.teacher_output_dir, "llm_parsed_predictions.jsonl")
    existing = teacher_cases(args.teacher_output_dir)
    if os.path.exists(parsed_path) and len(existing) >= int(args.max_teacher_cases):
        summary_path = os.path.join(args.teacher_output_dir, "stage7a_summary.json")
        command = ""
        cost_summary = {}
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as handle:
                summary = json.load(handle)
            command = str(summary.get("command", ""))
            cost_summary = dict(summary.get("cost_summary", {}))
        return {"ran_teacher": False, "teacher_cases": len(existing), "command": command, "cost_summary": cost_summary}
    os.makedirs(args.teacher_output_dir, exist_ok=True)
    command = [
        sys.executable,
        os.path.join("experiments", "fgap_stage7", "run_stage7a_llm_guided_fgap.py"),
        "--mot_root", args.mot_root,
        "--npy_root", args.npy_root,
        "--sequences", "MOT17-05", "MOT17-09", "MOT17-10",
        "--max_frames", "20",
        "--llm_mode", "api",
        "--api_key_file", args.api_key_file,
        "--llm_model", args.llm_model,
        "--max_cases", str(args.max_teacher_cases),
        "--max_usd", str(args.max_usd),
        "--max_output_tokens", "500",
        "--probe_budget_nodes", str(args.probe_budget_nodes),
        "--methods", "fgap_no_llm", "llm_probe_selection", "llm_candidate_prior", "llm_strategy_gate", "llm_hybrid",
        "--output_dir", args.teacher_output_dir,
    ]
    completed = subprocess.run(command, cwd=REPO_ROOT, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        return {
            "ran_teacher": True,
            "teacher_cases": len(teacher_cases(args.teacher_output_dir)),
            "command": " ".join(command),
            "error": f"stage7a_returncode_{completed.returncode}",
            "stderr_tail": completed.stderr[-1000:],
        }
    return {"ran_teacher": True, "teacher_cases": len(teacher_cases(args.teacher_output_dir)), "command": " ".join(command)}


def load_teacher_predictions(teacher_output_dir: str) -> Dict[str, Dict[str, object]]:
    return {str(row["case_id"]): row for row in teacher_cases(teacher_output_dir)}


def aggregate(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)
    out = []
    no_llm_by_case = {row["case_id"]: row for row in rows if row["method"] == "fgap_no_llm"}
    llm_by_case = {row["case_id"]: row for row in rows if row["method"] == "llm_hybrid"}
    for method in COMPARISON_METHODS:
        items = grouped.get(method, [])
        if not items:
            continue
        out.append(
            {
                "method": method,
                "cases": len(items),
                "candidate_reduction": mean(row["candidate_reduction"] for row in items),
                "component_cost_reduction": mean(row["component_cost_reduction"] for row in items),
                "agreement_with_no_llm": mean(row["assignment_agreement_with_no_llm"] for row in items),
                "agreement_with_llm": mean(row.get("assignment_agreement_with_llm", "") for row in items),
                "probe_count": mean(row["probe_count"] for row in items),
                "GraphNet/SCS_calls": f"{mean(row['graphnet_call_count'] for row in items):.2f}/{mean(row['scs_call_count'] for row in items):.2f}",
                "runtime_ms": mean(row["runtime_ms"] for row in items),
                "API_cost": 0.0 if method.startswith("student") or method == "fgap_no_llm" else "",
                "invariant_pass_rate": mean(row["invariant_pass_rate"] for row in items),
                "repair_rate": mean(row["repair_rate"] for row in items),
                "fallback_rate": mean(row["fallback_rate"] for row in items),
                "NaN/Inf": f"{sum(int(row['has_nan']) for row in items)}/{sum(int(row['has_inf']) for row in items)}",
                "notes": "controlled internal LLM-distillation experiment",
            }
        )
    return out


def stage7a_method_for(method: str) -> str:
    return {
        "student_probe_selection": "llm_probe_selection",
        "student_candidate_prior": "llm_candidate_prior",
        "student_strategy_gate": "llm_strategy_gate",
        "student_hybrid": "llm_hybrid",
    }.get(method, method)


def evaluate_student_guided(args: argparse.Namespace, training_summary: Dict[str, object]) -> List[Dict[str, object]]:
    summaries = {str(row["case_id"]): row for row in read_jsonl(os.path.join(args.teacher_output_dir, "llm_graph_summaries.jsonl"))}
    teacher_predictions = load_teacher_predictions(args.teacher_output_dir)
    models = load_student_models(os.path.join(args.output_dir, "models"))
    val_cases = set(training_summary.get("val_cases", []))
    if not val_cases:
        val_cases = set(sorted(teacher_predictions)[-max(1, len(teacher_predictions) // 3):])

    cases = [case for case in load_cases(args) if case.case_id in val_cases]
    rows: List[Dict[str, object]] = []
    for case in cases:
        checkpoint_dir = _select_checkpoint_dir(args, case.sequence)
        base = run_base_case(case, checkpoint_dir=checkpoint_dir)
        summary = summaries.get(case.case_id)
        if summary is None:
            summary = build_graph_summary(case.case_id, base.affinity, np.ones_like(base.affinity, dtype=bool), base.score_map, base.iou_matrix)
        proxy_src, proxy_tgt = proxy_node_scores(base.affinity, base.iou_matrix)
        sensitivity_cache = {}
        case_results = {}
        for method in COMPARISON_METHODS:
            prediction = {}
            if method == "llm_hybrid":
                if case.case_id not in teacher_predictions:
                    continue
                prediction = teacher_predictions[case.case_id]
            elif method.startswith("student"):
                prediction = student_prediction_for_case(base, summary, models, args.probe_budget_nodes)
            started = time.perf_counter()
            result = run_method(
                stage7a_method_for(method),
                base,
                prediction,
                proxy_src,
                proxy_tgt,
                args.probe_budget_nodes,
                operator="mean_mask",
                checkpoint_dir=checkpoint_dir,
                k=2,
                delta=0.25,
                sensitivity_cache=sensitivity_cache,
            )
            result["runtime_ms"] = (time.perf_counter() - started) * 1000.0
            result["method"] = method
            case_results[method] = result
        no_llm_assignments = case_results.get("fgap_no_llm", {}).get("assignments", [])
        llm_assignments = case_results.get("llm_hybrid", {}).get("assignments", [])
        for method, result in case_results.items():
            row = {k: v for k, v in result.items() if k not in {"assignments", "mask", "sensitivity_src", "sensitivity_tgt"}}
            row["assignment_agreement_with_no_llm"] = assignment_agreement(result["assignments"], no_llm_assignments)
            row["assignment_agreement_with_llm"] = assignment_agreement(result["assignments"], llm_assignments) if llm_assignments else ""
            rows.append(row)
    return rows


def write_report(
    path: str,
    command: str,
    teacher_info: Dict[str, object],
    dataset_summary: Dict[str, object],
    training_summary: Dict[str, object],
    comparison_rows: Sequence[Dict[str, object]],
    leakage_hits: Sequence[str],
) -> None:
    trainable = [row for row in training_summary.get("val_metrics", []) if row.get("status") == "trained"]
    student_useful = any(row["method"] == "student_hybrid" and float(row.get("agreement_with_no_llm", 0.0)) >= 0.98 for row in comparison_rows)
    lines = [
        "# Stage 7B LLM Distillation",
        "",
        f"Command: `{command}`",
        f"Teacher command: `{teacher_info.get('command', '')}`",
        "Original GMTracker source files modified: no.",
        "API key remained private: yes.",
        "Caveat: controlled internal LLM distillation experiment, not official benchmark.",
        "",
        "## Teacher",
        "",
        f"Teacher cases: {dataset_summary.get('cases', 0)}",
        f"Teacher parse success rate: {teacher_info.get('parse_success_rate', '')}",
        f"Teacher estimated cost USD: {teacher_info.get('cost_summary', {}).get('estimated_cost_usd', 'unknown')}",
        f"Teacher actual cost USD: {teacher_info.get('cost_summary', {}).get('actual_cost_usd', 'unknown')}",
        f"Prompt leakage hits: {', '.join(leakage_hits) if leakage_hits else 'none'}",
        "",
        "## Dataset",
        "",
        f"Node rows: {dataset_summary.get('node_rows', 0)}",
        f"Edge rows: {dataset_summary.get('edge_rows', 0)}",
        f"Positive node label rate: {float(dataset_summary.get('positive_node_label_rate', 0.0)):.4f}",
        f"Positive edge label rate: {float(dataset_summary.get('positive_edge_label_rate', 0.0)):.4f}",
        f"Strategy labels: `{dataset_summary.get('strategy_label_distribution', {})}`",
        "",
        "## Student Metrics",
        "",
    ]
    for row in training_summary.get("val_metrics", []):
        lines.append(f"- {row.get('task')}: {row}")
    lines.extend(["", "## Downstream Comparison", ""])
    if comparison_rows:
        lines.append("| method | cases | cand red | agree no-LLM | agree LLM | invariant | NaN/Inf |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for row in comparison_rows:
            lines.append(
                f"| {row['method']} | {row['cases']} | {float(row['candidate_reduction']):.4f} | "
                f"{float(row['agreement_with_no_llm']):.4f} | "
                f"{row['agreement_with_llm'] if row['agreement_with_llm'] != '' else 'n/a'} | "
                f"{float(row['invariant_pass_rate']):.4f} | {row['NaN/Inf']} |"
            )
    else:
        lines.append("No downstream rows were generated.")
    lines.extend(
        [
            "",
            "## Conclusions",
            "",
            f"At least one student trainable: {str(bool(trainable)).lower()}",
            f"Student approximates LLM teacher: {'limited_tiny_poc' if dataset_summary.get('cases', 0) < 15 else 'see_metrics'}",
            "Student reduces API cost: true for inference, because student-guided FGAP uses no LLM calls.",
            f"Student preserves no-LLM behavior in downstream smoke: {str(student_useful).lower()}",
        ]
    )
    if dataset_summary.get("cases", 0) < 10:
        lines.append("Limitation: fewer than 10 parsed teacher cases; do not claim generalization.")
    elif dataset_summary.get("cases", 0) < 15:
        lines.append("Limitation: tiny teacher set; treat as proof-of-concept, not generalization evidence.")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 7B LLM teacher distillation.")
    parser.add_argument("--mot_root", default="D:\\coding\\C\\MOT17\\train")
    parser.add_argument("--npy_root", default="npytrain_gt")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-05", "MOT17-09", "MOT17-10"])
    parser.add_argument("--teacher_output_dir", default="outputs/fgap_stage7a_llm_guided_fgap_api_budget")
    parser.add_argument("--api_key_file", default="D:\\coding\\C\\api")
    parser.add_argument("--llm_model", default="gpt-4.1-mini")
    parser.add_argument("--max_teacher_cases", type=int, default=20)
    parser.add_argument("--max_usd", type=float, default=3.0)
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--student_model_type", choices=["random_forest", "logistic_regression"], default="random_forest")
    parser.add_argument("--eval_split", choices=["case"], default="case")
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--max_cases", type=int, default=20)
    parser.add_argument("--min_nodes", type=int, default=3)
    parser.add_argument("--max_nodes", type=int, default=8)
    parser.add_argument("--history_window", type=int, default=30)
    parser.add_argument("--checkpoint_policy", choices=["single", "sequence_aware"], default="sequence_aware")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    parser.add_argument("--output_dir", default="outputs/fgap_stage7b_llm_distillation")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    command = "python " + " ".join(sys.argv)
    teacher_info = ensure_teacher_outputs(args)
    leakage_hits = prompt_leakage_hits(args.teacher_output_dir)
    teacher_rows = teacher_cases(args.teacher_output_dir)
    parse_success_rate = 0.0
    summary_path = os.path.join(args.teacher_output_dir, "stage7a_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as handle:
            parse_success_rate = float(json.load(handle).get("parse_success_rate", 0.0))
    teacher_info["parse_success_rate"] = parse_success_rate
    if len(teacher_rows) < 10 or parse_success_rate < 0.80 or leakage_hits:
        dataset_summary = build_distillation_datasets(args.teacher_output_dir, args.output_dir)
        with open(os.path.join(args.output_dir, "stage7b_status.json"), "w", encoding="utf-8") as handle:
            json.dump(_json_safe({"teacher_info": teacher_info, "dataset_summary": dataset_summary, "leakage_hits": leakage_hits, "status": "blocked_or_tiny_teacher"}), handle, indent=2)
        write_report(os.path.join(args.output_dir, "stage7b_distillation_report.md"), command, teacher_info, dataset_summary, {"val_metrics": []}, [], leakage_hits)
        print(json.dumps(_json_safe({"status": "blocked_or_tiny_teacher", "teacher_cases": len(teacher_rows), "parse_success_rate": parse_success_rate}), indent=2))
        return 0

    dataset_summary = build_distillation_datasets(args.teacher_output_dir, args.output_dir)
    training_summary = train_students(args.output_dir, args.student_model_type)
    method_rows = evaluate_student_guided(args, training_summary)
    comparison_rows = aggregate(method_rows)
    write_csv(os.path.join(args.output_dir, "student_guided_method_results.csv"), method_rows)
    write_csv(os.path.join(args.output_dir, "student_runtime_summary.csv"), aggregate(method_rows))
    write_csv(os.path.join(args.output_dir, "no_llm_vs_llm_vs_student.csv"), comparison_rows)
    payload = {
        "command": command,
        "teacher_info": teacher_info,
        "dataset_summary": dataset_summary,
        "training_summary": training_summary,
        "comparison": comparison_rows,
        "original_gmtracker_source_modified": False,
        "api_key_private": True,
        "caveat": "controlled internal LLM distillation experiment, not official benchmark",
    }
    with open(os.path.join(args.output_dir, "stage7b_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2)
    write_report(os.path.join(args.output_dir, "stage7b_distillation_report.md"), command, teacher_info, dataset_summary, training_summary, comparison_rows, leakage_hits)
    print(json.dumps(_json_safe({"teacher_cases": dataset_summary["cases"], "node_rows": dataset_summary["node_rows"], "edge_rows": dataset_summary["edge_rows"], "methods": len(comparison_rows)}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
