import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage2.mot_pairwise_dataset import build_pairwise_cases_from_npy
from experiments.fgap_stage2.run_stage2a_pairwise import (
    _select_checkpoint_dir,
    _json_safe,
)
from experiments.fgap_stage2.sequence_dryrun_dataset import find_gt_npy
from experiments.fgap_stage7.llm_graph_summary import build_graph_summary, compact_summary_for_prompt
from experiments.fgap_stage7.llm_guided_fgap import (
    METHODS,
    assignment_agreement,
    proxy_node_scores,
    run_base_case,
    run_method,
    select_proxy_nodes,
    topk_mask,
)
from experiments.fgap_stage7.llm_teacher import (
    JSON_OUTPUT_SCHEMA,
    PREDICTION_SCHEMA,
    build_prompt,
    call_teacher,
    validate_prediction,
)

MODEL_PRICE_DEFAULTS = {
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}

METHOD_RESULT_COLUMNS = [
    "method",
    "branch",
    "teacher_status",
    "cases",
    "candidate_reduction",
    "delta_candidate_reduction_vs_frozen",
    "component_cost_reduction",
    "delta_component_cost_reduction_vs_frozen",
    "assignment_agreement_with_frozen_baseline",
    "probe_count",
    "delta_probe_count_vs_frozen",
    "graphnet_call_count",
    "scs_call_count",
    "runtime_ms",
    "fallback_rate",
    "invariant_pass_rate",
    "repair_rate",
    "NaN_count",
    "Inf_count",
    "MOTA",
    "IDF1",
    "switches",
    "metric_note",
]

COST_COLUMNS = [
    "case_id",
    "request_sent",
    "status",
    "requested_model",
    "response_model",
    "model_fallback_used",
    "prompt_chars",
    "estimated_input_tokens",
    "estimated_output_tokens",
    "estimated_cost_usd",
    "actual_prompt_tokens",
    "actual_completion_tokens",
    "actual_total_tokens",
    "actual_cost_usd",
    "cumulative_estimated_cost_usd",
    "cumulative_actual_or_estimated_cost_usd",
]


def write_csv(path: str, rows: Sequence[Dict[str, object]], columns: Optional[Sequence[str]] = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if columns is None:
        columns = sorted({key for row in rows for key in row.keys()}) if rows else ["status"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_jsonl(handle, row: Dict[str, object]) -> None:
    handle.write(json.dumps(_json_safe(row), sort_keys=True) + "\n")


def mean(values: Iterable[float]) -> float:
    vals = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(vals)) if vals else 0.0


def model_prices(args: argparse.Namespace, model: str) -> Dict[str, float]:
    if model.startswith("gpt-4.1-mini"):
        return {"input": float(args.price_41mini_input_per_m), "output": float(args.price_41mini_output_per_m)}
    if model.startswith("gpt-4o-mini"):
        return {"input": float(args.price_4omini_input_per_m), "output": float(args.price_4omini_output_per_m)}
    return MODEL_PRICE_DEFAULTS.get(model, MODEL_PRICE_DEFAULTS["gpt-4.1-mini"])


def estimate_request_cost(args: argparse.Namespace, prompt_chars: int, model: str) -> Dict[str, float]:
    input_tokens = float(prompt_chars) / 4.0
    output_tokens = float(args.max_output_tokens)
    prices = model_prices(args, model)
    cost = input_tokens / 1_000_000.0 * prices["input"] + output_tokens / 1_000_000.0 * prices["output"]
    return {
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
        "estimated_cost_usd": cost,
    }


def actual_cost_from_usage(args: argparse.Namespace, usage: Dict[str, object], model: str) -> Dict[str, object]:
    prompt_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    completion_tokens = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
    total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
    prices = model_prices(args, model)
    actual = prompt_tokens / 1_000_000.0 * prices["input"] + completion_tokens / 1_000_000.0 * prices["output"]
    return {
        "actual_prompt_tokens": prompt_tokens if prompt_tokens else "",
        "actual_completion_tokens": completion_tokens if completion_tokens else "",
        "actual_total_tokens": total_tokens if total_tokens else "",
        "actual_cost_usd": actual if prompt_tokens or completion_tokens else "",
    }


def fit_prompt_summary(prompt_summary: Dict[str, object], probe_budget_nodes: int, max_prompt_chars: int) -> Dict[str, object]:
    summary = dict(prompt_summary)
    nodes = list(summary.get("per_node_summary", []))
    prompt = build_prompt(summary, probe_budget_nodes)
    if len(prompt["system"]) + len(prompt["user"]) <= int(max_prompt_chars):
        return summary
    ranked = sorted(
        nodes,
        key=lambda row: (
            bool(row.get("low_margin_flag", False)) or bool(row.get("motion_risk_flag", False)),
            -float(row.get("margin", 0.0)),
            int(row.get("degree_in_candidate_graph", 0)),
        ),
        reverse=True,
    )
    for keep in range(len(ranked), 1, -1):
        candidate = dict(summary)
        candidate["per_node_summary"] = ranked[:keep]
        prompt = build_prompt(candidate, probe_budget_nodes)
        if len(prompt["system"]) + len(prompt["user"]) <= int(max_prompt_chars):
            candidate["summary_truncated_for_prompt"] = True
            candidate["per_node_summary_count_before_truncation"] = len(nodes)
            return candidate
    summary["per_node_summary"] = ranked[:1]
    summary["summary_truncated_for_prompt"] = True
    summary["per_node_summary_count_before_truncation"] = len(nodes)
    return summary


def load_cases(args: argparse.Namespace) -> List[object]:
    groups = []
    for seq_idx, sequence in enumerate(args.sequences):
        path = find_gt_npy(args.npy_root, sequence)
        if path is None:
            continue
        cases, _ = build_pairwise_cases_from_npy(
            path,
            max_cases=int(args.max_frames),
            min_nodes=args.min_nodes,
            max_nodes=args.max_nodes,
            history_window=args.history_window,
            seed=seq_idx,
        )
        groups.append(cases)
    out = []
    limit = int(args.max_cases)
    for idx in range(max((len(group) for group in groups), default=0)):
        for group in groups:
            if idx < len(group) and len(out) < limit:
                out.append(group[idx])
        if len(out) >= limit:
            break
    return out


def selected_proxy_average(src_nodes: Sequence[int], tgt_nodes: Sequence[int], src_scores: np.ndarray, tgt_scores: np.ndarray) -> float:
    values = []
    values.extend(float(src_scores[int(idx)]) for idx in src_nodes if 0 <= int(idx) < len(src_scores))
    values.extend(float(tgt_scores[int(idx)]) for idx in tgt_nodes if 0 <= int(idx) < len(tgt_scores))
    return mean(values)


def topk_overlap(src_nodes: Sequence[int], tgt_nodes: Sequence[int], src_scores: np.ndarray, tgt_scores: np.ndarray, budget: int) -> float:
    proxy_src, proxy_tgt = select_proxy_nodes(src_scores, tgt_scores, budget)
    selected = {("src", int(idx)) for idx in src_nodes} | {("tgt", int(idx)) for idx in tgt_nodes}
    proxy = {("src", int(idx)) for idx in proxy_src} | {("tgt", int(idx)) for idx in proxy_tgt}
    return float(len(selected & proxy) / max(1, min(int(budget), len(proxy))))


def aggregate_method_rows(case_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped = defaultdict(list)
    for row in case_rows:
        grouped[row["method"]].append(row)
    out = []
    for method in METHODS:
        rows = grouped.get(method, [])
        if not rows:
            continue
        out.append(
            {
                "method": method,
                "branch": rows[0].get("branch", ""),
                "teacher_status": rows[0].get("teacher_status", ""),
                "cases": len(rows),
                "candidate_reduction": mean(row["candidate_reduction"] for row in rows),
                "component_cost_reduction": mean(row["component_cost_reduction"] for row in rows),
                "assignment_agreement_with_no_llm": mean(row["assignment_agreement_with_no_llm"] for row in rows),
                "assignment_agreement_with_frozen_baseline": mean(row["assignment_agreement_with_no_llm"] for row in rows),
                "probe_count": mean(row["probe_count"] for row in rows),
                "graphnet_call_count": mean(row["graphnet_call_count"] for row in rows),
                "scs_call_count": mean(row["scs_call_count"] for row in rows),
                "runtime_ms": mean(row["runtime_ms"] for row in rows),
                "fallback_rate": mean(row["fallback_rate"] for row in rows),
                "invariant_pass_rate": mean(row["invariant_pass_rate"] for row in rows),
                "repair_rate": mean(row["repair_rate"] for row in rows),
                "NaN_count": int(sum(bool(row["has_nan"]) for row in rows)),
                "Inf_count": int(sum(bool(row["has_inf"]) for row in rows)),
                "MOTA": "",
                "IDF1": "",
                "switches": "",
                "metric_note": "pairwise controlled run; MOT metric evaluator not invoked",
            }
        )
    baseline = next((row for row in out if row["method"] == "fgap_no_llm"), None)
    if baseline:
        for row in out:
            row["delta_candidate_reduction_vs_frozen"] = float(row["candidate_reduction"]) - float(baseline["candidate_reduction"])
            row["delta_component_cost_reduction_vs_frozen"] = float(row["component_cost_reduction"]) - float(baseline["component_cost_reduction"])
            row["delta_probe_count_vs_frozen"] = float(row["probe_count"]) - float(baseline["probe_count"])
    return out


def add_not_run_llm_rows(
    method_rows: List[Dict[str, object]],
    requested_methods: Sequence[str],
    graph_count: int,
    status: str,
) -> List[Dict[str, object]]:
    existing = {row["method"] for row in method_rows}
    baseline = next((row for row in method_rows if row["method"] == "fgap_no_llm"), None)
    out = list(method_rows)
    for method in requested_methods:
        if method == "fgap_no_llm" or method in existing or method not in METHODS:
            continue
        out.append(
            {
                "method": method,
                "branch": "llm_guided",
                "teacher_status": status,
                "cases": int(graph_count),
                "candidate_reduction": "",
                "delta_candidate_reduction_vs_frozen": "",
                "component_cost_reduction": "",
                "delta_component_cost_reduction_vs_frozen": "",
                "assignment_agreement_with_frozen_baseline": "",
                "probe_count": "",
                "delta_probe_count_vs_frozen": "",
                "graphnet_call_count": "",
                "scs_call_count": "",
                "runtime_ms": "",
                "fallback_rate": "",
                "invariant_pass_rate": "",
                "repair_rate": "",
                "NaN_count": "",
                "Inf_count": "",
                "MOTA": "",
                "IDF1": "",
                "switches": "",
                "metric_note": "not_run_no_llm_predictions",
            }
        )
    if baseline:
        for row in out:
            if row["method"] == "fgap_no_llm":
                continue
            row.setdefault("delta_candidate_reduction_vs_frozen", "")
            row.setdefault("delta_component_cost_reduction_vs_frozen", "")
            row.setdefault("delta_probe_count_vs_frozen", "")
    return out


def runtime_summary_rows(case_rows: Sequence[Dict[str, object]], llm_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    rows = aggregate_method_rows(case_rows)
    total_llm_ms = mean(row.get("llm_elapsed_ms", 0.0) for row in llm_rows)
    for row in rows:
        row["mean_llm_elapsed_ms"] = total_llm_ms
    return rows


def cost_summary(cost_rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    sent = [row for row in cost_rows if bool(row.get("request_sent", False))]
    completed = [row for row in sent if row.get("status") in {"ok", "validated_with_repairs"}]
    estimated = sum(float(row.get("estimated_cost_usd") or 0.0) for row in sent)
    actual_values = [row.get("actual_cost_usd") for row in sent if row.get("actual_cost_usd") not in {"", None}]
    actual = sum(float(value) for value in actual_values) if actual_values else ""
    return {
        "api_cases_attempted": len(sent),
        "api_cases_completed": len(completed),
        "estimated_input_tokens": sum(float(row.get("estimated_input_tokens") or 0.0) for row in sent),
        "estimated_output_tokens": sum(float(row.get("estimated_output_tokens") or 0.0) for row in sent),
        "estimated_cost_usd": estimated,
        "actual_prompt_tokens": sum(int(row.get("actual_prompt_tokens") or 0) for row in sent),
        "actual_completion_tokens": sum(int(row.get("actual_completion_tokens") or 0) for row in sent),
        "actual_total_tokens": sum(int(row.get("actual_total_tokens") or 0) for row in sent),
        "actual_cost_usd": actual,
        "models_used": sorted({str(row.get("response_model") or row.get("requested_model")) for row in sent if row.get("requested_model")}),
    }


def write_report(
    path: str,
    command: str,
    args: argparse.Namespace,
    graph_count: int,
    parse_success_rate: float,
    method_rows: Sequence[Dict[str, object]],
    dry_status: str,
    api_status: str,
    cost_info: Dict[str, object],
) -> None:
    def fmt(value: object, digits: int = 4, signed: bool = False) -> str:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value) if value not in {None, ""} else "not_run"
        pattern = f"{{:{'+' if signed else ''}.{digits}f}}"
        return pattern.format(number)

    def fmt_nan_inf(row: Dict[str, object]) -> str:
        nan_value = row.get("NaN_count", "")
        inf_value = row.get("Inf_count", "")
        if nan_value == "" and inf_value == "":
            return "not_run"
        return f"{nan_value}/{inf_value}"

    by_method = {row["method"]: row for row in method_rows}
    no_llm = by_method.get("fgap_no_llm", {})
    hybrid = by_method.get("llm_hybrid", {})
    improves = False
    reduces_probe = False
    regressions = False
    live_llm_evaluated = args.llm_mode != "dry_run" and parse_success_rate > 0.0 and bool(hybrid)
    if live_llm_evaluated and no_llm and hybrid:
        improves = float(hybrid.get("assignment_agreement_with_no_llm", 0.0)) >= 0.98 and float(
            hybrid.get("candidate_reduction", 0.0)
        ) >= float(no_llm.get("candidate_reduction", 0.0))
        reduces_probe = float(hybrid.get("probe_count", 0.0)) < float(no_llm.get("probe_count", 0.0))
        regressions = float(hybrid.get("invariant_pass_rate", 0.0)) < float(no_llm.get("invariant_pass_rate", 0.0))
    improves_text = str(improves).lower() if live_llm_evaluated else "not_evaluated_no_live_llm"
    reduces_probe_text = str(reduces_probe).lower() if live_llm_evaluated else "not_evaluated_no_live_llm"
    regressions_text = str(regressions).lower() if live_llm_evaluated else "not_evaluated_no_live_llm"

    lines = [
        "# Stage 7A LLM-Guided FGAP Prior",
        "",
        f"Command: `{command}`",
        "Original GMTracker source files modified: no.",
        f"LLM mode used: `{args.llm_mode}`.",
        f"Cases: {graph_count}.",
        f"Graph summaries: {graph_count}.",
        f"Prompts: {graph_count}.",
        f"Parse success rate: {parse_success_rate:.4f}.",
        f"Dry mode status: {dry_status}.",
        f"API/local LLM status: {api_status}.",
        f"Model requested: `{args.llm_model}`.",
        f"Models used: `{', '.join(cost_info.get('models_used', [])) or 'none'}`.",
        f"API cases attempted: {cost_info.get('api_cases_attempted', 0)}.",
        f"API cases completed: {cost_info.get('api_cases_completed', 0)}.",
        f"Estimated tokens: input={float(cost_info.get('estimated_input_tokens', 0.0)):.0f}, output={float(cost_info.get('estimated_output_tokens', 0.0)):.0f}.",
        f"Actual tokens: input={int(cost_info.get('actual_prompt_tokens', 0))}, output={int(cost_info.get('actual_completion_tokens', 0))}, total={int(cost_info.get('actual_total_tokens', 0))}.",
        f"Estimated cost USD: {float(cost_info.get('estimated_cost_usd', 0.0)):.6f}.",
        f"Actual cost USD: {cost_info.get('actual_cost_usd') if cost_info.get('actual_cost_usd') != '' else 'unavailable'}.",
        "",
        "Caveat: controlled internal LLM-guided experiment, not official benchmark.",
        "",
        "## Frozen Baseline Comparison",
        "",
        "Frozen baseline: `fgap_no_llm` = adaptive_k_affinity_motion_union without LLM guidance.",
        "",
    ]
    if method_rows:
        lines.extend(
            [
                "| method | branch | cases | cand red | d cand | cost red | agree frozen | probes | calls | fallback | invariant | repair | NaN/Inf |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for row in method_rows:
            lines.append(
                f"| {row['method']} | {row.get('branch', '')} | {row['cases']} | "
                f"{fmt(row['candidate_reduction'])} | "
                f"{fmt(row.get('delta_candidate_reduction_vs_frozen', 0.0), signed=True)} | "
                f"{fmt(row['component_cost_reduction'])} | "
                f"{fmt(row['assignment_agreement_with_frozen_baseline'])} | "
                f"{fmt(row['probe_count'], digits=2)} | {fmt(row['graphnet_call_count'], digits=2)} | "
                f"{fmt(row['fallback_rate'])} | {fmt(row['invariant_pass_rate'])} | "
                f"{fmt(row['repair_rate'])} | {fmt_nan_inf(row)} |"
            )
    else:
        lines.append("No numerical method comparison was run because no live LLM predictions were available.")
    lines.extend(
        [
            "",
            "## Conclusions",
            "",
            f"LLM improves over no-LLM FGAP: {improves_text}.",
            f"LLM reduces probe cost: {reduces_probe_text}.",
            f"LLM causes regressions: {regressions_text}.",
        ]
    )
    if args.llm_mode == "dry_run" or parse_success_rate == 0.0:
        lines.append("Stage 7A infrastructure is ready, but numerical LLM-guided comparison was not run without a live parsed LLM branch.")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 7A LLM-guided FGAP prior experiment.")
    parser.add_argument("--mot_root", default="D:\\coding\\C\\MOT17\\train")
    parser.add_argument("--npy_root", default="npytrain_gt")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-05", "MOT17-09", "MOT17-10"])
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--max_cases", type=int, default=30)
    parser.add_argument("--min_nodes", type=int, default=3)
    parser.add_argument("--max_nodes", type=int, default=8)
    parser.add_argument("--history_window", type=int, default=30)
    parser.add_argument("--llm_mode", choices=["dry_run", "api", "local"], default="dry_run")
    parser.add_argument("--llm_model", default="gpt-4.1-mini")
    parser.add_argument("--api_key_file", default=None)
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--smoke_max_cases", type=int, default=3)
    parser.add_argument("--max_usd", type=float, default=3.0)
    parser.add_argument("--max_output_tokens", type=int, default=500)
    parser.add_argument("--max_prompt_chars", type=int, default=6000)
    parser.add_argument("--stop_on_budget", type=str, default="true")
    parser.add_argument("--price_41mini_input_per_m", type=float, default=0.40)
    parser.add_argument("--price_41mini_output_per_m", type=float, default=1.60)
    parser.add_argument("--price_4omini_input_per_m", type=float, default=0.15)
    parser.add_argument("--price_4omini_output_per_m", type=float, default=0.60)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--output_dir", default="outputs/fgap_stage7a_llm_guided_fgap")
    parser.add_argument("--checkpoint_policy", choices=["single", "sequence_aware"], default="sequence_aware")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    parser.add_argument("--operator", default="mean_mask")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--delta", type=float, default=0.25)
    parser.add_argument("--reid_thr", type=float, default=-1.1)
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    command = "python " + " ".join(sys.argv)
    cases = load_cases(args)

    summary_path = os.path.join(args.output_dir, "llm_graph_summaries.jsonl")
    prompts_path = os.path.join(args.output_dir, "llm_prompts.jsonl")
    schema_path = os.path.join(args.output_dir, "llm_schema.json")
    raw_path = os.path.join(args.output_dir, "llm_raw_responses.jsonl")
    parsed_path = os.path.join(args.output_dir, "llm_parsed_predictions.jsonl")
    with open(schema_path, "w", encoding="utf-8") as schema_handle:
        json.dump(_json_safe(JSON_OUTPUT_SCHEMA), schema_handle, indent=2)

    method_case_rows: List[Dict[str, object]] = []
    probe_diag_rows: List[Dict[str, object]] = []
    parse_error_rows: List[Dict[str, object]] = []
    llm_runtime_rows: List[Dict[str, object]] = []
    cost_rows: List[Dict[str, object]] = []
    cumulative_estimated_cost = 0.0
    cumulative_actual_or_estimated_cost = 0.0
    parse_success = 0
    dry_status = ""
    api_status = ""

    with open(summary_path, "w", encoding="utf-8") as summary_handle, open(
        prompts_path, "w", encoding="utf-8"
    ) as prompt_handle, open(raw_path, "w", encoding="utf-8") as raw_handle, open(
        parsed_path, "w", encoding="utf-8"
    ) as parsed_handle:
        for case in cases:
            checkpoint_dir = _select_checkpoint_dir(args, case.sequence)
            base = run_base_case(case, checkpoint_dir=checkpoint_dir, reid_thr=args.reid_thr)
            initial_mask = topk_mask(base.affinity, args.k)
            summary = build_graph_summary(
                case_id=base.case_id,
                affinity=base.affinity,
                candidate_mask=initial_mask,
                score_map=base.score_map,
                iou_matrix=base.iou_matrix,
            )
            append_jsonl(summary_handle, summary)
            prompt_summary = fit_prompt_summary(compact_summary_for_prompt(summary), args.probe_budget_nodes, args.max_prompt_chars)
            prompt = build_prompt(prompt_summary, args.probe_budget_nodes)
            append_jsonl(prompt_handle, {"case_id": base.case_id, "schema": PREDICTION_SCHEMA, "prompt": prompt})

            prompt_chars = len(prompt["system"]) + len(prompt["user"])
            estimate = estimate_request_cost(args, prompt_chars, args.llm_model)
            request_sent = False
            budget_stop = (
                args.llm_mode in {"api", "local"}
                and str(args.stop_on_budget).lower() in {"1", "true", "yes"}
                and cumulative_estimated_cost + float(estimate["estimated_cost_usd"]) > float(args.max_usd)
            )
            llm_started = time.perf_counter()
            if budget_stop:
                prediction, raw_meta, errors = None, {"status": "budget_guard_stop", "model": args.llm_model}, []
            else:
                request_sent = args.llm_mode in {"api", "local"}
                prediction, raw_meta, errors = call_teacher(
                    prompt_summary,
                    prompt,
                    llm_mode=args.llm_mode,
                    llm_model=args.llm_model,
                    probe_budget_nodes=args.probe_budget_nodes,
                    api_key_file=args.api_key_file,
                    max_output_tokens=args.max_output_tokens,
                )
            llm_elapsed = (time.perf_counter() - llm_started) * 1000.0
            if args.llm_mode == "dry_run":
                dry_status = "llm_dry_run_no_predictions"
            elif raw_meta.get("status") in {"missing_api_key", "missing_local_endpoint"}:
                api_status = str(raw_meta.get("status"))
            elif raw_meta.get("status"):
                api_status = str(raw_meta.get("status"))

            teacher_status = str(raw_meta.get("status", ""))
            run_llm_methods = False
            if prediction is not None:
                prediction, validation_errors = validate_prediction(prediction, prompt_summary, args.probe_budget_nodes)
                errors = list(errors) + validation_errors
                parse_success += int(bool(prediction.get("llm_prediction_available", False)))
                run_llm_methods = bool(prediction.get("llm_prediction_available", False))
            else:
                prediction = {
                    "case_id": base.case_id,
                    "teacher_status": teacher_status,
                    "llm_prediction_available": False,
                    "skip_reason": "no_live_llm_prediction",
                    "expected_json_schema": PREDICTION_SCHEMA,
                }
            raw_record = {"case_id": base.case_id, **raw_meta, "llm_elapsed_ms": llm_elapsed}
            append_jsonl(raw_handle, raw_record)
            append_jsonl(parsed_handle, prediction)
            usage = raw_meta.get("usage", {}) if isinstance(raw_meta.get("usage", {}), dict) else {}
            response_model = str(raw_meta.get("response_model") or raw_meta.get("requested_model") or args.llm_model)
            request_sent = bool(
                request_sent
                and raw_meta.get("status") not in {"missing_api_key", "missing_local_endpoint", "budget_guard_stop"}
            )
            actual = actual_cost_from_usage(args, usage, response_model)
            request_estimated_cost = float(estimate["estimated_cost_usd"]) if request_sent else 0.0
            request_actual_or_estimated_cost = (
                float(actual["actual_cost_usd"]) if actual["actual_cost_usd"] != "" else request_estimated_cost
            )
            cumulative_estimated_cost += request_estimated_cost
            cumulative_actual_or_estimated_cost += request_actual_or_estimated_cost
            cost_rows.append(
                {
                    "case_id": base.case_id,
                    "request_sent": bool(request_sent),
                    "status": raw_meta.get("status", ""),
                    "requested_model": raw_meta.get("requested_model", args.llm_model),
                    "response_model": response_model if request_sent else "",
                    "model_fallback_used": bool(raw_meta.get("model_fallback_used", False)),
                    "prompt_chars": int(prompt_chars),
                    "estimated_input_tokens": float(estimate["estimated_input_tokens"]) if request_sent else "",
                    "estimated_output_tokens": float(estimate["estimated_output_tokens"]) if request_sent else "",
                    "estimated_cost_usd": request_estimated_cost if request_sent else "",
                    **actual,
                    "cumulative_estimated_cost_usd": cumulative_estimated_cost,
                    "cumulative_actual_or_estimated_cost_usd": cumulative_actual_or_estimated_cost,
                }
            )
            if errors:
                for error in errors:
                    parse_error_rows.append({"case_id": base.case_id, "status": raw_meta.get("status", ""), "error": error})
            llm_runtime_rows.append({"case_id": base.case_id, "llm_elapsed_ms": llm_elapsed, "llm_status": raw_meta.get("status", "")})

            proxy_src, proxy_tgt = proxy_node_scores(base.affinity, base.iou_matrix, initial_mask)
            case_results = {}
            sensitivity_cache = {}
            methods_to_run = ["fgap_no_llm"] + [method for method in args.methods if method != "fgap_no_llm"] if run_llm_methods else ["fgap_no_llm"]
            for method in methods_to_run:
                if method not in METHODS:
                    continue
                started = time.perf_counter()
                result = run_method(
                    method,
                    base,
                    prediction,
                    proxy_src,
                    proxy_tgt,
                    probe_budget_nodes=args.probe_budget_nodes,
                    operator=args.operator,
                    checkpoint_dir=checkpoint_dir,
                    k=args.k,
                    delta=args.delta,
                    sensitivity_cache=sensitivity_cache,
                )
                result["runtime_ms"] = (time.perf_counter() - started) * 1000.0
                result["branch"] = "frozen_non_llm_fgap" if method == "fgap_no_llm" else "llm_guided"
                result["teacher_status"] = prediction.get("teacher_status", "")
                result["llm_prediction_available"] = bool(run_llm_methods)
                case_results[method] = result

            no_llm_assignments = case_results.get("fgap_no_llm", {}).get("assignments", [])
            for method, result in case_results.items():
                row = {
                    key: value
                    for key, value in result.items()
                    if key not in {"assignments", "mask", "sensitivity_src", "sensitivity_tgt"}
                }
                row["assignment_agreement_with_no_llm"] = assignment_agreement(result["assignments"], no_llm_assignments)
                method_case_rows.append(row)

            if run_llm_methods:
                llm_src = prediction.get("probe_nodes_src", [])
                llm_tgt = prediction.get("probe_nodes_tgt", [])
                proxy_sel_src, proxy_sel_tgt = select_proxy_nodes(proxy_src, proxy_tgt, args.probe_budget_nodes)
                probe_diag_rows.append(
                    {
                        "case_id": base.case_id,
                        "sequence": base.sequence,
                        "frame": base.frame,
                        "ranking_source": "proxy_no_gt",
                        "topk_overlap": topk_overlap(llm_src, llm_tgt, proxy_src, proxy_tgt, args.probe_budget_nodes),
                        "average_sensitivity_score_llm_selected": selected_proxy_average(llm_src, llm_tgt, proxy_src, proxy_tgt),
                        "average_sensitivity_score_proxy_selected": selected_proxy_average(proxy_sel_src, proxy_sel_tgt, proxy_src, proxy_tgt),
                        "llm_selects_higher_risk_than_proxy": selected_proxy_average(llm_src, llm_tgt, proxy_src, proxy_tgt)
                        > selected_proxy_average(proxy_sel_src, proxy_sel_tgt, proxy_src, proxy_tgt),
                        "llm_prediction_available": True,
                        "teacher_status": prediction.get("teacher_status", ""),
                    }
                )
            else:
                probe_diag_rows.append(
                    {
                        "case_id": base.case_id,
                        "sequence": base.sequence,
                        "frame": base.frame,
                        "ranking_source": "not_run_no_llm_predictions",
                        "topk_overlap": "",
                        "average_sensitivity_score_llm_selected": "",
                        "average_sensitivity_score_proxy_selected": "",
                        "llm_selects_higher_risk_than_proxy": "",
                        "llm_prediction_available": False,
                        "teacher_status": prediction.get("teacher_status", ""),
                    }
                )
            if raw_meta.get("status") in {"budget_guard_stop", "missing_api_key", "missing_local_endpoint"}:
                break

    method_rows = aggregate_method_rows(method_case_rows)
    parse_success_rate = float(parse_success / max(1, len(cases))) if args.llm_mode != "dry_run" else 0.0
    if args.llm_mode == "dry_run" or parse_success_rate == 0.0:
        method_rows = add_not_run_llm_rows(
            method_rows,
            args.methods,
            len(cases),
            "not_run_no_llm_predictions",
        )
    write_csv(os.path.join(args.output_dir, "llm_method_case_results.csv"), method_case_rows)
    write_csv(os.path.join(args.output_dir, "llm_method_results.csv"), method_rows, columns=METHOD_RESULT_COLUMNS)
    write_csv(os.path.join(args.output_dir, "llm_probe_diagnostics.csv"), probe_diag_rows)
    write_csv(os.path.join(args.output_dir, "llm_runtime_summary.csv"), runtime_summary_rows(method_case_rows, llm_runtime_rows))
    write_csv(os.path.join(args.output_dir, "llm_cost_usage.csv"), cost_rows, columns=COST_COLUMNS)
    cost_info = cost_summary(cost_rows)
    write_csv(
        os.path.join(args.output_dir, "llm_parse_errors.csv"),
        parse_error_rows,
        columns=["case_id", "status", "error"],
    )
    with open(os.path.join(args.output_dir, "stage7a_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(
                {
                    "command": command,
                    "llm_mode": args.llm_mode,
                    "cases": len(cases),
                    "parse_success_rate": parse_success_rate,
                    "numerical_llm_comparison_run": bool(method_rows and parse_success_rate > 0.0),
                    "cost_summary": cost_info,
                    "method_results": method_rows,
                    "dry_status": dry_status,
                    "api_status": api_status,
                    "original_gmtracker_source_modified": False,
                    "caveat": "controlled internal LLM-guided experiment, not official benchmark",
                }
            ),
            handle,
            indent=2,
        )
    report_name = "stage7a_llm_api_budget_report.md" if args.llm_mode in {"api", "local"} else "stage7a_llm_guided_report.md"
    write_report(
        os.path.join(args.output_dir, report_name),
        command,
        args,
        graph_count=len(cases),
        parse_success_rate=parse_success_rate,
        method_rows=method_rows,
        dry_status=dry_status or "not_dry_run",
        api_status=api_status or "not_run",
        cost_info=cost_info,
    )
    print(json.dumps(_json_safe({"cases": len(cases), "parse_success_rate": parse_success_rate, "methods": len(method_rows)}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
