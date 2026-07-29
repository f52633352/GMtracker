import argparse
import json
import os
import sys
from typing import Dict, Iterable, List, Optional, Sequence

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage2.run_stage2a_pairwise import (
    MOVING_SEQUENCES,
    STATIC_SEQUENCES,
    _default_moving_checkpoint,
    _default_static_checkpoint,
)
from experiments.fgap_stage3.budgeted_sensitivity_validation import (
    aggregate_budget_rows,
    mean,
    paired_validation_for_sequence,
    run_budgeted_metric,
    select_budget,
)
from experiments.fgap_stage3.runtime_profiler import ProfileState, ensure_dir, graphnet_profile_context, write_csv, write_json, write_text


PAIRED_COLUMNS = [
    "sequence", "frame", "budget", "n_tracks", "n_detections", "spearman_sensitivity", "pearson_sensitivity",
    "top10_sensitivity_overlap", "top25_sensitivity_overlap", "mean_abs_sensitivity_diff", "candidate_jaccard",
    "candidate_gt_retention_exact", "candidate_gt_retention_budgeted", "candidate_reduction_exact",
    "candidate_reduction_budgeted", "candidate_reduction_delta", "component_count_delta",
    "component_cost_reduction_delta", "assignment_agreement", "assignment_changed_frac", "method_accuracy_exact",
    "method_accuracy_budgeted", "accuracy_delta_budgeted_minus_exact", "exact_frame_runtime_ms",
    "budgeted_frame_runtime_ms", "speedup_ratio", "exact_graphnet_calls", "budgeted_graphnet_calls",
    "exact_scs_calls", "budgeted_scs_calls", "exact_probe_runs", "budgeted_probe_runs", "invariant_pass",
    "strict_assignment_subset", "repair_rate", "has_nan", "has_inf",
]

SUMMARY_COLUMNS = [
    "sequence", "budget", "frames", "mean_spearman_sensitivity", "mean_top25_overlap", "mean_candidate_jaccard",
    "mean_assignment_agreement", "mean_accuracy_delta_vs_exact", "mean_candidate_reduction_delta",
    "mean_runtime_speedup", "invariant_pass_rate", "repair_rate", "NaN_count", "Inf_count", "recommendation",
]


def _select_checkpoint(args: argparse.Namespace, sequence: str) -> str:
    if args.checkpoint_policy != "sequence_aware":
        return args.checkpoint_dir
    if sequence in STATIC_SEQUENCES:
        return args.static_checkpoint_dir or _default_static_checkpoint()
    if sequence in MOVING_SEQUENCES:
        return args.moving_checkpoint_dir or _default_moving_checkpoint()
    return args.checkpoint_dir


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    try:
        import numpy as np
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
    except Exception:
        pass
    return value


def _comparison_rows(metric_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    base = next((row for row in metric_rows if row["strategy"] == "baseline_full_gm_adapter"), None)
    out = []
    if not base:
        return out
    for row in metric_rows:
        if row["strategy"] == "baseline_full_gm_adapter":
            continue
        out.append({
            "sequence": row["sequence"],
            "strategy": row["strategy"],
            "baseline_MOTA": base["MOTA"],
            "strategy_MOTA": row["MOTA"],
            "delta_MOTA": float(row["MOTA"]) - float(base["MOTA"]),
            "baseline_IDF1": base["IDF1"],
            "strategy_IDF1": row["IDF1"],
            "delta_IDF1": float(row["IDF1"]) - float(base["IDF1"]),
            "baseline_switches": base["switches"],
            "strategy_switches": row["switches"],
            "delta_switches": float(row["switches"]) - float(base["switches"]),
            "baseline_misses": base["misses"],
            "strategy_misses": row["misses"],
            "delta_misses": float(row["misses"]) - float(base["misses"]),
            "baseline_FP": base["FP"],
            "strategy_FP": row["FP"],
            "delta_FP": float(row["FP"]) - float(base["FP"]),
        })
    return out


def _write_validation_report(output_dir: str, command: str, summary_rows: Sequence[Dict[str, object]], selected_budget: Optional[int], state: ProfileState) -> None:
    lines = [
        "# Stage 3D Budgeted Sensitivity Validation",
        "",
        f"Command: `{command}`",
        "",
        "Original GMTracker source files modified: no.",
        "",
        "Caveat: budgeted sensitivity is approximate and controlled internal only. It is not an official MOTChallenge benchmark result.",
        "",
        "## Budget Summary",
        "",
        "| sequence | budget | assign agreement | candidate Jaccard | top25 overlap | speedup | recommendation |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['sequence']} | {row['budget']} | {float(row['mean_assignment_agreement']):.4f} | "
            f"{float(row['mean_candidate_jaccard']):.4f} | {float(row['mean_top25_overlap']):.4f} | "
            f"{float(row['mean_runtime_speedup']):.2f} | {row['recommendation']} |"
        )
    lines.extend([
        "",
        f"Selected budget: `{selected_budget if selected_budget is not None else 'none'}`",
        "",
        "## Runtime Counters",
        "",
        f"- GraphNet calls: {state.graphnet_call_count}",
        f"- SCS calls: {state.cvxpy_scs_call_count}",
        f"- Model loads: {state.model_load_count}",
        f"- Checkpoint loads: {state.checkpoint_load_count}",
        f"- CPU SCS fallback calls: {state.cpu_scs_fallback_count}",
        "",
        "## Conclusion",
        "",
    ])
    if selected_budget is None:
        lines.append("No budget met the validation criteria. Budgeted sensitivity should not be used in final controlled tracking tables.")
    else:
        lines.append(f"Budget `{selected_budget}` is the current validation candidate. Use it only with the approximate-budgeted caveat unless further metric validation passes.")
    write_text(os.path.join(output_dir, "stage3d_budgeted_validation_report.md"), "\n".join(lines))


def run_paired(args: argparse.Namespace) -> Optional[int]:
    ensure_dir(args.output_dir)
    state = ProfileState(enable_cache=bool(args.enable_cache))
    all_rows: List[Dict[str, object]] = []
    command = "python " + " ".join(sys.argv)
    with graphnet_profile_context(state):
        for sequence in args.sequences:
            if sequence == "MOT17-04":
                frame_count = args.exact_frames_mot17_04
            elif sequence == "MOT17-09":
                frame_count = args.exact_frames_mot17_09
            else:
                frame_count = args.max_frames
            checkpoint = _select_checkpoint(args, sequence)
            rows = paired_validation_for_sequence(sequence, frame_count, args.budgets, checkpoint, args, state)
            all_rows.extend(rows)
    summary_rows = aggregate_budget_rows(all_rows)
    selected = select_budget(summary_rows)
    write_csv(os.path.join(args.output_dir, "paired_frame_comparison.csv"), PAIRED_COLUMNS, all_rows)
    write_csv(os.path.join(args.output_dir, "budget_selection_summary.csv"), SUMMARY_COLUMNS, summary_rows)
    write_json(os.path.join(args.output_dir, "stage3d_budgeted_validation_summary.json"), {
        "command": command,
        "selected_budget": selected,
        "state": {
            "graphnet_calls": state.graphnet_call_count,
            "scs_calls": state.cvxpy_scs_call_count,
            "model_load_count": state.model_load_count,
            "checkpoint_load_count": state.checkpoint_load_count,
            "cpu_scs_fallback_count": state.cpu_scs_fallback_count,
        },
        "caveat": "budgeted sensitivity is approximate; controlled internal only",
    })
    _write_validation_report(args.output_dir, command, summary_rows, selected, state)
    return selected


def run_metric(args: argparse.Namespace) -> None:
    ensure_dir(args.output_dir)
    state = ProfileState(enable_cache=bool(args.enable_cache))
    command = "python " + " ".join(sys.argv)
    sequence = args.sequences[0]
    checkpoint = _select_checkpoint(args, sequence)
    with graphnet_profile_context(state):
        payload = run_budgeted_metric(sequence, args.budget, checkpoint, args, state, args.output_dir)
    metric_rows = payload["metric_rows"]
    safety_rows = payload["safety_rows"]
    comparison_rows = _comparison_rows(metric_rows)
    metric_columns = ["strategy", "sequence", "MOTA", "IDF1", "IDP", "IDR", "precision", "recall", "FP", "misses", "switches", "fragmentations", "frames_evaluated"]
    comparison_columns = ["sequence", "strategy", "baseline_MOTA", "strategy_MOTA", "delta_MOTA", "baseline_IDF1", "strategy_IDF1", "delta_IDF1", "baseline_switches", "strategy_switches", "delta_switches", "baseline_misses", "strategy_misses", "delta_misses", "baseline_FP", "strategy_FP", "delta_FP"]
    safety_columns = ["method", "sequence", "frames", "runtime_sec", "candidate_reduction", "component_cost_reduction", "invariant_pass_rate", "strict_assignment_subset_rate", "repair_rate", "NaN_count", "Inf_count"]
    write_csv(os.path.join(args.output_dir, "budgeted_metric_results.csv"), metric_columns, metric_rows)
    write_csv(os.path.join(args.output_dir, "budgeted_metric_comparison.csv"), comparison_columns, comparison_rows)
    write_csv(os.path.join(args.output_dir, "budgeted_pruning_safety_summary.csv"), safety_columns, safety_rows)
    write_json(os.path.join(args.output_dir, "stage3d_mot17_04_budgeted_metric_summary.json"), {
        "command": command,
        "budget": args.budget,
        "metric_rows": _json_safe(metric_rows),
        "comparison_rows": _json_safe(comparison_rows),
        "safety_rows": _json_safe(safety_rows),
        "state": {
            "graphnet_calls": state.graphnet_call_count,
            "scs_calls": state.cvxpy_scs_call_count,
            "model_load_count": state.model_load_count,
            "checkpoint_load_count": state.checkpoint_load_count,
            "cpu_scs_fallback_count": state.cpu_scs_fallback_count,
        },
        "caveat": "approximate budgeted sensitivity; controlled internal only; not official MOTChallenge",
    })
    lines = [
        "# Stage 3D MOT17-04 Budgeted Metric Report",
        "",
        f"Command: `{command}`",
        "",
        "Original GMTracker source files modified: no.",
        "Caveat: approximate budgeted sensitivity, controlled internal only, not official MOTChallenge.",
        "",
        f"Budget used: {args.budget}",
        f"Frames evaluated: {args.max_frames}",
        "",
        "## Metric Deltas",
        "",
        "| strategy | dMOTA | dIDF1 | dSwitches | dMisses | dFP |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in comparison_rows:
        lines.append(f"| {row['strategy']} | {float(row['delta_MOTA']):+.4f} | {float(row['delta_IDF1']):+.4f} | {float(row['delta_switches']):+.0f} | {float(row['delta_misses']):+.0f} | {float(row['delta_FP']):+.0f} |")
    lines.extend(["", "## Safety", "", "| method | candidate reduction | invariant | repair | NaN/Inf | runtime sec |", "| --- | ---: | ---: | ---: | --- | ---: |"])
    for row in safety_rows:
        lines.append(f"| {row['method']} | {float(row['candidate_reduction']):.4f} | {float(row['invariant_pass_rate']):.4f} | {float(row['repair_rate']):.4f} | {row['NaN_count']}/{row['Inf_count']} | {float(row['runtime_sec']):.2f} |")
    write_text(os.path.join(args.output_dir, "stage3d_mot17_04_budgeted_metric_report.md"), "\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mot_root", default=r"D:\coding\C\MOT17\train")
    parser.add_argument("--npy_root", default="npytrain_gt")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-04", "MOT17-09"])
    parser.add_argument("--exact_frames_mot17_04", type=int, default=5)
    parser.add_argument("--exact_frames_mot17_09", type=int, default=10)
    parser.add_argument("--budgets", nargs="+", type=int, default=[4, 8, 12, 16])
    parser.add_argument("--run_budgeted_metric", action="store_true")
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--max_frames", type=int, default=50)
    parser.add_argument("--max_age", type=int, default=100)
    parser.add_argument("--n_init", type=int, default=1)
    parser.add_argument("--operator", default="mean_mask")
    parser.add_argument("--reid_thr", type=float, default=-1.1)
    parser.add_argument("--checkpoint_policy", default="sequence_aware")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    parser.add_argument("--strategy", default="adaptive_k_affinity_motion_union")
    parser.add_argument("--base_k", type=int, default=2)
    parser.add_argument("--max_k", type=int, default=4)
    parser.add_argument("--gamma_iou", type=float, default=0.25)
    parser.add_argument("--low_iou_threshold", type=float, default=0.01)
    parser.add_argument("--low_raw_cosine_threshold", type=float, default=0.30)
    parser.add_argument("--low_affinity_margin", type=float, default=0.03)
    parser.add_argument("--low_score_margin", type=float, default=0.03)
    parser.add_argument("--enable_cache", action="store_true")
    parser.add_argument("--output_dir", default=os.path.join("outputs", "fgap_stage3d_budgeted_validation"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.run_budgeted_metric:
        if args.budget is None:
            raise ValueError("--budget is required with --run_budgeted_metric")
        if len(args.sequences) != 1:
            raise ValueError("--run_budgeted_metric expects one sequence")
        run_metric(args)
        print(json.dumps({"mode": "budgeted_metric", "output_dir": args.output_dir, "budget": args.budget}, indent=2))
    else:
        selected = run_paired(args)
        print(json.dumps({"mode": "paired_validation", "output_dir": args.output_dir, "selected_budget": selected}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
