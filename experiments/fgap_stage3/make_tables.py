import argparse
import json
import os
import sys
from typing import Dict, Iterable, List, Sequence

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage3.collect_results import (
    NA,
    as_float,
    bool_rate,
    filter_rows,
    find_row,
    fmt,
    group_mean,
    mean,
    read_csv_rows,
    read_json,
    sum_values,
    write_csv,
)


def path(root: str, *parts: str) -> str:
    return os.path.join(root, *parts)


def table1(outputs_root: str, missing: List[str]) -> List[Dict[str, object]]:
    s1a = read_csv_rows(path(outputs_root, "fgap_stage1a", "stage1a_summary.csv"), missing)
    s1b = read_json(path(outputs_root, "fgap_stage1b", "stage1b_summary.json"), missing)
    s1c = read_csv_rows(path(outputs_root, "fgap_stage1c_full", "stage1c_full_diagnostic_summary.csv"), missing)
    s2a = read_csv_rows(path(outputs_root, "fgap_stage2a_pairwise", "pairwise_cases.csv"), missing)
    s2b = read_csv_rows(path(outputs_root, "fgap_stage2b_pairwise", "stage2b_grouped_metrics.csv"), missing)
    s2c = read_csv_rows(path(outputs_root, "fgap_stage2c_dryrun", "sequence_summary_by_method.csv"), missing)
    s2d = read_csv_rows(path(outputs_root, "fgap_stage2d_tracking_smoke", "tracking_smoke_summary.csv"), missing)
    s2df = read_csv_rows(path(outputs_root, "fgap_stage2d_repair_fix", "repair_fix_summary.csv"), missing)
    s2e = read_csv_rows(path(outputs_root, "fgap_stage2e_metric_eval", "metric_comparison.csv"), missing)
    s2f = read_csv_rows(path(outputs_root, "fgap_stage2f_metric_eval_larger", "metric_comparison.csv"), missing)
    s2g = read_csv_rows(path(outputs_root, "fgap_stage2g_selective_fallback_validation", "strategy_metric_comparison.csv"), missing)
    s2h = read_csv_rows(path(outputs_root, "fgap_stage2h_motion_switch_control", "strategy_metric_comparison.csv"), missing)

    def delta(rows, strategy, metric, sequence="OVERALL"):
        row = find_row(rows, strategy=strategy, metric=metric, sequence=sequence)
        if row:
            return fmt(row.get("delta_fgap_minus_baseline", NA))
        row = find_row(rows, metric=metric, sequence=sequence)
        if row:
            return fmt(row.get("delta_fgap_minus_baseline", NA))
        if metric == "switches":
            row = find_row(rows, metric="id_switches", sequence=sequence)
            if row:
                return fmt(row.get("delta_fgap_minus_baseline", NA), 0)
        row = find_row(rows, strategy=strategy, sequence=sequence)
        if row:
            key = {"MOTA": "delta_MOTA", "IDF1": "delta_IDF1", "switches": "delta_switches"}.get(metric, metric)
            return fmt(row.get(key, NA))
        return NA

    s2h_best = find_row(s2h, sequence="OVERALL", strategy="adaptive_k_affinity_motion_union")
    s2h_safety = filter_rows(read_csv_rows(path(outputs_root, "fgap_stage2h_motion_switch_control", "pruning_safety_summary.csv"), missing), strategy="adaptive_k_affinity_motion_union")

    return [
        {"stage": "Stage 1A GraphPack extraction", "purpose": "Expose original GraphNet internals", "data_setting": "synthetic", "cases_or_frames": len(s1a) or NA, "best_method": "identity_cross_graph debug adapter", "key_accuracy_or_metric": fmt(group_mean(s1a, "accuracy")), "candidate_reduction": NA, "invariant_status": "no NaN/Inf reported", "repair_status": "CPU SCS fallback allowed", "conclusion": "GraphPack extraction usable", "caveat": "synthetic smoke only"},
        {"stage": "Stage 1B Forgetting sensitivity", "purpose": "Node perturbation sensitivity", "data_setting": "synthetic", "cases_or_frames": s1b.get("number_of_perturbation_runs", NA), "best_method": "mean_mask sensitivity", "key_accuracy_or_metric": "non-constant sensitivity", "candidate_reduction": NA, "invariant_status": "clean", "repair_status": NA, "conclusion": "Sensitivity signal available", "caveat": "no pruning yet"},
        {"stage": "Stage 1C Synthetic pruning", "purpose": "Strict pruning vs partitioning", "data_setting": "synthetic", "cases_or_frames": len(s1c) or NA, "best_method": "sensitivity_topk", "key_accuracy_or_metric": "beats random under strict pruning", "candidate_reduction": fmt(group_mean(filter_rows(s1c, method="sensitivity_topk"), "mean_candidate_reduction_ratio")), "invariant_status": "strict invariants passed", "repair_status": "reported", "conclusion": "Synthetic pruning validated", "caveat": "controlled equal-size graphs"},
        {"stage": "Stage 2A Real pairwise adapter", "purpose": "Build real MOT pairwise cases", "data_setting": "MOT17 GT feature npy", "cases_or_frames": len(s2a) or NA, "best_method": "pairwise adapter", "key_accuracy_or_metric": "pairwise cases extracted", "candidate_reduction": NA, "invariant_status": "clean if evaluated", "repair_status": NA, "conclusion": "Real feature interface works", "caveat": "not full tracking"},
        {"stage": "Stage 2B Checkpoint-backed pairwise", "purpose": "Real pairwise pruning", "data_setting": "50 pairwise cases", "cases_or_frames": 50 if s2b else NA, "best_method": "sensitivity_topk", "key_accuracy_or_metric": "beats random; competitive with affinity", "candidate_reduction": fmt(group_mean(filter_rows(s2b, method="sensitivity_topk"), "mean_candidate_reduction_ratio")), "invariant_status": "passed", "repair_status": "non-random repair low", "conclusion": "Checkpoint pairwise validated", "caveat": "pairwise only"},
        {"stage": "Stage 2C Sequence dry-run", "purpose": "Oracle-state sequence frames", "data_setting": "MOT17-05/09", "cases_or_frames": fmt(sum_values([row.get("num_cases", 0) for row in s2c]), 0) if s2c else NA, "best_method": "sensitivity_topk", "key_accuracy_or_metric": fmt(group_mean(filter_rows(s2c, method="sensitivity_topk"), "mean_method_accuracy")), "candidate_reduction": fmt(group_mean(filter_rows(s2c, method="sensitivity_topk"), "mean_candidate_reduction_ratio")), "invariant_status": "passed", "repair_status": "low/zero", "conclusion": "Dry-run stable", "caveat": "oracle state"},
        {"stage": "Stage 2D Tracking smoke", "purpose": "Experimental online loop", "data_setting": "MOT17-05/09", "cases_or_frames": fmt(sum_values([row.get("frames_processed", 0) for row in s2d]), 0) if s2d else NA, "best_method": "fgap_dry_log/fgap_strict", "key_accuracy_or_metric": "dry-log unchanged baseline", "candidate_reduction": fmt(group_mean(filter_rows(s2d, mode="fgap_strict"), "mean_candidate_reduction_ratio")), "invariant_status": "passed", "repair_status": "initial repair overcount", "conclusion": "Integration smoke safe", "caveat": "not official metrics"},
        {"stage": "Stage 2D-fix Repair diagnosis", "purpose": "Repair accounting and feasibility", "data_setting": "tracking smoke", "cases_or_frames": fmt(sum_values([row.get("frames_processed", 0) for row in s2df]), 0) if s2df else NA, "best_method": "sensitivity_topk_fixed", "key_accuracy_or_metric": "true repair frames=0", "candidate_reduction": fmt(group_mean(s2df, "mean_candidate_reduction_ratio")), "invariant_status": "passed", "repair_status": "fixed", "conclusion": "Repair blocker resolved", "caveat": "experimental tracker"},
        {"stage": "Stage 2E Controlled metric eval", "purpose": "MOT-style metric smoke", "data_setting": "MOT17-05/09 50f", "cases_or_frames": "100 frames", "best_method": "fixed k=2", "key_accuracy_or_metric": f"dMOTA {delta(s2e, 'fgap_strict_sensitivity_topk_fixed', 'MOTA')}; dIDF1 {delta(s2e, 'fgap_strict_sensitivity_topk_fixed', 'IDF1')}", "candidate_reduction": NA, "invariant_status": "passed", "repair_status": "0", "conclusion": "Two-seq metric behavior stable", "caveat": "controlled internal"},
        {"stage": "Stage 2F Larger metric eval", "purpose": "4-seq controlled metrics", "data_setting": "MOT17-02/05/09/10 50f", "cases_or_frames": "200 frames", "best_method": "fixed k=2", "key_accuracy_or_metric": f"dMOTA {delta(s2f, 'fgap_strict_sensitivity_topk_fixed', 'MOTA')}; dIDF1 {delta(s2f, 'fgap_strict_sensitivity_topk_fixed', 'IDF1')}; dSw {delta(s2f, 'fgap_strict_sensitivity_topk_fixed', 'id_switches')}", "candidate_reduction": "0.6750", "invariant_status": "passed", "repair_status": "0.0050", "conclusion": "Switch regression found", "caveat": "not ready for claims"},
        {"stage": "Stage 2G Selective fallback", "purpose": "Risk expansion/fallback tuning", "data_setting": "4-seq validation", "cases_or_frames": "200 frames", "best_method": "adaptive_k_expand_on_risk", "key_accuracy_or_metric": f"dMOTA {delta(s2g, 'adaptive_k_expand_on_risk', 'MOTA')}; dIDF1 {delta(s2g, 'adaptive_k_expand_on_risk', 'IDF1')}; dSw {delta(s2g, 'adaptive_k_expand_on_risk', 'switches')}", "candidate_reduction": "0.3384", "invariant_status": "passed", "repair_status": "0", "conclusion": "MOTA/IDF1 close; switches high", "caveat": "Stage 3 not safe"},
        {"stage": "Stage 2H Motion-aware switch control", "purpose": "Add motion/IoU union", "data_setting": "4-seq validation", "cases_or_frames": "200 frames", "best_method": "adaptive_k_affinity_motion_union", "key_accuracy_or_metric": f"dMOTA {fmt(s2h_best.get('delta_MOTA', NA) if s2h_best else NA)}; dIDF1 {fmt(s2h_best.get('delta_IDF1', NA) if s2h_best else NA)}; dSw {fmt(s2h_best.get('delta_switches', NA) if s2h_best else NA, 0)}", "candidate_reduction": fmt(mean([row.get("candidate_reduction_ratio", NA) for row in s2h_safety])), "invariant_status": "1.0000", "repair_status": "0", "conclusion": "Controlled metric target met", "caveat": "not official MOTChallenge"},
    ]


def table2(outputs_root: str, missing: List[str]) -> List[Dict[str, object]]:
    rows = read_csv_rows(path(outputs_root, "fgap_stage1c_full", "stage1c_full_diagnostic_summary.csv"), missing)
    out = []
    for row in rows:
        method = row.get("method", "")
        if method not in {"full_gm", "random_topk", "affinity_topk", "sensitivity_topk"}:
            continue
        out.append({
            "method": method,
            "evaluation_mode": row.get("evaluation_mode", NA),
            "k": row.get("k", NA),
            "accuracy": row.get("mean_method_accuracy", row.get("method_accuracy", NA)),
            "accuracy_drop": row.get("mean_accuracy_drop_vs_full", row.get("accuracy_drop_vs_full", NA)),
            "candidate_gt_pair_retention": row.get("mean_candidate_gt_pair_retention", row.get("candidate_gt_pair_retention", NA)),
            "candidate_reduction": row.get("mean_candidate_reduction_ratio", row.get("candidate_reduction_ratio", NA)),
            "component_cost_reduction": row.get("mean_component_cost_reduction_ratio", row.get("component_cost_reduction_ratio", NA)),
            "invariant_pass_rate": row.get("invariant_pass_rate", NA),
        })
    return out


def table3(outputs_root: str, missing: List[str]) -> List[Dict[str, object]]:
    rows = read_csv_rows(path(outputs_root, "fgap_stage2b_pairwise", "stage2b_grouped_metrics.csv"), missing)
    out = []
    for row in rows:
        if row.get("evaluation_mode") != "strict_masked_pruning":
            continue
        method = row.get("method", "")
        if method not in {"random_topk", "affinity_topk", "sensitivity_topk", "full_gm"}:
            continue
        out.append({
            "method": method,
            "k": row.get("k", NA),
            "strict_accuracy": row.get("method_accuracy", row.get("mean_method_accuracy", NA)),
            "accuracy_drop": row.get("accuracy_drop_vs_full", row.get("mean_accuracy_drop_vs_full", NA)),
            "GT_retention": row.get("candidate_gt_pair_retention", row.get("mean_candidate_gt_pair_retention", NA)),
            "candidate_reduction": row.get("candidate_reduction_ratio", row.get("mean_candidate_reduction_ratio", NA)),
            "repair_usage": row.get("repair_usage_count", row.get("repair_usage_counts", NA)),
            "invariant_pass_rate": row.get("invariant_pass_rate", NA),
        })
    return out


def table4(outputs_root: str, missing: List[str]) -> List[Dict[str, object]]:
    rows = read_csv_rows(path(outputs_root, "fgap_stage2c_dryrun", "sequence_summary_by_method.csv"), missing)
    out = []
    for row in rows:
        out.append({
            "method": row.get("method", NA),
            "k": row.get("k", NA),
            "accuracy": row.get("mean_method_accuracy", NA),
            "agreement_with_full": row.get("mean_assignment_agreement_with_full", NA),
            "candidate_reduction": row.get("mean_candidate_reduction_ratio", NA),
            "component_cost_reduction": row.get("mean_component_cost_reduction_ratio", NA),
            "repair": row.get("total_repair_usage", NA),
            "invariant": row.get("invariant_pass_rate", NA),
        })
    return out


def tracking_stage_row(stage, strategy, sequences, frames, comparison_rows, safety_rows, comparison_strategy):
    row = find_row(comparison_rows, sequence="OVERALL", strategy=comparison_strategy)
    if not row and comparison_rows:
        row = find_row(comparison_rows, sequence="OVERALL", method=comparison_strategy)
    safety = find_row(safety_rows, sequence="OVERALL", strategy=strategy) or find_row(safety_rows, sequence="OVERALL", method=strategy)
    if not safety:
        candidates = [r for r in safety_rows if r.get("strategy") == strategy or r.get("method") == strategy]
        safety = {"candidate_reduction_ratio": mean([r.get("candidate_reduction_ratio", r.get("mean_candidate_reduction_ratio", NA)) for r in candidates]), "repair_frame_rate": mean([r.get("repair_frame_rate", NA) for r in candidates]), "fallback_frame_rate": mean([r.get("fallback_frame_rate", NA) for r in candidates]), "invariant_pass_rate": mean([r.get("invariant_pass_rate", NA) for r in candidates])}
    return {
        "stage": stage,
        "strategy": strategy,
        "sequences": sequences,
        "frames": frames,
        "dMOTA": row.get("delta_MOTA", row.get("delta_fgap_minus_baseline", NA)) if row else NA,
        "dIDF1": row.get("delta_IDF1", row.get("delta_fgap_minus_baseline", NA)) if row else NA,
        "dSwitches": row.get("delta_switches", row.get("delta_fgap_minus_baseline", NA)) if row else NA,
        "candidate_reduction": safety.get("candidate_reduction_ratio", safety.get("mean_candidate_reduction_ratio", NA)),
        "repair_rate": safety.get("repair_frame_rate", NA),
        "fallback_rate": safety.get("fallback_frame_rate", NA),
        "invariant": safety.get("invariant_pass_rate", NA),
        "conclusion": "",
    }


def tracking_metricwise_stage_row(stage, strategy, sequences, frames, comparison_rows, safety_rows):
    def metric_delta(metric: str, digits: int = 4):
        row = find_row(comparison_rows, sequence="OVERALL", metric=metric)
        return row.get("delta_fgap_minus_baseline", NA) if row else NA

    safety = find_row(safety_rows, sequence="OVERALL", method=strategy) or find_row(safety_rows, sequence="OVERALL", strategy=strategy)
    if not safety:
        candidates = [r for r in safety_rows if r.get("strategy") == strategy or r.get("method") == strategy]
        safety = {
            "candidate_reduction_ratio": mean([r.get("candidate_reduction_ratio", r.get("mean_candidate_reduction_ratio", NA)) for r in candidates]),
            "repair_frame_rate": mean([r.get("repair_frame_rate", NA) for r in candidates]),
            "fallback_frame_rate": mean([r.get("fallback_frame_rate", NA) for r in candidates]),
            "invariant_pass_rate": mean([r.get("invariant_pass_rate", NA) for r in candidates]),
        }
    return {
        "stage": stage,
        "strategy": strategy,
        "sequences": sequences,
        "frames": frames,
        "dMOTA": metric_delta("MOTA"),
        "dIDF1": metric_delta("IDF1"),
        "dSwitches": metric_delta("id_switches", 0),
        "candidate_reduction": safety.get("candidate_reduction_ratio", safety.get("mean_candidate_reduction_ratio", NA)),
        "repair_rate": safety.get("repair_frame_rate", NA),
        "fallback_rate": safety.get("fallback_frame_rate", NA),
        "invariant": safety.get("invariant_pass_rate", NA),
        "conclusion": "controlled internal",
    }


def table5(outputs_root: str, missing: List[str]) -> List[Dict[str, object]]:
    s2e_cmp = read_csv_rows(path(outputs_root, "fgap_stage2e_metric_eval", "metric_comparison.csv"), missing)
    s2e_safe = read_csv_rows(path(outputs_root, "fgap_stage2e_metric_eval", "pruning_tracking_summary.csv"), missing)
    s2f_cmp = read_csv_rows(path(outputs_root, "fgap_stage2f_metric_eval_larger", "metric_comparison.csv"), missing)
    s2f_safe = read_csv_rows(path(outputs_root, "fgap_stage2f_metric_eval_larger", "pruning_tracking_summary.csv"), missing)
    s2ff_cmp = read_csv_rows(path(outputs_root, "fgap_stage2f_switch_fix_validation", "strategy_metric_comparison.csv"), missing)
    s2ff_safe = read_csv_rows(path(outputs_root, "fgap_stage2f_switch_fix_validation", "strategy_pruning_summary.csv"), missing)
    s2g_cmp = read_csv_rows(path(outputs_root, "fgap_stage2g_selective_fallback_validation", "strategy_metric_comparison.csv"), missing)
    s2g_safe = read_csv_rows(path(outputs_root, "fgap_stage2g_selective_fallback_validation", "pruning_safety_summary.csv"), missing)
    s2h_cmp = read_csv_rows(path(outputs_root, "fgap_stage2h_motion_switch_control", "strategy_metric_comparison.csv"), missing)
    s2h_safe = read_csv_rows(path(outputs_root, "fgap_stage2h_motion_switch_control", "pruning_safety_summary.csv"), missing)
    rows = [
        {"stage": "Stage 2E baseline", "strategy": "baseline_full_gm_adapter", "sequences": "MOT17-05,09", "frames": 100, "dMOTA": "0", "dIDF1": "0", "dSwitches": "0", "candidate_reduction": "0", "repair_rate": "0", "fallback_rate": "0", "invariant": "1", "conclusion": "baseline"},
        tracking_metricwise_stage_row("Stage 2E FGAP fixed k=2", "fgap_strict_sensitivity_topk_fixed", "MOT17-05,09", 100, s2e_cmp, s2e_safe),
        tracking_metricwise_stage_row("Stage 2F FGAP fixed k=2 larger", "fgap_strict_sensitivity_topk_fixed", "MOT17-02,05,09,10", 200, s2f_cmp, s2f_safe),
        tracking_stage_row("Stage 2F-fix adaptive-k", "sensitivity_topk_adaptive_k", "MOT17-02,05,09,10", 200, s2ff_cmp, s2ff_safe, "sensitivity_topk_adaptive_k"),
        tracking_stage_row("Stage 2G expand-on-risk", "adaptive_k_expand_on_risk", "MOT17-02,05,09,10", 200, s2g_cmp, s2g_safe, "adaptive_k_expand_on_risk"),
        tracking_stage_row("Stage 2H adaptive_k_affinity_motion_union", "adaptive_k_affinity_motion_union", "MOT17-02,05,09,10", 200, s2h_cmp, s2h_safe, "adaptive_k_affinity_motion_union"),
    ]
    for row in rows:
        if not row["conclusion"]:
            row["conclusion"] = "controlled internal"
    return rows


def table6(outputs_root: str, missing: List[str]) -> List[Dict[str, object]]:
    metrics = read_csv_rows(path(outputs_root, "fgap_stage2h_motion_switch_control", "strategy_metric_results.csv"), missing)
    safety = read_csv_rows(path(outputs_root, "fgap_stage2h_motion_switch_control", "pruning_safety_summary.csv"), missing)
    out = []
    for sequence in ["MOT17-02", "MOT17-05", "MOT17-09", "MOT17-10", "OVERALL"]:
        for strategy in ["baseline_full_gm_adapter", "adaptive_k_affinity_motion_union"]:
            row = find_row(metrics, sequence=sequence, strategy=strategy)
            if not row:
                continue
            safe = find_row(safety, sequence=sequence, strategy=strategy)
            if not safe and sequence == "OVERALL":
                candidates = filter_rows(safety, strategy=strategy)
                safe = {"candidate_reduction_ratio": mean([r.get("candidate_reduction_ratio", NA) for r in candidates]), "repair_frame_rate": mean([r.get("repair_frame_rate", NA) for r in candidates]), "fallback_frame_rate": mean([r.get("fallback_frame_rate", NA) for r in candidates]), "invariant_pass_rate": mean([r.get("invariant_pass_rate", NA) for r in candidates]), "NaN_count": sum_values([r.get("NaN_count", NA) for r in candidates]), "Inf_count": sum_values([r.get("Inf_count", NA) for r in candidates])}
            out.append({
                "sequence": sequence,
                "method": strategy,
                "MOTA": row.get("MOTA", NA),
                "IDF1": row.get("IDF1", NA),
                "switches": row.get("switches", NA),
                "misses": row.get("misses", NA),
                "FP": row.get("FP", NA),
                "candidate_reduction": safe.get("candidate_reduction_ratio", NA) if safe else NA,
                "repair_rate": safe.get("repair_frame_rate", NA) if safe else NA,
                "fallback_rate": safe.get("fallback_frame_rate", NA) if safe else NA,
                "invariant": safe.get("invariant_pass_rate", NA) if safe else NA,
                "NaN/Inf": f"{safe.get('NaN_count', NA)}/{safe.get('Inf_count', NA)}" if safe else NA,
            })
    return out


def write_markdown(path_out: str, content: str) -> None:
    os.makedirs(os.path.dirname(path_out), exist_ok=True)
    with open(path_out, "w", encoding="utf-8") as handle:
        handle.write(content)


def make_notes(output_dir: str) -> None:
    write_markdown(path(output_dir, "claim_safety_notes.md"), """# Claim Safety Notes

## Safe claims

- FGAP exposes and validates original GraphNet graph-matching internals through a reusable GraphPack/debug interface.
- FGAP produces measurable node-level forgetting sensitivity under controlled perturbations.
- FGAP reduces candidate search space in graph matching.
- FGAP outperforms random pruning in strict masked pruning.
- FGAP is competitive with affinity-based pruning in controlled synthetic and pairwise settings.
- In controlled internal MOT-style evaluation, the best motion-aware FGAP strategy approximately preserves MOTA/IDF1 while reducing candidate candidates by about 33%.
- This is not an official MOTChallenge benchmark.

## Unsafe claims

- FGAP beats GMTracker on MOT17.
- FGAP improves official IDF1/MOTA.
- FGAP is SOTA.
- FGAP has been validated on the full official MOTChallenge benchmark.
- LLM/DDPM improves results.
""")
    write_markdown(path(output_dir, "stage3_results_digest.md"), """# Stage 3 Results Digest

## Motivation

FGAP tests whether graph-matching internals from GMTracker can be exposed, perturbed, and pruned while preserving controlled association behavior.

## Experimental pipeline

Stage 1 validated GraphPack extraction, forgetting sensitivity, and synthetic strict pruning. Stage 2 moved from real pairwise MOT associations to oracle sequence dry-runs, tracking smoke tests, controlled MOT-style metrics, switch-regression diagnosis, and motion-aware mitigation.

## Main findings

- GraphPack extraction is stable and keeps original GMTracker source untouched.
- Forgetting probes produce non-constant node sensitivity.
- Sensitivity-guided pruning beats random pruning under strict masked pruning.
- Checkpoint-backed real pairwise and sequence dry-run tests remain numerically clean.
- Fixed tracking integration initially introduced switch regressions.
- Adaptive-k and risk expansion reduced but did not fully solve switch regressions.
- Motion-aware affinity union produced the best controlled internal tracking result.

## Final controlled result

The best Stage 2H strategy, `adaptive_k_affinity_motion_union`, achieved overall dMOTA = +0.0003, dIDF1 = -0.0010, dSwitches = -1, no fallback, no repair, clean invariants, and approximately 33% candidate reduction over the four-sequence controlled internal evaluation.

## Limitations

These are controlled internal MOT-style metrics using labeled GT feature files and an experimental tracker path. They are not official MOTChallenge benchmark results and should not be reported as such.

## Next possible step

A careful official-style integration can be attempted later, but only with explicit separation from the controlled internal claims reported here.
""")


def make_plots(output_dir: str, table5_rows: Sequence[Dict[str, object]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig_dir = path(output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    labels = [row["stage"].replace("Stage ", "S") for row in table5_rows if row.get("strategy") != "baseline_full_gm_adapter"]
    cand = [as_float(row.get("candidate_reduction", 0.0)) for row in table5_rows if row.get("strategy") != "baseline_full_gm_adapter"]
    idf1 = [as_float(row.get("dIDF1", 0.0)) for row in table5_rows if row.get("strategy") != "baseline_full_gm_adapter"]
    sw = [as_float(row.get("dSwitches", 0.0)) for row in table5_rows if row.get("strategy") != "baseline_full_gm_adapter"]

    plt.figure(figsize=(8, 4))
    plt.bar(range(len(labels)), cand)
    plt.xticks(range(len(labels)), labels, rotation=30, ha="right")
    plt.ylabel("Candidate reduction")
    plt.tight_layout()
    plt.savefig(path(fig_dir, "candidate_reduction_by_stage.png"), dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.bar(range(len(labels)), idf1)
    plt.xticks(range(len(labels)), labels, rotation=30, ha="right")
    plt.ylabel("IDF1 delta")
    plt.tight_layout()
    plt.savefig(path(fig_dir, "idf1_delta_by_strategy.png"), dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.bar(range(len(labels)), sw)
    plt.xticks(range(len(labels)), labels, rotation=30, ha="right")
    plt.ylabel("Switch delta")
    plt.tight_layout()
    plt.savefig(path(fig_dir, "switch_delta_by_strategy.png"), dpi=160)
    plt.close()

    plt.figure(figsize=(5, 4))
    plt.scatter(cand, idf1)
    for label, x, y in zip(labels, cand, idf1):
        plt.annotate(label, (x, y), fontsize=7)
    plt.xlabel("Candidate reduction")
    plt.ylabel("IDF1 delta")
    plt.tight_layout()
    plt.savefig(path(fig_dir, "accuracy_vs_candidate_reduction.png"), dpi=160)
    plt.close()


def main(argv: Sequence[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate controlled FGAP experiment outputs into paper-ready tables.")
    parser.add_argument("--outputs_root", default="outputs")
    parser.add_argument("--output_dir", default="outputs/fgap_stage3_tables")
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    missing: List[str] = []

    tables = {
        "table1_stage_summary.csv": (["stage", "purpose", "data_setting", "cases_or_frames", "best_method", "key_accuracy_or_metric", "candidate_reduction", "invariant_status", "repair_status", "conclusion", "caveat"], table1(args.outputs_root, missing)),
        "table2_synthetic_results.csv": (["method", "evaluation_mode", "k", "accuracy", "accuracy_drop", "candidate_gt_pair_retention", "candidate_reduction", "component_cost_reduction", "invariant_pass_rate"], table2(args.outputs_root, missing)),
        "table3_pairwise_results.csv": (["method", "k", "strict_accuracy", "accuracy_drop", "GT_retention", "candidate_reduction", "repair_usage", "invariant_pass_rate"], table3(args.outputs_root, missing)),
        "table4_sequence_dryrun_results.csv": (["method", "k", "accuracy", "agreement_with_full", "candidate_reduction", "component_cost_reduction", "repair", "invariant"], table4(args.outputs_root, missing)),
    }
    t5 = table5(args.outputs_root, missing)
    t6 = table6(args.outputs_root, missing)
    tables["table5_tracking_metric_evolution.csv"] = (["stage", "strategy", "sequences", "frames", "dMOTA", "dIDF1", "dSwitches", "candidate_reduction", "repair_rate", "fallback_rate", "invariant", "conclusion"], t5)
    tables["table6_best_final_controlled_tracking.csv"] = (["sequence", "method", "MOTA", "IDF1", "switches", "misses", "FP", "candidate_reduction", "repair_rate", "fallback_rate", "invariant", "NaN/Inf"], t6)

    for filename, (columns, rows) in tables.items():
        write_csv(path(args.output_dir, filename), columns, rows)
    make_notes(args.output_dir)
    make_plots(args.output_dir, t5)

    unique_missing = sorted(set(missing))
    write_markdown(path(args.output_dir, "missing_sources.md"), "# Missing Sources\n\n" + ("\n".join(f"- `{item}`" for item in unique_missing) if unique_missing else "No required source files were missing.\n"))
    with open(path(args.output_dir, "stage3_table_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump({"tables": sorted(tables), "missing_sources": unique_missing, "caveat": "controlled internal evaluation, not official MOTChallenge benchmark"}, handle, indent=2)
    print(json.dumps({"generated_tables": sorted(tables), "missing_sources": len(unique_missing)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
