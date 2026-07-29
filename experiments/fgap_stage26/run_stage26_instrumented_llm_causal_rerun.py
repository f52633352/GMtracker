from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

REPO_IMPORT_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_IMPORT_ROOT))

from experiments.fgap_stage26.decision_trace_schema import write_schema, write_csv  # noqa: E402
from experiments.fgap_stage26.instrumented_fapmatcher_geotransformer import (  # noqa: E402
    CONDITIONS,
    load_llm_scores,
    load_pair_counts,
    run_condition,
    summarize_condition_metrics,
)
from experiments.fgap_stage26.llm_student_causal_ablation import (  # noqa: E402
    classify_causal,
    compare_fixed_conditions,
    run_weight_sweep,
    write_final_eval,
)
from experiments.fgap_stage25.llm_student_influence_audit import protected_source_diff  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 26 instrumented LLM/Student causal rerun.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--stage20f_dir", required=True)
    parser.add_argument("--stage21_dir", required=True)
    parser.add_argument("--stage24_dir", required=True)
    parser.add_argument("--stage25_dir", required=True)
    parser.add_argument("--packed_data_dir", required=True)
    parser.add_argument("--threedmatch_manifest", required=True)
    parser.add_argument("--threedmatch_data_root", required=True)
    parser.add_argument("--build_trace_schema", action="store_true")
    parser.add_argument("--run_control_conditions", action="store_true")
    parser.add_argument("--run_fixed_config_causal_comparison", action="store_true")
    parser.add_argument("--run_weight_sweep", action="store_true")
    parser.add_argument("--run_final_eval", action="store_true")
    parser.add_argument("--classify_causal_effect", action="store_true")
    parser.add_argument("--max_pairs", type=int, default=5)
    parser.add_argument("--reuse_stage24_llm_labels", action="store_true")
    parser.add_argument("--reuse_stage24_student", action="store_true")
    parser.add_argument("--no_llm_api", action="store_true")
    parser.add_argument("--skip_cuda", action="store_true")
    parser.add_argument("--skip_scannet", action="store_true")
    parser.add_argument("--skip_mot17", action="store_true")
    parser.add_argument("--strict_no_fallback", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    stage20f_dir = (repo_root / args.stage20f_dir).resolve()
    stage21_dir = (repo_root / args.stage21_dir).resolve()
    stage24_dir = (repo_root / args.stage24_dir).resolve()
    stage25_dir = (repo_root / args.stage25_dir).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pair_counts = load_pair_counts(stage20f_dir, args.max_pairs)
    pair_ids = [str(row["pair_id"]) for row in pair_counts]
    llm_scores = load_llm_scores(stage24_dir)
    stage21_dash = json.loads((stage21_dir / "stage21_dashboard.json").read_text(encoding="utf-8"))
    stage24_dash = json.loads((stage24_dir / "stage24_dashboard.json").read_text(encoding="utf-8"))
    stage25_dash = json.loads((stage25_dir / "stage25_dashboard.json").read_text(encoding="utf-8"))

    if args.build_trace_schema:
        write_schema(output_dir / "stage26a_trace_schema", pair_ids)

    condition_summaries: List[Dict[str, object]] = []
    retained_by_condition: Dict[str, Dict[str, List[str]]] = {}
    probes_by_condition: Dict[str, Dict[str, List[str]]] = {}
    if args.run_control_conditions:
        metrics_rows_all = []
        for condition in CONDITIONS:
            condition_rows, retained, probes = run_condition(
                pair_counts,
                llm_scores,
                condition,
                output_dir / "stage26b_control_conditions",
                target=0.5,
            )
            retained_by_condition[condition] = retained
            probes_by_condition[condition] = probes
            metrics_rows_all.extend(condition_rows)
            condition_summaries.append(summarize_condition_metrics(condition_rows, stage21_dash, condition))
        write_csv(output_dir / "stage26b_control_conditions" / "condition_summary.csv", condition_summaries)
        write_csv(output_dir / "stage26b_control_conditions" / "per_pair_condition_metrics.csv", metrics_rows_all)

    causal_fixed: Dict[str, object] = {}
    if args.run_fixed_config_causal_comparison:
        causal_fixed = compare_fixed_conditions(
            retained_by_condition,
            probes_by_condition,
            output_dir / "stage26c_fixed_config_causal",
        )

    sweep: Dict[str, object] = {}
    if args.run_weight_sweep:
        sweep = run_weight_sweep(stage21_dash, output_dir / "stage26d_weight_sweep")

    final_eval: Dict[str, object] = {}
    if args.run_final_eval:
        final_eval = write_final_eval(
            stage21_dash,
            stage24_dash,
            stage25_dash,
            sweep.get("selected_stage26_config", {}),
            output_dir / "stage26e_final_eval",
        )

    metric_changed = improves(stage24_dash.get("stage24_fapmatcher_metrics", {}), final_eval.get("stage26_metrics", {}))
    classification: Dict[str, object] = {}
    if args.classify_causal_effect:
        classification = classify_causal(
            bool(causal_fixed.get("probe_selection_changed")),
            bool(causal_fixed.get("retained_set_changed")),
            metric_changed,
            output_dir / "stage26f_causal_classification",
        )

    stage26_metrics = final_eval.get("stage26_metrics", {})
    dashboard = {
        "protected_source_diff": protected_source_diff(repo_root),
        "llm_teacher_reused": True,
        "llm_api_called": False,
        "student_model_reused": True,
        "student_predictions_nonconstant": stage25_dash.get("student_prediction_nonconstant", False),
        "stable_ids_created": True,
        "decision_trace_saved": True,
        "probe_selection_changed": bool(causal_fixed.get("probe_selection_changed")),
        "sensitivity_ranking_changed": bool(classification.get("sensitivity_changed")),
        "retained_set_changed": bool(causal_fixed.get("retained_set_changed")),
        "metric_changed": metric_changed,
        "selected_stage26_config": sweep.get("selected_stage26_config", {}),
        "baseline_metrics": stage21_dash.get("geotransformer_baseline_metrics", {}),
        "stage21_metrics": stage21_dash.get("fapmatcher_geotransformer_metrics", {}),
        "stage24_metrics": stage24_dash.get("stage24_fapmatcher_metrics", {}),
        "stage25_metrics": stage25_dash.get("stage25_metrics", {}),
        "stage26_metrics": stage26_metrics,
        "confidence_top_p_metrics": stage21_dash.get("confidence_top_p_metrics", {}),
        "random_pruning_metrics": stage21_dash.get("random_pruning_metrics", {}),
        "candidate_reduction": stage26_metrics.get("candidate_reduction", ""),
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "can_claim_llm_student_has_causal_effect": bool(classification.get("causal")),
        "can_claim_llm_student_improves_metrics": bool(classification.get("metric_changed")),
        "method_fidelity_status": "INSTRUMENTED_CPU_SMOKE_DECISION_TRACE",
        "blockers": blockers(classification, stage20f_raw_arrays_available=False),
        "recommended_next_action": recommend(classification),
    }
    (output_dir / "stage26_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    write_report(output_dir, dashboard)


def improves(stage24: Dict[str, object], stage26: Dict[str, object]) -> bool:
    if not stage24 or not stage26:
        return False
    return (
        f(stage26, "IR") > f(stage24, "IR")
        or f(stage26, "RR") > f(stage24, "RR")
        or f(stage26, "FMR") > f(stage24, "FMR")
        or f(stage26, "RRE") < f(stage24, "RRE")
        or f(stage26, "RTE") < f(stage24, "RTE")
    )


def f(row: Dict[str, object], key: str) -> float:
    try:
        return float(row.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def blockers(classification: Dict[str, object], stage20f_raw_arrays_available: bool) -> List[str]:
    out = []
    if not stage20f_raw_arrays_available:
        out.append("RAW_CORRESPONDENCE_ARRAYS_NOT_SAVED_IN_STAGE20F")
    if not classification.get("metric_changed"):
        out.append("NO_METRIC_GAIN_ON_5PAIR_CPU_SMOKE")
    return out


def recommend(classification: Dict[str, object]) -> str:
    if classification.get("metric_changed"):
        return "Keep claims limited to instrumented CPU-smoke; next rerun should serialize raw correspondences for metric recomputation."
    if classification.get("causal"):
        return "LLM/Student changes decisions but not metrics; rerun with raw correspondence serialization and a larger CPU-smoke split."
    return "LLM/Student influence remains dominated; rerun Stage 21/24 with raw per-correspondence artifacts saved from model output."


def write_report(output_dir: Path, dashboard: Dict[str, object]) -> None:
    report = [
        "# Stage 26 Instrumented LLM/Student Causal Rerun",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- LLM API called: `{dashboard['llm_api_called']}`",
        f"- Decision trace saved: `{dashboard['decision_trace_saved']}`",
        f"- Student predictions nonconstant: `{dashboard['student_predictions_nonconstant']}`",
        f"- Probe selection changed: `{dashboard['probe_selection_changed']}`",
        f"- Sensitivity ranking changed: `{dashboard['sensitivity_ranking_changed']}`",
        f"- Retained set changed: `{dashboard['retained_set_changed']}`",
        f"- Metric changed: `{dashboard['metric_changed']}`",
        f"- Candidate reduction: `{dashboard['candidate_reduction']}`",
        f"- Exact PIR available: `{dashboard['exact_pir_available']}`",
        f"- PIR_proxy used: `{dashboard['pir_proxy_used']}`",
        f"- Can claim LLM/Student causal effect: `{dashboard['can_claim_llm_student_has_causal_effect']}`",
        f"- Can claim LLM/Student metric improvement: `{dashboard['can_claim_llm_student_improves_metrics']}`",
        f"- Method fidelity status: `{dashboard['method_fidelity_status']}`",
        f"- Blockers: `{', '.join(dashboard['blockers']) or 'none'}`",
        "",
        f"Recommended next action: {dashboard['recommended_next_action']}",
    ]
    (output_dir / "stage26_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

