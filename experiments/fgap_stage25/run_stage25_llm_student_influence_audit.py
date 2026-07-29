from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

REPO_IMPORT_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_IMPORT_ROOT))

from experiments.fgap_stage25.fapmatcher_llm_integration_fix import apply_minimal_fix, evaluate_stage25  # noqa: E402
from experiments.fgap_stage25.llm_student_influence_audit import (  # noqa: E402
    audit_partition,
    audit_probe_selection,
    audit_sensitivity,
    compare_importance,
    protected_source_diff,
    validate_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 25 LLM/Student influence audit and integration fix.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--stage20f_dir", required=True)
    parser.add_argument("--stage21_dir", required=True)
    parser.add_argument("--stage22_dir", required=True)
    parser.add_argument("--stage24_dir", required=True)
    parser.add_argument("--packed_data_dir", required=True)
    parser.add_argument("--threedmatch_manifest", required=True)
    parser.add_argument("--threedmatch_data_root", required=True)
    parser.add_argument("--validate_artifacts", action="store_true")
    parser.add_argument("--compare_importance", action="store_true")
    parser.add_argument("--audit_probe_selection", action="store_true")
    parser.add_argument("--audit_sensitivity", action="store_true")
    parser.add_argument("--audit_partition", action="store_true")
    parser.add_argument("--apply_minimal_integration_fix_if_needed", action="store_true")
    parser.add_argument("--rerun_eval", action="store_true")
    parser.add_argument("--compare_stage21_stage24_stage25", action="store_true")
    parser.add_argument("--max_pairs", type=int, default=5)
    parser.add_argument("--skip_cuda", action="store_true")
    parser.add_argument("--skip_scannet", action="store_true")
    parser.add_argument("--skip_mot17", action="store_true")
    parser.add_argument("--strict_no_fallback", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    stage21_dir = (repo_root / args.stage21_dir).resolve()
    stage24_dir = (repo_root / args.stage24_dir).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    validation: Dict[str, object] = {}
    if args.validate_artifacts:
        validation = validate_artifacts(repo_root, stage21_dir, stage24_dir, output_dir / "stage25a_artifact_validation")

    importance: Dict[str, object] = {}
    if args.compare_importance:
        importance = compare_importance(stage21_dir, validation.get("parsed_labels", []), output_dir / "stage25b_importance_comparison")

    probe: Dict[str, object] = {}
    if args.audit_probe_selection:
        probe = audit_probe_selection(stage21_dir, stage24_dir, output_dir / "stage25c_probe_selection")

    sensitivity: Dict[str, object] = {}
    if args.audit_sensitivity:
        sensitivity = audit_sensitivity(stage21_dir, stage24_dir, output_dir / "stage25d_sensitivity_audit")

    partition: Dict[str, object] = {}
    if args.audit_partition:
        partition = audit_partition(stage21_dir, stage24_dir, output_dir / "stage25e_partition_audit")

    needs_fix = bool(
        validation.get("student_prediction_nonconstant")
        and not (probe.get("probe_selection_changed") or sensitivity.get("sensitivity_changed") or partition.get("retained_set_changed"))
    )
    fix: Dict[str, object] = {}
    if args.apply_minimal_integration_fix_if_needed and needs_fix:
        fix = apply_minimal_fix(stage21_dir, stage24_dir, output_dir / "stage25f_integration_fix")
    elif args.apply_minimal_integration_fix_if_needed:
        fix = {"integration_fix_applied": False, "selected_fix_config": {}}

    eval_result: Dict[str, object] = {}
    if args.rerun_eval:
        eval_result = evaluate_stage25(stage21_dir, stage24_dir, fix, output_dir / "stage25g_eval")

    stage21_dash = json.loads((stage21_dir / "stage21_dashboard.json").read_text(encoding="utf-8"))
    stage24_dash = json.loads((stage24_dir / "stage24_dashboard.json").read_text(encoding="utf-8"))
    stage25_metrics = eval_result.get("stage25_metrics", {})
    causal = bool(
        validation.get("student_prediction_nonconstant")
        and (probe.get("probe_selection_changed") or sensitivity.get("sensitivity_changed") or partition.get("retained_set_changed"))
    )
    blockers: List[str] = []
    if not validation.get("llm_labels_valid"):
        blockers.append("LLM_LABELS_INVALID_OR_MISSING")
    if not validation.get("student_prediction_nonconstant"):
        blockers.append("BLOCKED_STUDENT_NO_SIGNAL")
    if not causal:
        blockers.append("LLM_STUDENT_CAUSAL_EFFECT_NOT_ESTABLISHED")

    dashboard = {
        "protected_source_diff": protected_source_diff(repo_root),
        "llm_teacher_used": stage24_dash.get("llm_teacher_used", False),
        "student_trained": stage24_dash.get("student_trained", False),
        "student_prediction_nonconstant": validation.get("student_prediction_nonconstant", False),
        "importance_distinct_from_stage21": importance.get("importance_distinct", False),
        "probe_selection_changed": probe.get("probe_selection_changed", False),
        "sensitivity_changed": sensitivity.get("sensitivity_changed", False),
        "retained_set_changed": partition.get("retained_set_changed", False),
        "integration_fix_applied": fix.get("integration_fix_applied", False),
        "selected_fix_config": fix.get("selected_fix_config", {}),
        "baseline_metrics": stage21_dash.get("geotransformer_baseline_metrics", {}),
        "stage21_metrics": stage21_dash.get("fapmatcher_geotransformer_metrics", {}),
        "stage24_metrics": stage24_dash.get("stage24_fapmatcher_metrics", {}),
        "stage25_metrics": stage25_metrics,
        "confidence_top_p_metrics": stage21_dash.get("confidence_top_p_metrics", {}),
        "random_pruning_metrics": stage21_dash.get("random_pruning_metrics", {}),
        "candidate_reduction": stage25_metrics.get("candidate_reduction", 0.0) if stage25_metrics else 0.0,
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "method_fidelity_status": "FULLER_FIDELITY_CPU_SMOKE_FAPMATCHER_INFLUENCE_AUDITED",
        "can_claim_llm_student_has_causal_effect": causal,
        "can_claim_improvement_over_stage24": eval_result.get("improvement_over_stage24", False),
        "blockers": blockers,
        "recommended_next_action": recommend(causal, eval_result.get("improvement_over_stage24", False)),
    }
    (output_dir / "stage25_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    write_report(output_dir, dashboard)


def recommend(causal: bool, improved: bool) -> str:
    if improved:
        return "Report Stage 25 as CPU-smoke LLM/Student integration-fix evidence only; do not claim official 3DMatch benchmark."
    if causal:
        return "LLM/Student affects the decision path, but no metric gain is shown; inspect larger CPU-smoke split before claims."
    return "LLM/Student labels are valid but causal effect is not established from saved artifacts; next step is to save per-node probes/sensitivity/retained sets in a real rerun."


def write_report(output_dir: Path, dashboard: Dict[str, object]) -> None:
    report = [
        "# Stage 25 LLM/Student Influence Audit",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- LLM teacher used: `{dashboard['llm_teacher_used']}`",
        f"- Student trained: `{dashboard['student_trained']}`",
        f"- Student predictions nonconstant: `{dashboard['student_prediction_nonconstant']}`",
        f"- Importance distinct from Stage 21: `{dashboard['importance_distinct_from_stage21']}`",
        f"- Probe selection changed: `{dashboard['probe_selection_changed']}`",
        f"- Sensitivity changed: `{dashboard['sensitivity_changed']}`",
        f"- Retained set changed: `{dashboard['retained_set_changed']}`",
        f"- Integration fix applied: `{dashboard['integration_fix_applied']}`",
        f"- Candidate reduction: `{dashboard['candidate_reduction']}`",
        f"- Exact PIR available: `{dashboard['exact_pir_available']}`",
        f"- PIR_proxy used: `{dashboard['pir_proxy_used']}`",
        f"- Method fidelity status: `{dashboard['method_fidelity_status']}`",
        f"- LLM/Student causal effect claim: `{dashboard['can_claim_llm_student_has_causal_effect']}`",
        f"- Improvement over Stage 24: `{dashboard['can_claim_improvement_over_stage24']}`",
        f"- Blockers: `{', '.join(dashboard['blockers']) or 'none'}`",
        "",
        f"Recommended next action: {dashboard['recommended_next_action']}",
    ]
    (output_dir / "stage25_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
