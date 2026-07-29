from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO_IMPORT_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_IMPORT_ROOT))

from experiments.fgap_stage34a.mot17_diffusion_forgetting import run_forgetting
from experiments.fgap_stage34a.mot17_full_fidelity_eval import classify_fidelity, run_final_eval
from experiments.fgap_stage34a.mot17_graph_summary_builder import build_graph_summaries, recover_split, write_csv
from experiments.fgap_stage34a.mot17_llm_teacher import load_api_key, run_llm_teacher, validate_summaries
from experiments.fgap_stage34a.mot17_sensitivity_measurement import measure_sensitivity
from experiments.fgap_stage34a.mot17_sensitivity_partition import run_partition
from experiments.fgap_stage34a.mot17_student_importance import train_student


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 34A MOT17 full-fidelity controlled integration.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--mot_root", required=True)
    parser.add_argument("--npy_root", required=True)
    parser.add_argument("--stage33a_dir", required=True)
    parser.add_argument("--outputs_dir", required=True)
    parser.add_argument("--recover_same_split", action="store_true")
    parser.add_argument("--build_graph_summaries", action="store_true")
    parser.add_argument("--run_llm_teacher", action="store_true")
    parser.add_argument("--train_student", action="store_true")
    parser.add_argument("--run_diffusion_forgetting", action="store_true")
    parser.add_argument("--run_measured_sensitivity", action="store_true")
    parser.add_argument("--run_partition", action="store_true")
    parser.add_argument("--run_final_eval", action="store_true")
    parser.add_argument("--classify_method_fidelity", action="store_true")
    parser.add_argument("--max_llm_cases", type=int, default=20)
    parser.add_argument("--max_usd", type=float, default=0.10)
    parser.add_argument("--api_key_file", default="api")
    parser.add_argument("--strict_no_fabrication", action="store_true")
    parser.add_argument("--strict_no_tuning", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    stage33a_dir = (repo_root / args.stage33a_dir).resolve()
    outputs_dir = (repo_root / args.outputs_dir).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    blockers: List[str] = []

    split = {}
    if args.recover_same_split:
        split = recover_split(stage33a_dir, output_dir / "stage34a_a_split")
        if not split.get("same_split_verified"):
            blockers.append("MOT17_SAME_SPLIT_NOT_VERIFIED")

    summaries: List[Dict[str, object]] = []
    if args.build_graph_summaries:
        summaries = build_graph_summaries(outputs_dir, args.max_llm_cases, output_dir / "stage34a_b_graph_summaries")
        if not summaries:
            blockers.append("MOT17_GRAPH_SUMMARIES_MISSING")
    validation_rows, validation_passed = validate_summaries(summaries)
    write_csv(output_dir / "stage34a_b_graph_summaries" / "prompt_validation.csv", validation_rows)
    if not validation_passed:
        blockers.append("MOT17_GRAPH_SUMMARY_LEAKAGE_BLOCKED")

    api_status = load_api_key(repo_root, args.api_key_file)
    teacher = {"llm_teacher_used": False, "parse_success": 0.0, "llm_cost": 0.0, "labels": [], "blockers": []}
    if args.run_llm_teacher and validation_passed:
        teacher = run_llm_teacher(summaries, output_dir / "stage34a_c_llm_teacher", args.max_usd)
        blockers.extend(str(b) for b in teacher.get("blockers", []))
    elif args.run_llm_teacher:
        blockers.append("MOT17_LLM_TEACHER_SKIPPED_DUE_PROMPT_LEAKAGE")

    student = {"student_trained": False, "predictions_nonconstant": False, "predictions": [], "blockers": []}
    if args.train_student:
        student = train_student(summaries, list(teacher.get("labels", [])), output_dir / "stage34a_d_student")
        blockers.extend(str(b) for b in student.get("blockers", []))

    forgetting = {"diffusion_forgetting_used": False, "edge_forgetting_used": False, "node_rows": [], "edge_rows": []}
    if args.run_diffusion_forgetting and student.get("student_trained"):
        forgetting = run_forgetting(summaries, list(student.get("predictions", [])), output_dir / "stage34a_e_forgetting")
    elif args.run_diffusion_forgetting:
        blockers.append("MOT17_FORGETTING_BLOCKED_STUDENT_NOT_READY")

    sensitivity = {"measured_sensitivity_used": False, "node_sensitivity": [], "edge_sensitivity": []}
    if args.run_measured_sensitivity and forgetting.get("diffusion_forgetting_used"):
        sensitivity = measure_sensitivity(summaries, forgetting, output_dir / "stage34a_f_sensitivity")
    elif args.run_measured_sensitivity:
        blockers.append("MOT17_SENSITIVITY_BLOCKED_FORGETTING_NOT_READY")

    partition = {"sensitivity_partition_used": False, "selected_config": {}, "grid": []}
    if args.run_partition and sensitivity.get("measured_sensitivity_used"):
        partition = run_partition(summaries, list(student.get("predictions", [])), sensitivity, output_dir / "stage34a_g_partition")
    elif args.run_partition:
        blockers.append("MOT17_PARTITION_BLOCKED_SENSITIVITY_NOT_READY")

    eval_result = {}
    if args.run_final_eval:
        eval_result = run_final_eval(stage33a_dir, partition, output_dir / "stage34a_h_eval")
        blockers.extend(str(b) for b in eval_result.get("blockers", []))

    components = {
        "llm_teacher_used": bool(teacher.get("llm_teacher_used")),
        "student_trained": bool(student.get("student_trained")),
        "diffusion_forgetting_used": bool(forgetting.get("diffusion_forgetting_used")),
        "edge_forgetting_used": bool(forgetting.get("edge_forgetting_used")),
        "measured_sensitivity_used": bool(sensitivity.get("measured_sensitivity_used")),
        "sensitivity_partition_used": bool(partition.get("sensitivity_partition_used")),
    }
    fidelity = "NOT_CLASSIFIED"
    if args.classify_method_fidelity:
        fidelity = classify_fidelity(components, eval_result, output_dir / "stage34a_i_fidelity")

    protected = protected_diff_status(repo_root)
    dashboard = {
        "protected_source_diff": protected,
        "same_split_verified": bool(split.get("same_split_verified")),
        "api_key_file_found": bool(api_status.get("key_file_found")),
        "api_key_loaded": bool(api_status.get("key_loaded")),
        "api_gitignored": bool(api_status.get("api_gitignored")),
        "llm_teacher_used": bool(teacher.get("llm_teacher_used")),
        "llm_parse_success": teacher.get("parse_success", 0.0),
        "llm_cost": teacher.get("llm_cost", 0.0),
        "student_trained": bool(student.get("student_trained")),
        "student_predictions_nonconstant": bool(student.get("predictions_nonconstant")),
        "diffusion_forgetting_used": bool(forgetting.get("diffusion_forgetting_used")),
        "edge_forgetting_used": bool(forgetting.get("edge_forgetting_used")),
        "measured_sensitivity_used": bool(sensitivity.get("measured_sensitivity_used")),
        "sensitivity_partition_used": bool(partition.get("sensitivity_partition_used")),
        "baseline_metrics": eval_result.get("baseline_metrics", {}),
        "stage33a_metrics": eval_result.get("stage33a_metrics", {}),
        "full_fidelity_mot17_metrics": eval_result.get("full_fidelity_metrics", {}),
        "confidence_top_p_metrics": eval_result.get("confidence_top_p_metrics", {}),
        "random_metrics": eval_result.get("random_metrics", {}),
        "candidate_reduction": eval_result.get("candidate_reduction", partition.get("selected_config", {}).get("candidate_reduction", 0.0)),
        "missing_mot_metrics": [
            "HOTA/DetA/AssA/LocA=TOOL_UNAVAILABLE",
            "MT/ML=NOT_EMITTED_BY_CONTROLLED_EVAL",
            "full_fidelity_MOTA_IDF1=BLOCKED_FULL_FIDELITY_TRACKING_OUTPUT_NOT_GENERATED",
        ],
        "method_fidelity_status": fidelity,
        "can_claim_mot17_full_fidelity_controlled": fidelity == "FULL_FIDELITY_MOT17_CONTROLLED",
        "can_claim_metric_improvement_over_stage33a": False,
        "blockers": sorted(set(b for b in blockers if b)),
        "recommended_next_action": recommended_next_action(blockers),
    }
    (output_dir / "stage34a_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    write_stage_report(output_dir / "stage34a_report.md", dashboard)


def protected_diff_status(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "diff", "--", "GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"],
        cwd=str(repo_root),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        return f"UNKNOWN: {proc.stderr.strip()}"
    return "CLEAN" if not proc.stdout.strip() else "DIRTY"


def recommended_next_action(blockers: List[str]) -> str:
    if "BLOCKED_FULL_FIDELITY_TRACKING_OUTPUT_NOT_GENERATED" in blockers:
        return "Implement a non-protected MOT controlled result emitter for retained associations, then recompute full-fidelity MOTA/IDF1 on the same split."
    if blockers:
        return "Resolve Stage 34A blockers before using MOT17 as full-fidelity method evidence."
    return "Patch the final ledger with Stage 34A full-fidelity MOT controlled evidence."


def write_stage_report(path: Path, dashboard: Dict[str, object]) -> None:
    lines = [
        "# Stage 34A MOT17 Full-Fidelity Controlled Integration",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- Same split verified: `{dashboard['same_split_verified']}`",
        f"- LLM teacher used: `{dashboard['llm_teacher_used']}`",
        f"- Student trained: `{dashboard['student_trained']}`",
        f"- Diffusion forgetting used: `{dashboard['diffusion_forgetting_used']}`",
        f"- Edge forgetting used: `{dashboard['edge_forgetting_used']}`",
        f"- Measured sensitivity used: `{dashboard['measured_sensitivity_used']}`",
        f"- Sensitivity partition used: `{dashboard['sensitivity_partition_used']}`",
        f"- Method fidelity status: `{dashboard['method_fidelity_status']}`",
        f"- Full-fidelity controlled claim supported: `{dashboard['can_claim_mot17_full_fidelity_controlled']}`",
        f"- Blockers: `{', '.join(dashboard['blockers']) if dashboard['blockers'] else 'none'}`",
        "",
        "## Metrics",
        "",
        f"- Baseline: `{json.dumps(dashboard['baseline_metrics'], sort_keys=True)}`",
        f"- Stage33A: `{json.dumps(dashboard['stage33a_metrics'], sort_keys=True)}`",
        f"- Full-fidelity: `{json.dumps(dashboard['full_fidelity_mot17_metrics'], sort_keys=True)}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

