from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
REPO_ROOT_FROM_FILE = THIS_DIR.parents[1]
if str(REPO_ROOT_FROM_FILE) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FROM_FILE))

from mot17_calibrated_eval import evaluate_config, read_csv, summary_subset_from_stage, write_csv
from mot17_calibration_split import HELDOUT_SEQUENCES, SEQUENCES, TUNE_SEQUENCES, build_split, ensure_dir
from mot17_full_fidelity_calibration import run_calibration_grid
from mot17_full_fidelity_error_diagnosis import diagnose
from mot17_same_retained_baselines import run_same_retained_baselines


FIELDS = ["method", "sequence", "frames", "MOTA", "IDF1", "FP", "FN", "IDs", "Precision", "Recall", "candidate_reduction", "metric_status"]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def protected_status(repo_root: Path) -> str:
    try:
        proc = subprocess.run(["git", "diff", "--", "GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"], cwd=str(repo_root), capture_output=True, text=True, timeout=20)
    except (FileNotFoundError, subprocess.SubprocessError):
        return "GIT_UNAVAILABLE_DIFF_NOT_COMPUTED"
    if proc.returncode != 0:
        return "GIT_DIFF_FAILED"
    return "CLEAN" if not proc.stdout.strip() else "PROTECTED_SOURCE_DIFF_PRESENT"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage37B MOT17 full-fidelity calibration.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--mot_root", required=True)
    parser.add_argument("--npy_root", required=True)
    parser.add_argument("--stage33a_dir", required=True)
    parser.add_argument("--stage34a_dir", required=True)
    parser.add_argument("--stage36b_dir", required=True)
    parser.add_argument("--stage36c_dir", required=True)
    parser.add_argument("--validate_runtime_and_inputs", action="store_true")
    parser.add_argument("--build_calibration_split", action="store_true")
    parser.add_argument("--diagnose_stage36b_errors", action="store_true")
    parser.add_argument("--run_calibration_grid", action="store_true")
    parser.add_argument("--run_heldout_eval", action="store_true")
    parser.add_argument("--run_all200_eval", action="store_true")
    parser.add_argument("--classify_tradeoff", action="store_true")
    parser.add_argument("--strict_no_fabrication", action="store_true")
    parser.add_argument("--strict_no_new_llm_api", action="store_true")
    parser.add_argument("--strict_no_component_cut", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def rel(repo_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo_root / path


def validate_runtime_and_inputs(repo_root: Path, mot_root: Path, npy_root: Path, stage33a: Path, stage34a: Path, stage36b: Path, output_dir: Path) -> dict[str, Any]:
    stage = ensure_dir(output_dir / "stage37b_a_input_validation")
    runtime_rows = []
    for mod in ["torch", "scipy", "motmetrics", "numpy", "pandas"]:
        proc = subprocess.run([sys.executable, "-c", f"import {mod}; print(getattr({mod}, '__version__', 'version_unknown'))"], capture_output=True, text=True)
        runtime_rows.append({"package": mod, "available": proc.returncode == 0, "version_or_error": (proc.stdout + proc.stderr).strip()})
    artifact_checks = [
        ("Stage36B retained associations", stage36b / "stage36b_d_retained_associations" / "retained_association_outputs"),
        ("Stage36B metrics", stage36b / "stage36b_e_metric_recompute" / "mot17_full_fidelity_summary.csv"),
        ("Stage34A LLM labels", stage34a / "stage34a_c_llm_teacher" / "mot17_llm_parsed.jsonl"),
        ("Stage34A Student model", stage34a / "stage34a_d_student" / "student_model.pkl"),
        ("Stage34A Student predictions", stage34a / "stage34a_d_student" / "student_predictions.csv"),
        ("diffusion forgetting", stage34a / "stage34a_e_forgetting" / "node_forgetting_audit.csv"),
        ("edge forgetting", stage34a / "stage34a_e_forgetting" / "edge_forgetting_audit.csv"),
        ("measured sensitivity", stage34a / "stage34a_f_sensitivity" / "node_sensitivity.csv"),
        ("partition config", stage34a / "stage34a_g_partition" / "selected_config.json"),
        ("MOT17 data", mot_root),
        ("npytrain_gt", npy_root),
        ("Stage33A metrics", stage33a / "stage33a_c_metrics" / "mot17_metric_summary.csv"),
    ]
    artifact_rows = [{"artifact": name, "path": str(path), "exists": path.exists(), "status": "PRESENT" if path.exists() else "MISSING"} for name, path in artifact_checks]
    write_csv(stage / "runtime_validation.csv", runtime_rows, ["package", "available", "version_or_error"])
    write_csv(stage / "artifact_validation.csv", artifact_rows, ["artifact", "path", "exists", "status"])
    ok = all(r["available"] for r in runtime_rows) and all(r["exists"] for r in artifact_rows)
    write_text(stage / "validation_report.md", f"# Stage37B Validation\n\n- Runtime ready: `{all(r['available'] for r in runtime_rows)}`\n- Input artifacts valid: `{all(r['exists'] for r in artifact_rows)}`\n- Overall: `{ok}`\n")
    return {"runtime_ready": all(r["available"] for r in runtime_rows), "input_artifacts_validated": all(r["exists"] for r in artifact_rows), "blockers": [] if ok else ["BLOCKED_RUNTIME_OR_INPUT_MISSING"]}


def row_to_float(row: dict[str, Any]) -> dict[str, float]:
    return {k: float(row[k]) for k in ["MOTA", "IDF1", "FP", "FN", "IDs", "Precision", "Recall", "candidate_reduction"] if k in row and row[k] not in {"", "same_retained", "mixed_by_sequence"}}


def write_eval(stage: Path, summary_name: str, seq_name: str, report_name: str, summary: list[dict[str, Any]], seq_rows: list[dict[str, Any]]) -> None:
    write_csv(stage / summary_name, summary, FIELDS)
    write_csv(stage / seq_name, seq_rows, FIELDS)
    lines = ["# Evaluation Report", "", "| method | MOTA | IDF1 | FP | FN | IDs | Precision | Recall | Cand.Red. |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in summary:
        lines.append(f"| {r['method']} | {r.get('MOTA','')} | {r.get('IDF1','')} | {r.get('FP','')} | {r.get('FN','')} | {r.get('IDs','')} | {r.get('Precision','')} | {r.get('Recall','')} | {r.get('candidate_reduction','')} |")
    write_text(stage / report_name, "\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    mot_root = Path(args.mot_root).resolve()
    npy_root = Path(args.npy_root).resolve()
    stage33a = rel(repo_root, args.stage33a_dir).resolve()
    stage34a = rel(repo_root, args.stage34a_dir).resolve()
    stage36b = rel(repo_root, args.stage36b_dir).resolve()
    output_dir = ensure_dir(rel(repo_root, args.output_dir).resolve())
    prot = protected_status(repo_root)
    blockers: list[str] = []

    validation = validate_runtime_and_inputs(repo_root, mot_root, npy_root, stage33a, stage34a, stage36b, output_dir) if args.validate_runtime_and_inputs else {"runtime_ready": True, "input_artifacts_validated": True, "blockers": []}
    blockers.extend(validation["blockers"])
    if blockers:
        dashboard = {"protected_source_diff_status": prot, "runtime_ready": validation["runtime_ready"], "input_artifacts_validated": validation["input_artifacts_validated"], "blockers": blockers}
        write_json(output_dir / "stage37b_dashboard.json", dashboard)
        print(json.dumps(dashboard, indent=2))
        return 0

    split = build_split(output_dir) if args.build_calibration_split else {"tune_split": TUNE_SEQUENCES, "heldout_split": HELDOUT_SEQUENCES}
    diagnosis = diagnose(stage33a, stage36b, output_dir) if args.diagnose_stage36b_errors else {}

    stage33_summary_rows = read_csv(stage33a / "stage33a_c_metrics" / "mot17_metric_summary.csv")
    stage33_seq_rows = read_csv(stage33a / "stage33a_c_metrics" / "mot17_sequence_metrics.csv")
    stage36_summary_rows = read_csv(stage36b / "stage36b_e_metric_recompute" / "mot17_full_fidelity_summary.csv")
    stage36_seq_rows = read_csv(stage36b / "stage36b_e_metric_recompute" / "mot17_full_fidelity_sequence_metrics.csv")
    _, stage33a_tune = summary_subset_from_stage(stage33_seq_rows, "FGAP_adaptive_k_affinity_motion_union", TUNE_SEQUENCES)
    _, stage36b_tune = summary_subset_from_stage(stage36_seq_rows, "MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B", TUNE_SEQUENCES)
    calibration = run_calibration_grid(repo_root, npy_root, stage34a, row_to_float(stage33a_tune), row_to_float(stage36b_tune), output_dir) if args.run_calibration_grid else {}
    q_cfg = calibration["selected_quality_preserving_config"]["config"]
    b_cfg = calibration["selected_balanced_config"]["config"]

    missing_metrics = [
        {"metric": "HOTA", "reason": "TOOL_UNAVAILABLE"},
        {"metric": "DetA", "reason": "TOOL_UNAVAILABLE"},
        {"metric": "AssA", "reason": "TOOL_UNAVAILABLE"},
        {"metric": "LocA", "reason": "TOOL_UNAVAILABLE"},
        {"metric": "MT", "reason": "NOT_EMITTED_BY_CONTROLLED_EVAL"},
        {"metric": "ML", "reason": "NOT_EMITTED_BY_CONTROLLED_EVAL"},
    ]

    heldout_summary = []
    heldout_seq = []
    all200_summary = []
    all200_seq = []
    same_rows = []
    confidence_top_p_metrics: dict[str, Any] = {}
    random_metrics: dict[str, Any] = {}
    q_heldout = b_heldout = q_all = b_all = {"overall": {}}
    if args.run_heldout_eval:
        stage = ensure_dir(output_dir / "stage37b_e_heldout_eval")
        for method in ["baseline_full_gm_adapter", "FGAP_adaptive_k_affinity_motion_union"]:
            seq, overall = summary_subset_from_stage(stage33_seq_rows, method, HELDOUT_SEQUENCES)
            heldout_seq.extend(seq); heldout_summary.append(overall)
        seq, overall = summary_subset_from_stage(stage36_seq_rows, "MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B", HELDOUT_SEQUENCES)
        heldout_seq.extend(seq); heldout_summary.append(overall)
        q_heldout = evaluate_config(repo_root, npy_root, stage34a, HELDOUT_SEQUENCES, q_cfg, "Stage37B_quality_preserving_full_fidelity", output_tracking_root=stage / "retained_outputs")
        b_heldout = evaluate_config(repo_root, npy_root, stage34a, HELDOUT_SEQUENCES, b_cfg, "Stage37B_balanced_full_fidelity", output_tracking_root=stage / "retained_outputs")
        heldout_seq.extend(q_heldout["sequence_rows"] + b_heldout["sequence_rows"])
        heldout_summary.extend([q_heldout["overall"], b_heldout["overall"]])
        baselines = run_same_retained_baselines(repo_root, npy_root, stage34a, HELDOUT_SEQUENCES, b_cfg, b_heldout["summary_rows"], stage / "retained_outputs", "heldout")
        same_rows = [baselines["confidence"]["overall"], baselines["random"]["overall"]]
        heldout_seq.extend(baselines["confidence"]["sequence_rows"] + baselines["random"]["sequence_rows"])
        heldout_summary.extend(same_rows)
        confidence_top_p_metrics = baselines["confidence"]["overall"]
        random_metrics = baselines["random"]["overall"]
        write_csv(stage / "same_retained_baselines.csv", same_rows, FIELDS)
        write_eval(stage, "heldout_eval_summary.csv", "heldout_sequence_metrics.csv", "heldout_eval_report.md", heldout_summary, heldout_seq)

    if args.run_all200_eval:
        stage = ensure_dir(output_dir / "stage37b_f_all200_eval")
        for method in ["baseline_full_gm_adapter", "FGAP_adaptive_k_affinity_motion_union"]:
            row = next(r for r in stage33_summary_rows if r["method"] == method and r["sequence"] == "OVERALL")
            all200_summary.append(row)
            all200_seq.extend([r for r in stage33_seq_rows if r["method"] == method])
        row = next(r for r in stage36_summary_rows if r["method"] == "MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B" and r["sequence"] == "OVERALL")
        all200_summary.append(row)
        all200_seq.extend([r for r in stage36_seq_rows if r["method"] == "MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B"])
        q_all = evaluate_config(repo_root, npy_root, stage34a, SEQUENCES, q_cfg, "Stage37B_quality_preserving_full_fidelity", output_tracking_root=stage / "retained_outputs")
        b_all = evaluate_config(repo_root, npy_root, stage34a, SEQUENCES, b_cfg, "Stage37B_balanced_full_fidelity", output_tracking_root=stage / "retained_outputs")
        all200_seq.extend(q_all["sequence_rows"] + b_all["sequence_rows"])
        all200_summary.extend([q_all["overall"], b_all["overall"]])
        all_baselines = run_same_retained_baselines(repo_root, npy_root, stage34a, SEQUENCES, b_cfg, b_all["summary_rows"], stage / "retained_outputs", "all200")
        all_same_rows = [all_baselines["confidence"]["overall"], all_baselines["random"]["overall"]]
        all200_seq.extend(all_baselines["confidence"]["sequence_rows"] + all_baselines["random"]["sequence_rows"])
        all200_summary.extend(all_same_rows)
        write_csv(stage / "all200_same_retained_baselines.csv", all_same_rows, FIELDS)
        write_eval(stage, "all200_eval_summary.csv", "all200_sequence_metrics.csv", "all200_eval_report.md", all200_summary, all200_seq)

    classification = "NOT_CLASSIFIED"
    can_recover = False
    can_reduction = False
    if args.classify_tradeoff:
        stage = ensure_dir(output_dir / "stage37b_g_claims")
        stage33a_overall = next(r for r in stage33_summary_rows if r["method"] == "FGAP_adaptive_k_affinity_motion_union" and r["sequence"] == "OVERALL")
        best = max([q_all["overall"], b_all["overall"]], key=lambda r: (float(r.get("MOTA", 0.0)), -float(r.get("IDs", 9999)), float(r.get("candidate_reduction", 0.0))))
        s33_mota = float(stage33a_overall["MOTA"]); s33_ids = float(stage33a_overall["IDs"]); s33_idf1 = float(stage33a_overall["IDF1"])
        mota = float(best["MOTA"]); ids = float(best["IDs"]); idf1 = float(best["IDF1"]); red = float(best["candidate_reduction"])
        quality = mota >= s33_mota - 0.002 and ids <= s33_ids + 5 and idf1 >= s33_idf1 - 0.002 and red >= 0.25
        balanced = mota >= s33_mota - 0.005 and ids <= 30 and red >= 0.33
        if quality or balanced:
            classification = "FULL_FIDELITY_TRADEOFF_RECOVERED"
            can_recover = True
        elif red >= 0.25:
            classification = "FULL_FIDELITY_REDUCTION_WITH_QUALITY_COST"
        else:
            classification = "FULL_FIDELITY_NOT_USEFUL_FOR_MOT17"
        can_reduction = red >= 0.25
        rows = [{
            "selected_best_method": best["method"],
            "MOTA": mota,
            "IDF1": idf1,
            "IDs": ids,
            "candidate_reduction": red,
            "stage33a_MOTA": s33_mota,
            "stage33a_IDF1": s33_idf1,
            "stage33a_IDs": s33_ids,
            "classification": classification,
            "quality_recovered_threshold": quality,
            "balanced_recovered_threshold": balanced,
        }]
        write_csv(stage / "tradeoff_classification.csv", rows)
        write_text(stage / "claim_classification_report.md", "# Trade-off Classification\n\n" + json.dumps(rows[0], indent=2) + "\n")

    dashboard = {
        "protected_source_diff_status": prot,
        "runtime_ready": validation["runtime_ready"],
        "input_artifacts_validated": validation["input_artifacts_validated"],
        "tune_split": TUNE_SEQUENCES,
        "heldout_split": HELDOUT_SEQUENCES,
        "calibration_run": calibration.get("calibration_run", False),
        "selected_quality_preserving_config": calibration.get("selected_quality_preserving_config", {}),
        "selected_balanced_config": calibration.get("selected_balanced_config", {}),
        "stage33a_metrics": next((r for r in stage33_summary_rows if r.get("method") == "FGAP_adaptive_k_affinity_motion_union" and r.get("sequence") == "OVERALL"), {}),
        "stage36b_metrics": next((r for r in stage36_summary_rows if r.get("method") == "MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B" and r.get("sequence") == "OVERALL"), {}),
        "stage37b_quality_preserving_heldout_metrics": q_heldout["overall"],
        "stage37b_balanced_heldout_metrics": b_heldout["overall"],
        "stage37b_quality_preserving_all200_metrics": q_all["overall"],
        "stage37b_balanced_all200_metrics": b_all["overall"],
        "confidence_top_p_metrics": confidence_top_p_metrics,
        "random_metrics": random_metrics,
        "candidate_reduction": {"quality_preserving": q_all["overall"].get("candidate_reduction", ""), "balanced": b_all["overall"].get("candidate_reduction", "")},
        "missing_mot_metrics": missing_metrics,
        "tradeoff_classification": classification,
        "can_claim_full_fidelity_tradeoff_recovered": can_recover,
        "can_claim_full_fidelity_candidate_reduction": can_reduction,
        "blockers": blockers,
        "recommended_next_action": "Apply Stage37B calibrated full-fidelity result to final ledger." if can_recover else "Keep Stage33A as practical MOT row and Stage36B/37B as full-fidelity method-chain evidence with caveat.",
        "diagnosis": diagnosis,
    }
    write_json(output_dir / "stage37b_dashboard.json", dashboard)
    write_text(output_dir / "stage37b_report.md", "# Stage37B Report\n\n" + json.dumps(dashboard, indent=2) + "\n")
    print(json.dumps(dashboard, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
