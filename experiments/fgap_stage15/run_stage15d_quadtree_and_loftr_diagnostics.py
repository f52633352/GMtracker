import argparse
import os
import sys
from typing import Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage15.loftr_output_diagnostics import run_loftr_diagnostics
from experiments.fgap_stage15.quadtree_dependency_smoke import install_timm, run_import_check, run_quadtree_smoke
from experiments.fgap_stage15.scannet_baseline_metric_adapter import evaluate_superglue_selected, load_selected_pair_ids
from experiments.fgap_stage15.scannet_baseline_smoke import ensure_dir, read_json, write_csv, write_json, write_text


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def protected_diff_status() -> str:
    import subprocess

    proc = subprocess.run(["git", "diff", "--", *PROTECTED], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def blocked_summary(method: str, status: str) -> Dict[str, object]:
    return {"method": method, "status": status, "num_pairs": 0, "AUC@5": "NA", "AUC@10": "NA", "AUC@20": "NA", "P": "NA", "MS": "NA"}


def write_report(path: str, title: str, rows: List[Dict[str, object]]) -> None:
    lines = [f"# {title}", ""]
    for row in rows:
        lines.append(f"## {row.get('method', row.get('pair_id', 'row'))}")
        for key, value in row.items():
            if key != "method":
                lines.append(f"- {key}: `{value}`")
        lines.append("")
    write_text(path, "\n".join(lines))


def read_stage15c_summaries(stage15c_dir: str) -> List[Dict[str, object]]:
    import csv

    path = os.path.join(stage15c_dir, "stage15c_e_comparison", "same_pair_baseline_vs_fapmatcher_sg.csv")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", default=".")
    parser.add_argument("--scannet_baseline_root", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--pair_list", required=True)
    parser.add_argument("--selected_pairs", required=True)
    parser.add_argument("--metric_convention", required=True)
    parser.add_argument("--loftr_checkpoint", required=True)
    parser.add_argument("--quadtree_checkpoint", required=True)
    parser.add_argument("--stage15c_dir", required=True)
    parser.add_argument("--install_timm", action="store_true")
    parser.add_argument("--run_import_check", action="store_true")
    parser.add_argument("--diagnose_loftr", action="store_true")
    parser.add_argument("--run_quadtree_smoke", action="store_true")
    parser.add_argument("--run_same_pair_comparison", action="store_true")
    parser.add_argument("--skip_mot17", action="store_true")
    parser.add_argument("--skip_3dmatch", action="store_true")
    parser.add_argument("--strict_no_fallback", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    ensure_dir(args.output_dir)
    protected = protected_diff_status()
    pair_ids = load_selected_pair_ids(args.selected_pairs)
    convention = read_json(args.metric_convention, {})

    install_result = install_timm(args.output_dir, args.install_timm)
    import_ok, import_rows = run_import_check(args.output_dir)

    blockers: List[str] = []
    loftr_diag = {"checkpoint_load_status": "NOT_RUN", "reason_for_few_matches": "not_run"}
    corrected_summary = blocked_summary("LoFTR corrected", "NOT_RUN")
    corrected_rows: List[Dict[str, object]] = []
    if args.diagnose_loftr:
        try:
            loftr_diag, load_rows, prep_rows, threshold_rows, orientation_rows, match_rows, corrected_summary = run_loftr_diagnostics(pair_ids, args)
            stage = os.path.join(args.output_dir, "stage15d_b_loftr_diagnostics")
            write_csv(os.path.join(stage, "loftr_checkpoint_load_audit.csv"), load_rows)
            write_csv(os.path.join(stage, "loftr_preprocessing_audit.csv"), prep_rows)
            write_csv(os.path.join(stage, "loftr_threshold_sweep.csv"), threshold_rows)
            write_csv(os.path.join(stage, "loftr_pair_orientation_sweep.csv"), orientation_rows)
            write_csv(os.path.join(stage, "loftr_match_count_diagnostics.csv"), match_rows)
            write_text(
                os.path.join(stage, "loftr_diagnostics_report.md"),
                "# LoFTR Output Diagnostics\n\n"
                f"- checkpoint_load_status: `{loftr_diag.get('checkpoint_load_status')}`\n"
                f"- reason_for_few_matches: `{loftr_diag.get('reason_for_few_matches')}`\n"
                f"- best_setting: `{loftr_diag.get('best_setting')}`\n",
            )
        except Exception as exc:
            blockers.append(f"LOFTR_DIAGNOSTIC_FAILED:{type(exc).__name__}:{str(exc)[:300]}")
            loftr_diag = {"checkpoint_load_status": "FAIL", "reason_for_few_matches": repr(exc)}

    quadtree_rows: List[Dict[str, object]] = []
    quadtree_summary = blocked_summary("QuadTree/LoFTR indoor baseline", "NOT_RUN")
    if args.run_quadtree_smoke:
        if not import_ok:
            quadtree_summary = blocked_summary("QuadTree/LoFTR indoor baseline", "BLOCKED_DEPENDENCY")
            blockers.append("QUADTREE_BLOCKED_DEPENDENCY")
        else:
            try:
                quadtree_rows, quadtree_summary = run_quadtree_smoke(pair_ids, args)
            except Exception as exc:
                quadtree_summary = blocked_summary("QuadTree/LoFTR indoor baseline", f"BLOCKED_RUNTIME:{type(exc).__name__}:{str(exc)[:300]}")
                blockers.append(str(quadtree_summary["status"]))
    qstage = os.path.join(args.output_dir, "stage15d_c_quadtree_smoke")
    write_csv(os.path.join(qstage, "quadtree_smoke_pair_metrics.csv"), quadtree_rows)
    write_csv(os.path.join(qstage, "quadtree_smoke_summary.csv"), [quadtree_summary])
    write_report(os.path.join(qstage, "quadtree_smoke_report.md"), "Stage 15D QuadTree Smoke", [quadtree_summary])

    superglue_rows, superglue_summary = evaluate_superglue_selected(
        pair_ids,
        args.pair_list,
        args.image_root,
        os.path.join(args.scannet_baseline_root, "SuperGluePretrainedNetwork"),
        os.path.join("outputs", "fgap_stage4c_scannet_mini", "superglue_npz"),
        confidence_threshold=float(convention.get("confidence_threshold", 0.0) if isinstance(convention, dict) else 0.0),
    )
    stage15c_rows = read_stage15c_summaries(args.stage15c_dir)
    fap_summary = next((r for r in stage15c_rows if str(r.get("method")) == "FAPMatcher-SG Anchor-Preserving same3"), blocked_summary("FAPMatcher-SG Anchor-Preserving same3", "MISSING_STAGE15C"))
    comparison = [superglue_summary, corrected_summary, quadtree_summary, fap_summary]
    cstage = os.path.join(args.output_dir, "stage15d_d_same_pair_comparison")
    write_csv(os.path.join(cstage, "same_pair_method_summary.csv"), comparison)
    write_report(os.path.join(cstage, "same_pair_comparison_report.md"), "Stage 15D Same-Pair Comparison", comparison)

    valid_quadtree = bool(quadtree_rows)
    valid_loftr = corrected_summary.get("status", "") == "" or corrected_summary.get("num_pairs", 0) not in [0, "0"]
    if valid_quadtree or valid_loftr:
        status = "SCANNET_BASELINE_SMOKE_AVAILABLE"
        action = "Plan FAPMatcher integration into the strongest runnable LoFTR/QuadTree candidate graph."
    elif blockers:
        status = "BASELINE_SMOKE_BLOCKED"
        action = "Resolve listed runtime/dependency blockers, then rerun Stage 15D."
    else:
        status = "SUPERGLUE_BACKED_PATH_REMAINS_STRONGEST"
        action = "Use FAPMatcher-SG until LoFTR/QuadTree baseline output is corrected."
    dstage = os.path.join(args.output_dir, "stage15d_e_decision")
    decision = {"decision_status": status, "next_recommended_action": action, "blockers": blockers}
    write_json(os.path.join(dstage, "next_step_decision.json"), decision)
    write_text(os.path.join(dstage, "next_step_decision.md"), f"# Stage 15D Decision\n\n- decision_status: `{status}`\n- next_recommended_action: {action}\n- blockers: `{blockers}`\n")

    dashboard = {
        "protected_source_diff": protected,
        "timm_installed": bool(install_result.get("install_success")),
        "install_result": install_result,
        "import_check_pass": import_ok,
        "loftr_checkpoint_load_status": loftr_diag.get("checkpoint_load_status"),
        "loftr_reason_for_few_matches": loftr_diag.get("reason_for_few_matches"),
        "loftr_corrected_smoke_run": bool(valid_loftr),
        "loftr_corrected_metrics": corrected_summary,
        "quadtree_smoke_run": bool(quadtree_rows),
        "quadtree_metrics": quadtree_summary,
        "superglue_metrics": superglue_summary,
        "fapmatcher_sg_same3_metrics": fap_summary,
        "same_pair_comparison_available": True,
        "strongest_available_scannet_baseline": "QuadTree/LoFTR" if valid_quadtree else ("LoFTR corrected" if valid_loftr else "FAPMatcher-SG / SuperGlue-backed path"),
        "next_recommended_action": action,
        "blockers": blockers,
    }
    write_json(os.path.join(args.output_dir, "stage15d_dashboard.json"), dashboard)
    write_report(os.path.join(args.output_dir, "stage15d_report.md"), "Stage 15D Final Report", comparison)
    return 0 if not blockers else 1


if __name__ == "__main__":
    raise SystemExit(main())
