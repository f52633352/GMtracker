import argparse
import json
import os
import sys
from typing import Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage15.loftr_baseline_smoke import check_loftr_dependency, run_loftr_smoke_if_ready
from experiments.fgap_stage15.quadtree_baseline_smoke import check_quadtree_dependency, run_quadtree_smoke_if_ready
from experiments.fgap_stage15.scannet_baseline_metric_adapter import evaluate_superglue_selected, load_selected_pair_ids
from experiments.fgap_stage15.scannet_baseline_smoke import ensure_dir, read_json, write_csv, write_json, write_text
from experiments.fgap_stage15.scannet_checkpoint_downloader import resolve_and_download


def protected_diff_status() -> str:
    import subprocess

    proc = subprocess.run(
        ["git", "diff", "--", "GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def write_dependency_outputs(output_dir: str, rows: List[Dict[str, object]]) -> None:
    stage_dir = os.path.join(output_dir, "stage15b_b_dependency_check")
    write_csv(os.path.join(stage_dir, "dependency_check.csv"), rows)
    lines = ["# Stage 15B Dependency Blockers", ""]
    unique_missing = sorted(
        {
            item
            for row in rows
            for item in str(row.get("missing_imports", "")).replace(",", ";").split(";")
            if item
        }
    )
    for row in rows:
        lines.append(f"## {row['baseline']}")
        lines.append(f"- dependency_ready: `{row['dependency_ready']}`")
        lines.append(f"- checkpoint_ready: `{row['checkpoint_ready']}`")
        lines.append(f"- missing_imports: `{row['missing_imports']}`")
        lines.append(f"- blocker: `{row['blocker']}`")
        lines.append("")
    if unique_missing:
        lines.extend(
            [
                "## Suggested Isolated Setup",
                "Do not install these into the base environment without approval. Use a dedicated LoFTR/QuadTree environment.",
                "",
                "```powershell",
                "python -m pip install einops yacs kornia pytorch-lightning",
                "```",
                "",
                "If the cloned repository environment file is preferred, create a separate environment from the repo-provided file and rerun Stage 15B inside it.",
                "",
            ]
        )
    write_text(os.path.join(stage_dir, "dependency_blockers.md"), "\n".join(lines))


def find_stage11d_same_pair_metrics(stage11d_dir: str, selected_pair_ids: List[str]) -> tuple[bool, str]:
    candidates = [
        os.path.join(stage11d_dir, "stage11d_d_eval", "anchor_eval_pair_metrics.csv"),
        os.path.join(stage11d_dir, "stage11d_d_eval", "auc_pair_metrics.csv"),
        os.path.join(stage11d_dir, "stage11d_c_tune", "selected_config_pair_metrics.csv"),
    ]
    selected = set(selected_pair_ids)
    for path in candidates:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        if all(pid in text for pid in selected):
            return True, path
    return False, ""


def make_baseline_report(output_dir: str, summaries: List[Dict[str, object]]) -> None:
    lines = ["# Stage 15B Baseline Smoke Report", ""]
    for summary in summaries:
        lines.append(f"## {summary.get('method')}")
        for key in ["status", "num_pairs", "AUC@5", "AUC@10", "AUC@20", "P", "MS"]:
            if key in summary:
                lines.append(f"- {key}: `{summary[key]}`")
        lines.append("")
    write_text(os.path.join(output_dir, "stage15b_c_baseline_smoke", "baseline_smoke_report.md"), "\n".join(lines))


def make_comparison(output_dir: str, summaries: List[Dict[str, object]], same_pair_available: bool, same_pair_source: str) -> None:
    rows = []
    for summary in summaries:
        rows.append(
            {
                "method": summary.get("method"),
                "same_pair_with_fapmatcher_sg": same_pair_available,
                "fapmatcher_sg_source": same_pair_source,
                "AUC@5": summary.get("AUC@5"),
                "AUC@10": summary.get("AUC@10"),
                "AUC@20": summary.get("AUC@20"),
                "P": summary.get("P"),
                "MS": summary.get("MS"),
                "comparison_valid": same_pair_available,
                "notes": "" if same_pair_available else "No Stage 11D FAPMatcher-SG metrics were found for exactly the selected Stage 15B three-pair subset.",
            }
        )
    stage_dir = os.path.join(output_dir, "stage15b_d_comparison")
    write_csv(os.path.join(stage_dir, "same_pair_baseline_vs_fapmatcher_sg.csv"), rows)
    text = [
        "# Stage 15B Same-Pair Comparison",
        "",
        f"- same_pair_fapmatcher_sg_available: `{same_pair_available}`",
        f"- same_pair_source: `{same_pair_source or 'none'}`",
        "",
    ]
    if not same_pair_available:
        text.append("Stage 11D held-out metrics are not directly comparable to this selected three-pair smoke unless an exact same-pair file is available.")
    write_text(os.path.join(stage_dir, "comparison_report.md"), "\n".join(text))


def make_decision(output_dir: str, loftr_dep: Dict[str, object], quadtree_dep: Dict[str, object], checkpoint_results: List[object]) -> Dict[str, object]:
    loftr_downloaded = any(r.baseline == "LoFTR" and r.downloaded for r in checkpoint_results)
    quadtree_downloaded = any(r.baseline == "QuadTree/LoFTR" and r.downloaded for r in checkpoint_results)
    dependency_needed = not bool(loftr_dep.get("dependency_ready")) or not bool(quadtree_dep.get("dependency_ready"))
    if (loftr_downloaded or quadtree_downloaded) and dependency_needed:
        status = "DEPENDENCY_SETUP_REQUIRED"
        action = "Install missing Python dependencies in an isolated environment, then rerun Stage 15B smoke."
    elif not (loftr_downloaded or quadtree_downloaded):
        status = "CHECKPOINT_DOWNLOAD_BLOCKED"
        action = "Resolve blocked checkpoint download sources before rerunning baseline smoke."
    else:
        status = "SCANNET_BASELINE_SMOKE_AVAILABLE"
        action = "Run available baseline smoke and then plan FAPMatcher integration into that baseline candidate graph."
    obj = {
        "decision_status": status,
        "loftr_smoke_ready": bool(loftr_dep.get("smoke_ready")),
        "quadtree_smoke_ready": bool(quadtree_dep.get("smoke_ready")),
        "dependency_setup_needed": dependency_needed,
        "next_recommended_action": action,
    }
    stage_dir = os.path.join(output_dir, "stage15b_e_decision")
    write_json(os.path.join(stage_dir, "next_step_decision.json"), obj)
    write_text(
        os.path.join(stage_dir, "next_step_decision.md"),
        "# Stage 15B Next Step Decision\n\n"
        f"- decision_status: `{status}`\n"
        f"- loftr_smoke_ready: `{obj['loftr_smoke_ready']}`\n"
        f"- quadtree_smoke_ready: `{obj['quadtree_smoke_ready']}`\n"
        f"- dependency_setup_needed: `{dependency_needed}`\n"
        f"- next_recommended_action: {action}\n",
    )
    return obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", default=".")
    parser.add_argument("--scannet_baseline_root", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--pair_list", required=True)
    parser.add_argument("--selected_pairs", required=True)
    parser.add_argument("--metric_convention", required=True)
    parser.add_argument("--stage15a_dir", required=True)
    parser.add_argument("--stage11d_dir", required=True)
    parser.add_argument("--download_approved_checkpoints", action="store_true")
    parser.add_argument("--run_dependency_check", action="store_true")
    parser.add_argument("--run_available_smokes", action="store_true")
    parser.add_argument("--compare_fapmatcher_sg", action="store_true")
    parser.add_argument("--no_large_downloads_without_approval", action="store_true")
    parser.add_argument("--max_checkpoint_size_gb_without_approval", type=float, default=1.0)
    parser.add_argument("--skip_mot17", action="store_true")
    parser.add_argument("--skip_3dmatch", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    protected = protected_diff_status()
    pair_ids = load_selected_pair_ids(args.selected_pairs)
    convention = read_json(args.metric_convention, {})

    checkpoint_results = resolve_and_download(
        args.scannet_baseline_root,
        args.output_dir,
        args.max_checkpoint_size_gb_without_approval,
        args.download_approved_checkpoints,
    )
    result_by_baseline = {r.baseline: r for r in checkpoint_results}
    loftr_ckpt = result_by_baseline["LoFTR"].local_path
    quadtree_ckpt = result_by_baseline["QuadTree/LoFTR"].local_path

    loftr_repo = os.path.join(args.scannet_baseline_root, "LoFTR")
    quadtree_repo = os.path.join(args.scannet_baseline_root, "QuadTreeAttention")
    loftr_dep = check_loftr_dependency(loftr_repo, loftr_ckpt)
    quadtree_dep = check_quadtree_dependency(quadtree_repo, quadtree_ckpt)
    write_dependency_outputs(args.output_dir, [loftr_dep, quadtree_dep])

    smoke_dir = os.path.join(args.output_dir, "stage15b_c_baseline_smoke")
    sg_rows, sg_summary = evaluate_superglue_selected(
        pair_ids,
        args.pair_list,
        args.image_root,
        os.path.join(args.scannet_baseline_root, "SuperGluePretrainedNetwork"),
        os.path.join("outputs", "fgap_stage4c_scannet_mini", "superglue_npz"),
        confidence_threshold=float(convention.get("confidence_threshold", 0.0) if isinstance(convention, dict) else 0.0),
    )
    write_csv(os.path.join(smoke_dir, "superglue_smoke_metrics.csv"), sg_rows)

    loftr_rows, loftr_summary = run_loftr_smoke_if_ready(dependency=loftr_dep)
    quadtree_rows, quadtree_summary = run_quadtree_smoke_if_ready(dependency=quadtree_dep)
    if loftr_rows:
        write_csv(os.path.join(smoke_dir, "loftr_smoke_metrics.csv"), loftr_rows)
    if quadtree_rows:
        write_csv(os.path.join(smoke_dir, "quadtree_smoke_metrics.csv"), quadtree_rows)
    summaries = [sg_summary, loftr_summary, quadtree_summary]
    write_csv(os.path.join(smoke_dir, "baseline_smoke_summary.csv"), summaries)
    make_baseline_report(args.output_dir, summaries)

    same_pair_available, same_pair_source = find_stage11d_same_pair_metrics(args.stage11d_dir, pair_ids)
    if args.compare_fapmatcher_sg:
        make_comparison(args.output_dir, summaries, same_pair_available, same_pair_source)

    decision = make_decision(args.output_dir, loftr_dep, quadtree_dep, checkpoint_results)

    dashboard = {
        "protected_source_diff": protected,
        "loftr_checkpoint_downloaded": result_by_baseline["LoFTR"].downloaded,
        "loftr_checkpoint_path": loftr_ckpt,
        "loftr_dependency_ready": bool(loftr_dep.get("dependency_ready")),
        "loftr_smoke_run": bool(loftr_rows),
        "loftr_auc5": loftr_summary.get("AUC@5"),
        "loftr_auc10": loftr_summary.get("AUC@10"),
        "loftr_auc20": loftr_summary.get("AUC@20"),
        "loftr_P": loftr_summary.get("P"),
        "loftr_MS": loftr_summary.get("MS"),
        "quadtree_checkpoint_downloaded": result_by_baseline["QuadTree/LoFTR"].downloaded,
        "quadtree_checkpoint_path": quadtree_ckpt,
        "quadtree_dependency_ready": bool(quadtree_dep.get("dependency_ready")),
        "quadtree_smoke_run": bool(quadtree_rows),
        "quadtree_auc5": quadtree_summary.get("AUC@5"),
        "quadtree_auc10": quadtree_summary.get("AUC@10"),
        "quadtree_auc20": quadtree_summary.get("AUC@20"),
        "quadtree_P": quadtree_summary.get("P"),
        "quadtree_MS": quadtree_summary.get("MS"),
        "superglue_smoke_metrics": sg_summary,
        "fapmatcher_sg_same_pair_metrics_available": same_pair_available,
        "next_recommended_action": decision["next_recommended_action"],
        "blockers": [
            dep.get("blocker") for dep in [loftr_dep, quadtree_dep] if dep.get("blocker")
        ],
    }
    write_json(os.path.join(args.output_dir, "stage15b_dashboard.json"), dashboard)
    report_lines = [
        "# Stage 15B ScanNet Checkpoint Smoke",
        "",
        f"- protected_source_diff: `{protected}`",
        f"- LoFTR checkpoint: `{result_by_baseline['LoFTR'].status}` at `{loftr_ckpt}`",
        f"- QuadTree checkpoint: `{result_by_baseline['QuadTree/LoFTR'].status}` at `{quadtree_ckpt}`",
        f"- LoFTR dependency_ready: `{loftr_dep.get('dependency_ready')}`",
        f"- QuadTree dependency_ready: `{quadtree_dep.get('dependency_ready')}`",
        f"- SuperGlue smoke AUC@5/10/20: `{sg_summary.get('AUC@5')}` / `{sg_summary.get('AUC@10')}` / `{sg_summary.get('AUC@20')}`",
        f"- SuperGlue smoke P/MS: `{sg_summary.get('P')}` / `{sg_summary.get('MS')}`",
        f"- same-pair FAPMatcher-SG comparison available: `{same_pair_available}`",
        f"- next action: {decision['next_recommended_action']}",
    ]
    write_text(os.path.join(args.output_dir, "stage15b_report.md"), "\n".join(report_lines) + "\n")


if __name__ == "__main__":
    main()
