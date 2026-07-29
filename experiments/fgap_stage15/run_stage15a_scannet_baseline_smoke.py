import argparse
import os
import shutil
import subprocess
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage15.loftr_quadtree_smoke_adapter import expected_checkpoint_rows, help_check, inspect_repo
from experiments.fgap_stage15.scannet_baseline_metric_adapter import blocked_summary, evaluate_superglue_selected, load_selected_pair_ids, metadata_map
from experiments.fgap_stage15.scannet_baseline_smoke import read_json, write_csv, write_json, write_text


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def protected_diff(repo_root: str) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=repo_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.stdout.strip()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", default=".")
    p.add_argument("--scannet_baseline_root", default="external/scannet_baselines")
    p.add_argument("--superglue_root", default="external/SuperGluePretrainedNetwork")
    p.add_argument("--image_root", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_images")
    p.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    p.add_argument("--selected_pairs", default="outputs/fgap_stage8ij_scannet_recovery/stage8i_d_valid_pairs/selected_3pair_ids.txt")
    p.add_argument("--metric_convention", default="outputs/fgap_stage8ij_scannet_recovery/stage8i_c_convention_search/best_convention.json")
    p.add_argument("--superglue_npz_dir", default="outputs/fgap_stage4c_scannet_mini/superglue_npz")
    p.add_argument("--stage11d_dir", default="outputs/fgap_stage11d_anchor_preserving_sg")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", default="outputs/fgap_stage15a_scannet_baseline_smoke")
    return p.parse_args()


def main():
    args = parse_args()
    args.repo_root = os.path.abspath(args.repo_root)
    os.makedirs(args.output_dir, exist_ok=True)
    diff = protected_diff(args.repo_root)
    protected_status = "DIRTY" if diff else "CLEAN"
    write_text(os.path.join(args.output_dir, "protected_source_diff_stage15a.txt"), diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    if diff:
        raise SystemExit("Protected source diff is non-empty; stopping.")

    base_root = os.path.join(args.repo_root, args.scannet_baseline_root)
    repo_paths = {
        "SuperGluePretrainedNetwork": os.path.join(base_root, "SuperGluePretrainedNetwork"),
        "LoFTR": os.path.join(base_root, "LoFTR"),
        "QuadTreeAttention": os.path.join(base_root, "QuadTreeAttention"),
    }
    inspect_dir = os.path.join(args.output_dir, "stage15a_repo_inspection")
    repo_rows, import_rows, checkpoint_rows = [], [], []
    for name, path in repo_paths.items():
        info = inspect_repo(path)
        repo_rows.append({"repo": name, **info})
        checkpoint_rows.extend(expected_checkpoint_rows(name, info))
        scripts = str(info.get("main_scripts", "")).split(";")
        script = next((s for s in scripts if s.endswith(".py")), "")
        help_result = help_check(path, script) if script else {"script": "", "help_works": False, "notes": "no candidate script"}
        import_rows.append({"repo": name, **help_result})
    write_csv(os.path.join(inspect_dir, "repo_inspection.csv"), repo_rows)
    write_csv(os.path.join(inspect_dir, "repo_import_check.csv"), import_rows)
    write_csv(os.path.join(inspect_dir, "expected_checkpoints.csv"), checkpoint_rows)
    write_text(os.path.join(inspect_dir, "repo_inspection_report.md"), f"Inspected {len(repo_rows)} cloned ScanNet baseline repositories.\n")

    pair_ids = load_selected_pair_ids(args.selected_pairs)
    metas = metadata_map(args.pair_list)
    prep_dir = os.path.join(args.output_dir, "stage15a_pair_preparation")
    pair_rows = []
    pair_file_dir = os.path.join(prep_dir, "baseline_pair_files")
    os.makedirs(pair_file_dir, exist_ok=True)
    sg_pair_file = os.path.join(pair_file_dir, "selected_pairs_superglue.txt")
    with open(sg_pair_file, "w", encoding="utf-8", newline="\n") as f:
        for pid in pair_ids:
            meta = metas[pid]
            f.write(f"{meta.image0} {meta.image1}\n")
            pair_rows.append({"pair_id": pid, "image0": meta.image0, "image1": meta.image1, "superglue_pair_file": sg_pair_file})
    write_csv(os.path.join(prep_dir, "selected_pairs_resolved.csv"), pair_rows)
    write_text(os.path.join(prep_dir, "pair_preparation_report.md"), f"Prepared {len(pair_rows)} selected ScanNet-mini pairs for baseline smoke.\n")

    smoke_dir = os.path.join(args.output_dir, "stage15a_baseline_smoke")
    sg_rows, sg_summary = evaluate_superglue_selected(pair_ids, args.pair_list, args.image_root, args.superglue_root, args.superglue_npz_dir)
    write_csv(os.path.join(smoke_dir, "superglue_smoke_metrics.csv"), sg_rows)
    loftr_info = next(r for r in repo_rows if r["repo"] == "LoFTR")
    quad_info = next(r for r in repo_rows if r["repo"] == "QuadTreeAttention")
    loftr_summary = blocked_summary("LoFTR baseline", "BLOCKED_MISSING_CHECKPOINT" if not loftr_info["checkpoint_available"] else "BLOCKED_NOT_EXECUTED_IN_STAGE15A")
    quad_summary = blocked_summary("QuadTree/LoFTR baseline", "BLOCKED_MISSING_CHECKPOINT" if not quad_info["checkpoint_available"] else "BLOCKED_NOT_EXECUTED_IN_STAGE15A")
    write_csv(os.path.join(smoke_dir, "loftr_smoke_metrics.csv"), [loftr_summary])
    write_csv(os.path.join(smoke_dir, "quadtree_smoke_metrics.csv"), [quad_summary])
    write_csv(os.path.join(smoke_dir, "baseline_smoke_summary.csv"), [sg_summary, loftr_summary, quad_summary])
    write_text(
        os.path.join(smoke_dir, "baseline_smoke_report.md"),
        "\n".join(
            [
                "# ScanNet Baseline Smoke",
                "",
                f"- SuperGlue smoke run on {len(pair_ids)} selected pairs.",
                f"- LoFTR status: {loftr_summary['status']}",
                f"- QuadTree status: {quad_summary['status']}",
                "",
            ]
        ),
    )

    stage11d = read_json(os.path.join(args.stage11d_dir, "stage11d_dashboard.json"), {})
    fap = stage11d.get("anchor_auc_priority_metrics", {})
    comp_dir = os.path.join(args.output_dir, "stage15a_comparison")
    comparison = {
        "pair_set": "selected_3pair_superglue_smoke_vs_stage11d_heldout6",
        "directly_comparable": False,
        "reason": "SuperGlue smoke uses selected 3 tune pairs; Stage 11D metrics are held-out 6 pairs.",
        "superglue_AUC@5": sg_summary.get("AUC@5"),
        "superglue_AUC@10": sg_summary.get("AUC@10"),
        "superglue_AUC@20": sg_summary.get("AUC@20"),
        "superglue_P": sg_summary.get("P"),
        "superglue_MS": sg_summary.get("MS"),
        "fapmatcher_sg_AUC@5": fap.get("AUC@5"),
        "fapmatcher_sg_AUC@10": fap.get("AUC@10"),
        "fapmatcher_sg_AUC@20": fap.get("AUC@20"),
        "fapmatcher_sg_P": fap.get("P"),
        "fapmatcher_sg_MS": fap.get("MS"),
    }
    write_csv(os.path.join(comp_dir, "baseline_vs_fapmatcher_sg.csv"), [comparison])
    write_text(os.path.join(comp_dir, "comparison_report.md"), "SuperGlue smoke and Stage 11D FAPMatcher-SG are not directly comparable because the pair sets differ.\n")

    decision_dir = os.path.join(args.output_dir, "stage15a_decision")
    checkpoint_needed = bool((not loftr_info["checkpoint_available"]) or (not quad_info["checkpoint_available"]))
    if checkpoint_needed:
        classification = "CHECKPOINT_APPROVAL_REQUIRED"
        next_action = "Approve/download LoFTR indoor and QuadTree/LoFTR ScanNet checkpoints, then run Stage 15B baseline smoke."
    else:
        classification = "SCANNET_BASELINE_SMOKE_AVAILABLE"
        next_action = "Run LoFTR/QuadTree baseline smoke on the selected 3 pairs."
    decision = {
        "classification": classification,
        "next_action": next_action,
        "superglue_smoke_run": True,
        "loftr_smoke_run": False,
        "quadtree_smoke_run": False,
        "checkpoint_approval_needed": checkpoint_needed,
        "dependency_setup_needed": False,
    }
    write_json(os.path.join(decision_dir, "next_step_decision.json"), decision)
    write_text(os.path.join(decision_dir, "next_step_decision.md"), "\n".join([f"- {k}: {v}" for k, v in decision.items()]) + "\n")

    dashboard = {
        "protected_source_diff": protected_status,
        "mot_skipped": True,
        "threedmatch_skipped": True,
        "superglue_available": True,
        "loftr_code_available": os.path.exists(repo_paths["LoFTR"]),
        "loftr_checkpoint_available": bool(loftr_info["checkpoint_available"]),
        "loftr_smoke_run": False,
        "loftr_smoke_metrics": loftr_summary,
        "quadtree_code_available": os.path.exists(repo_paths["QuadTreeAttention"]),
        "quadtree_checkpoint_available": bool(quad_info["checkpoint_available"]),
        "quadtree_smoke_run": False,
        "quadtree_smoke_metrics": quad_summary,
        "strongest_available_scannet_baseline": "SuperGlue baseline smoke",
        "superglue_smoke_metrics": sg_summary,
        "fapmatcher_sg_comparison_available": False,
        "checkpoint_approval_needed": checkpoint_needed,
        "dependency_setup_needed": False,
        "next_recommended_action": next_action,
    }
    write_json(os.path.join(args.output_dir, "stage15a_dashboard.json"), dashboard)
    report = ["# Stage 15A ScanNet Baseline Smoke Report", ""]
    for key, value in dashboard.items():
        report.append(f"- {key}: {value}")
    write_text(os.path.join(args.output_dir, "stage15a_report.md"), "\n".join(report) + "\n")
    print("STAGE15A_STATUS: COMPLETE")
    print(f"protected source diff: {protected_status}")
    print(f"SuperGlue AUC@20: {sg_summary.get('AUC@20')}")
    print(f"LoFTR status: {loftr_summary['status']}")
    print(f"QuadTree status: {quad_summary['status']}")
    print(f"decision: {classification}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
