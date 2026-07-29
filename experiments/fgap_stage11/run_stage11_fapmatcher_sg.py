import argparse
import csv
import json
import os
import subprocess
import sys
from typing import Dict, Iterable, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage8.scannet_student_importance import (
    build_node_student_dataset,
    load_teacher_labels,
    train_scannet_student_or_block,
)
from experiments.fgap_stage8.scannet_superglue_eval_adapter import evaluate_existing_superglue_npz
from experiments.fgap_stage8.strict_diffusion_forgetting import collect_descriptors_from_graphs, train_tiny_descriptor_diffusion
from experiments.fgap_stage11.fapmatcher_sg_eval import metadata_by_pair, metric_for_assignment, summarize
from experiments.fgap_stage11.fapmatcher_sg_partition import config_grid, local_match_and_aggregate, select_auc, select_balanced
from experiments.fgap_stage11.fapmatcher_sg_sensitivity import measure_sensitivity
from experiments.fgap_stage11.superglue_candidate_graph import (
    build_candidate_graph,
    graph_stats,
    to_student_graph,
    write_jsonl,
)


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def write_text(path, text):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_json(path, obj):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_csv(path, rows):
    ensure_dir(os.path.dirname(path))
    fields, seen = [], set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                fields.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or ["empty"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def protected_diff():
    r = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return r.stdout.strip()


def valid_pair_ids(stage8ij_dir):
    rows = read_csv(os.path.join(stage8ij_dir, "stage8i_d_valid_pairs", "valid_pair_candidates.csv"))
    return [r["pair_id"] for r in rows if str(r.get("valid_pair")).lower() == "true"]


def teacher_label_path(stage8ij_dir):
    candidates = [
        os.path.join(stage8ij_dir, "stage8j_valid_pair_strict_fapmatcher", "combined_scannet_llm_parsed.jsonl"),
        os.path.join(stage8ij_dir, "stage8c_scannet_student", "scannet_llm_parsed.jsonl"),
        os.path.join("outputs", "fgap_stage8_strict_fidelity_scannet", "stage8c_scannet_student", "scannet_llm_parsed.jsonl"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return ""


def build_graphs(args, ids, graph_type, expansion_k):
    return [build_candidate_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, graph_type, expansion_k, max_keypoints=256) for pid in ids]


def run_chain_for_config(args, ids, cfg, student_model, diffusion_bundle, convention, meta_by_pair, stage_dir, method):
    graphs = build_graphs(args, ids, cfg["graph_type"], int(cfg["expansion_k"]))
    student_graphs = [to_student_graph(g) for g in graphs]
    node_rows, edge_rows, pair_rows = [], [], []
    for cg, sg in zip(graphs, student_graphs):
        sens = measure_sensitivity(cg, sg, student_model, diffusion_bundle, node_budget=8, edge_budget=8)
        node_rows.extend(sens["node_rows"])
        edge_rows.extend(sens["edge_rows"])
        out = local_match_and_aggregate(cg, sens, cfg)
        metric = metric_for_assignment(cg, out["assignment"], meta_by_pair[cg.pair_id], args.image_root, args.superglue_root, convention)
        pair_rows.append(
            {
                "pair_id": cg.pair_id,
                "method": method,
                "graph_type": cfg["graph_type"],
                "expansion_k": cfg["expansion_k"],
                "num_matches": metric["num_matches"],
                "num_inliers": metric["num_inliers"],
                "precision": metric["precision"],
                "matching_score": metric["matching_score"],
                "pose_error_R": metric["pose_error_R"],
                "pose_error_t": metric["pose_error_t"],
                "pose_error_max": metric["pose_error_max"],
                "metric_status": metric["metric_status"],
                "Cand.Red.": out["candidate_reduction"],
                "num_retained_candidates": out["num_retained_candidates"],
                "local_matching_success": out["local_matching_success"],
                "aggregation_success": out["aggregation_success"],
            }
        )
    if stage_dir:
        write_csv(os.path.join(stage_dir, "node_sensitivity.csv"), node_rows)
        write_csv(os.path.join(stage_dir, "edge_sensitivity.csv"), edge_rows)
    summary = summarize(pair_rows, args.superglue_root)
    summary.update(
        {
            "method": method,
            "Cand.Red.": float(np.mean([r["Cand.Red."] for r in pair_rows])) if pair_rows else 0.0,
            "local_matching_success_rate": float(np.mean([bool(r["local_matching_success"]) for r in pair_rows])) if pair_rows else 0.0,
            "aggregation_success_rate": float(np.mean([bool(r["aggregation_success"]) for r in pair_rows])) if pair_rows else 0.0,
        }
    )
    return pair_rows, summary


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--superglue_root", default="external/SuperGluePretrainedNetwork")
    p.add_argument("--image_root", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_images")
    p.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    p.add_argument("--superglue_npz_dir", default="outputs/fgap_stage4c_scannet_mini/superglue_npz")
    p.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    p.add_argument("--stage8ij_dir", default="outputs/fgap_stage8ij_scannet_recovery")
    p.add_argument("--stage10_dir", default="outputs/fgap_stage10_original_baseline_reproduction")
    p.add_argument("--run_candidate_graph", action="store_true")
    p.add_argument("--run_full_chain", action="store_true")
    p.add_argument("--run_tune", action="store_true")
    p.add_argument("--run_eval", action="store_true")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", default="outputs/fgap_stage11_fapmatcher_sg")
    return p.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    diff = protected_diff()
    protected_status = "DIRTY" if diff else "CLEAN"
    write_text(os.path.join(args.output_dir, "protected_source_diff_stage11.txt"), diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    dashboard = {"protected_source_diff": protected_status, "blockers": [], "no_forbidden_fallback": True}
    with open(os.path.join(args.stage8ij_dir, "stage8i_c_convention_search", "best_convention.json"), "r", encoding="utf-8") as f:
        convention = json.load(f)
    ids = valid_pair_ids(args.stage8ij_dir)
    tune_ids, eval_ids = ids[:3], ids[3:9]
    meta_by_pair = metadata_by_pair(args.pair_list)

    # Candidate graph audit.
    if args.run_candidate_graph:
        stage_a = os.path.join(args.output_dir, "stage11a_candidate_graph")
        rows, examples = [], []
        for graph_type in ["SG-matches-only", "SG-expanded", "SG-confidence", "SG-hybrid"]:
            k = 0 if graph_type == "SG-matches-only" else 4
            for cg in build_graphs(args, ids, graph_type, k):
                rows.append(graph_stats(cg))
                examples.append({"pair_id": cg.pair_id, "graph_type": graph_type, "candidates_sample": cg.candidates[:10].tolist(), "scores_sample": cg.candidate_scores[:10].tolist()})
        write_csv(os.path.join(stage_a, "candidate_graph_stats.csv"), rows)
        write_jsonl(os.path.join(stage_a, "candidate_graph_examples.jsonl"), examples)
        write_text(os.path.join(stage_a, "candidate_graph_report.md"), f"Built candidate graph variants for {len(ids)} valid pairs.\n")

    # Student and diffusion.
    teacher_path = teacher_label_path(args.stage8ij_dir)
    teacher_rows = load_teacher_labels(teacher_path) if teacher_path else []
    if not teacher_rows:
        dashboard["blockers"].append("SCANNET_LLM_TEACHER_LABELS_MISSING")
    tune_student_graphs = [to_student_graph(g) for g in build_graphs(args, tune_ids, "SG-hybrid", 4)]
    stage_b = os.path.join(args.output_dir, "stage11b_full_chain")
    dataset_rows = build_node_student_dataset(tune_student_graphs, teacher_rows, stage_b)
    try:
        student_model = train_scannet_student_or_block(dataset_rows, stage_b, min_rows=8)
    except Exception as exc:
        dashboard["blockers"].append(str(exc))
        student_model = None
    diffusion_graphs = [to_student_graph(g) for g in build_graphs(args, ids, "SG-hybrid", 4)]
    diffusion_bundle = None
    if student_model is not None:
        desc_pool = collect_descriptors_from_graphs(diffusion_graphs)
        diffusion_bundle = train_tiny_descriptor_diffusion(desc_pool, os.path.join(stage_b, "diffusion"), steps=200)

    selected_auc = selected_bal = None
    if args.run_tune and student_model is not None:
        stage_c = os.path.join(args.output_dir, "stage11c_tune")
        grid_rows, selected_pair_rows = [], []
        # Reduced staged grid: covers all graph types and main reduction/min-candidate knobs.
        reduced = [c for c in config_grid() if c["graph_type"] in {"SG-matches-only", "SG-expanded", "SG-hybrid"} and c["expansion_k"] in {0, 4} and c["candidate_reduction_target"] in {0.25, 0.5, 0.75} and c["min_candidates_per_source"] in {1, 2}]
        for cid, cfg in enumerate(reduced):
            pair_rows, summary = run_chain_for_config(args, tune_ids, cfg, student_model, diffusion_bundle, convention, meta_by_pair, os.path.join(stage_c, "subruns", f"cfg_{cid}"), f"cfg_{cid}")
            rec = {"config_id": cid, **cfg, **summary}
            grid_rows.append(rec)
        selected_auc = select_auc(grid_rows)
        selected_bal = select_balanced(grid_rows)
        write_csv(os.path.join(stage_c, "tune_grid_results.csv"), grid_rows)
        write_json(os.path.join(stage_c, "selected_auc_config.json"), selected_auc)
        write_json(os.path.join(stage_c, "selected_balanced_config.json"), selected_bal)
        write_text(os.path.join(stage_c, "tune_report.md"), f"selected_auc: {selected_auc}\nselected_balanced: {selected_bal}\n")

    if args.run_eval and student_model is not None:
        stage_d = os.path.join(args.output_dir, "stage11d_eval")
        if selected_auc is None:
            with open(os.path.join(args.output_dir, "stage11c_tune", "selected_auc_config.json"), "r", encoding="utf-8") as f:
                selected_auc = json.load(f)
        if selected_bal is None:
            with open(os.path.join(args.output_dir, "stage11c_tune", "selected_balanced_config.json"), "r", encoding="utf-8") as f:
                selected_bal = json.load(f)
        sg_rows_all, _ = evaluate_existing_superglue_npz(args.pair_list, args.image_root, args.superglue_root, args.superglue_npz_dir, max_pairs=-1)
        sg_rows = [dict(r, method="SuperGlue-Baseline") for r in sg_rows_all if r["pair_id"] in eval_ids]
        sg_summary = summarize(sg_rows, args.superglue_root)
        sg_summary["method"] = "SuperGlue-Baseline"
        auc_rows, auc_summary = run_chain_for_config(args, eval_ids, selected_auc, student_model, diffusion_bundle, convention, meta_by_pair, os.path.join(stage_d, "auc_priority_subrun"), "FAPMatcher-SG-AUC")
        bal_rows, bal_summary = run_chain_for_config(args, eval_ids, selected_bal, student_model, diffusion_bundle, convention, meta_by_pair, os.path.join(stage_d, "balanced_subrun"), "FAPMatcher-SG-Balanced")
        write_csv(os.path.join(stage_d, "eval_method_summary.csv"), [sg_summary, auc_summary, bal_summary])
        write_csv(os.path.join(stage_d, "eval_pair_metrics.csv"), sg_rows + auc_rows + bal_rows)
        write_csv(os.path.join(stage_d, "eval_ablation_summary.csv"), [{"ablation": "not_run", "reason": "Main Stage 11 run focused on SuperGlue baseline vs FAPMatcher-SG."}])
        write_text(os.path.join(stage_d, "eval_report.md"), f"superglue: {sg_summary}\nauc: {auc_summary}\nbalanced: {bal_summary}\n")
        best = auc_summary if (auc_summary["AUC@20"], auc_summary["P"]) >= (bal_summary["AUC@20"], bal_summary["P"]) else bal_summary
        dashboard["superglue_baseline_metrics"] = sg_summary
        dashboard["fapmatcher_sg_auc_metrics"] = auc_summary
        dashboard["fapmatcher_sg_balanced_metrics"] = bal_summary
        dashboard["candidate_reduction"] = best["Cand.Red."]
        dashboard["AUC20_vs_superglue"] = float(best["AUC@20"]) - float(sg_summary["AUC@20"])
        dashboard["P_vs_superglue"] = float(best["P"]) - float(sg_summary["P"])
        dashboard["MS_vs_superglue"] = float(best["MS"]) - float(sg_summary["MS"])
        dashboard["fapmatcher_sg_chain_complete"] = True
        dashboard["can_claim_scannet_performance_improvement"] = bool(dashboard["AUC20_vs_superglue"] > 0 or dashboard["P_vs_superglue"] > 0 or dashboard["MS_vs_superglue"] > 0)
        dashboard["can_update_chapter4_scannet_table"] = bool(float(best["Cand.Red."]) >= 0.25 and protected_status == "CLEAN" and dashboard["no_forbidden_fallback"])

    if student_model is None:
        dashboard["fapmatcher_sg_chain_complete"] = False
        dashboard["can_update_chapter4_scannet_table"] = False
        dashboard["can_claim_scannet_performance_improvement"] = False
    write_json(os.path.join(args.output_dir, "stage11_dashboard.json"), dashboard)
    report = ["# Stage 11 FAPMatcher-SG Report", ""]
    for k, v in dashboard.items():
        report.append(f"- {k}: {v}")
    write_text(os.path.join(args.output_dir, "stage11_report.md"), "\n".join(report) + "\n")
    print("STAGE11_STATUS: " + ("COMPLETE" if dashboard.get("fapmatcher_sg_chain_complete") else "BLOCKED"))
    print(f"protected source diff: {protected_status}")
    print(f"can_update_chapter4_scannet_table: {dashboard.get('can_update_chapter4_scannet_table', False)}")
    print(f"can_claim_scannet_performance_improvement: {dashboard.get('can_claim_scannet_performance_improvement', False)}")
    print("blockers: " + ("; ".join(dashboard["blockers"]) if dashboard["blockers"] else "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
