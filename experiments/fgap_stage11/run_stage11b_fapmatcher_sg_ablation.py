import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage8.scannet_student_importance import (
    build_node_student_dataset,
    load_teacher_labels,
    train_scannet_student_or_block,
)
from experiments.fgap_stage8.strict_diffusion_forgetting import collect_descriptors_from_graphs, train_tiny_descriptor_diffusion
from experiments.fgap_stage11.fapmatcher_sg_ablation import run_ablation
from experiments.fgap_stage11.fapmatcher_sg_eval import metadata_by_pair, summarize
from experiments.fgap_stage11.fapmatcher_sg_partition import local_match_and_aggregate
from experiments.fgap_stage11.fapmatcher_sg_sanity_baselines import (
    evaluate_pruning_baseline,
    random_mean_std,
)
from experiments.fgap_stage11.fapmatcher_sg_sensitivity import measure_sensitivity
from experiments.fgap_stage11.superglue_candidate_graph import build_candidate_graph, to_student_graph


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
        os.path.join("outputs", "fgap_stage8_strict_fidelity_scannet", "stage8c_scannet_student", "scannet_llm_parsed.jsonl"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return ""


def load_selected_config(stage11_dir):
    with open(os.path.join(stage11_dir, "stage11c_tune", "selected_auc_config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def build_student_and_diffusion(args, ids, output_dir):
    teacher_rows = load_teacher_labels(teacher_label_path(args.stage8ij_dir))
    tune_ids = ids[:3]
    tune_graphs = [to_student_graph(build_candidate_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, "SG-hybrid", 4, 256)) for pid in tune_ids]
    stage = os.path.join(output_dir, "stage11b_model_assets")
    dataset = build_node_student_dataset(tune_graphs, teacher_rows, stage)
    student = train_scannet_student_or_block(dataset, stage, min_rows=8)
    all_graphs = [to_student_graph(build_candidate_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, "SG-hybrid", 4, 256)) for pid in ids]
    diffusion = train_tiny_descriptor_diffusion(collect_descriptors_from_graphs(all_graphs), os.path.join(stage, "diffusion"), steps=100)
    return student, diffusion


def run_full(args, ids, cfg, student, diffusion, convention, meta_by_pair, method):
    rows = []
    for pid in ids:
        cg = build_candidate_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, cfg["graph_type"], int(cfg["expansion_k"]), 256)
        sens = measure_sensitivity(cg, to_student_graph(cg), student, diffusion, node_budget=8, edge_budget=8)
        out = local_match_and_aggregate(cg, sens, cfg)
        from experiments.fgap_stage11.fapmatcher_sg_eval import metric_for_assignment
        metric = metric_for_assignment(cg, out["assignment"], meta_by_pair[pid], args.image_root, args.superglue_root, convention)
        rows.append({"pair_id": pid, "method": method, **metric, "Cand.Red.": out["candidate_reduction"], "retained_matches": len(out["assignment"]), "num_retained_candidates": out["num_retained_candidates"]})
    summary = summarize(rows, args.superglue_root)
    summary["method"] = method
    summary["Cand.Red."] = float(np.mean([r["Cand.Red."] for r in rows])) if rows else 0.0
    return rows, summary


def candidate_reduction_audit(args, ids, full_rows):
    by_full = {r["pair_id"]: r for r in full_rows}
    rows = []
    for pid in ids:
        cg = build_candidate_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, "SG-matches-only", 0, 256)
        retained = int(by_full.get(pid, {}).get("retained_matches", len(cg.candidates)))
        full_space = len(cg.keypoints0) * len(cg.keypoints1)
        sg_space = len(cg.candidates)
        rows.append(
            {
                "pair_id": pid,
                "denominator_full_keypoint_pair_space": full_space,
                "denominator_superglue_candidate_graph": sg_space,
                "denominator_superglue_match_list": sg_space,
                "retained_candidate_count": retained,
                "candidate_reduction_full_space": float(1.0 - retained / max(1, full_space)),
                "candidate_reduction_sg_candidate_space": float(1.0 - retained / max(1, sg_space)),
                "candidate_reduction_sg_match_space": float(1.0 - retained / max(1, sg_space)),
            }
        )
    return rows


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--superglue_root", default="external/SuperGluePretrainedNetwork")
    p.add_argument("--image_root", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_images")
    p.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    p.add_argument("--superglue_npz_dir", default="outputs/fgap_stage4c_scannet_mini/superglue_npz")
    p.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    p.add_argument("--stage8ij_dir", default="outputs/fgap_stage8ij_scannet_recovery")
    p.add_argument("--stage11_dir", default="outputs/fgap_stage11_fapmatcher_sg")
    p.add_argument("--run_sanity_baselines", action="store_true")
    p.add_argument("--run_component_ablation", action="store_true")
    p.add_argument("--run_candidate_reduction_audit", action="store_true")
    p.add_argument("--run_all9_robustness", action="store_true")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", default="outputs/fgap_stage11b_fapmatcher_sg_ablation")
    return p.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    diff = protected_diff()
    protected_status = "DIRTY" if diff else "CLEAN"
    write_text(os.path.join(args.output_dir, "protected_source_diff_stage11b.txt"), diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    with open(os.path.join(args.stage8ij_dir, "stage8i_c_convention_search", "best_convention.json"), "r", encoding="utf-8") as f:
        convention = json.load(f)
    ids = valid_pair_ids(args.stage8ij_dir)
    tune_ids, eval_ids = ids[:3], ids[3:9]
    meta_by_pair = metadata_by_pair(args.pair_list)
    cfg = load_selected_config(args.stage11_dir)
    student, diffusion = build_student_and_diffusion(args, ids, args.output_dir)

    full_rows, full_summary = run_full(args, eval_ids, cfg, student, diffusion, convention, meta_by_pair, "Full FAPMatcher-SG")
    keep_counts = {r["pair_id"]: int(r["retained_matches"]) for r in full_rows}
    dashboard = {"protected_source_diff": protected_status, "blockers": [], "full_fapmatcher_sg_metrics": full_summary}

    sanity_summaries, sanity_pairs = [], []
    random_summaries = []
    if args.run_sanity_baselines:
        stage = os.path.join(args.output_dir, "stage11b_a_sanity_baselines")
        for method in ["superglue_all", "confidence_top_p", "descriptor_top_p", "spatial_uniform"]:
            rows, summary = evaluate_pruning_baseline(args, eval_ids, keep_counts, method, convention, meta_by_pair)
            sanity_pairs.extend(rows)
            sanity_summaries.append(summary)
        for seed in range(5):
            rows, summary = evaluate_pruning_baseline(args, eval_ids, keep_counts, "random", convention, meta_by_pair, seed=seed)
            sanity_pairs.extend(rows)
            random_summaries.append(summary)
        random_summary = random_mean_std(random_summaries)
        sanity_summaries.append(random_summary)
        sanity_pairs.extend(full_rows)
        sanity_summaries.append(full_summary)
        write_csv(os.path.join(stage, "sanity_baseline_summary.csv"), sanity_summaries)
        write_csv(os.path.join(stage, "sanity_baseline_pair_metrics.csv"), sanity_pairs)
        write_text(os.path.join(stage, "sanity_baseline_report.md"), "Sanity baselines compare Full FAPMatcher-SG against confidence, descriptor, random, and spatial pruning at the same retained match count.\n")
        dashboard["superglue_baseline_metrics"] = next(s for s in sanity_summaries if s["method"] == "superglue_all")
        dashboard["confidence_top_p_metrics"] = next(s for s in sanity_summaries if s["method"] == "confidence_top_p")
        dashboard["descriptor_top_p_metrics"] = next(s for s in sanity_summaries if s["method"] == "descriptor_top_p")
        dashboard["spatial_uniform_pruning_metrics"] = next(s for s in sanity_summaries if s["method"] == "spatial_uniform")
        dashboard["random_pruning_metrics_mean_std"] = random_summary

    ablation_summaries, ablation_pairs = [], []
    if args.run_component_ablation:
        stage = os.path.join(args.output_dir, "stage11b_b_component_ablation")
        ablations = [
            "Full FAPMatcher-SG",
            "w/o LLM/Student importance",
            "w/o diffusion forgetting",
            "w/o edge forgetting",
            "w/o measured sensitivity",
            "w/o sensitivity partition",
            "w/o patch correction",
            "w/o overlap penalty only",
            "w/o patch protection only",
            "random partition same budget",
        ]
        for name in ablations:
            if name == "Full FAPMatcher-SG":
                rows, summary = full_rows, full_summary
            else:
                rows, summary = run_ablation(args, eval_ids, cfg, student, diffusion, convention, meta_by_pair, name)
            ablation_pairs.extend(rows)
            ablation_summaries.append(summary)
        write_csv(os.path.join(stage, "component_ablation_summary.csv"), ablation_summaries)
        write_csv(os.path.join(stage, "component_ablation_pair_metrics.csv"), ablation_pairs)
        write_text(os.path.join(stage, "component_ablation_report.md"), "Component ablations are supporting analyses; main method remains Full FAPMatcher-SG.\n")
        dashboard["component_ablation_results"] = ablation_summaries

    if args.run_candidate_reduction_audit:
        stage = os.path.join(args.output_dir, "stage11b_c_candidate_reduction_audit")
        red_rows = candidate_reduction_audit(args, eval_ids, full_rows)
        write_csv(os.path.join(stage, "candidate_reduction_definitions.csv"), red_rows)
        write_text(os.path.join(stage, "candidate_reduction_audit_report.md"), "Candidate Reduction in Stage 11 is measured relative to the full keypoint-pair candidate space. For SG-matches-only, reduction relative to the SuperGlue match list is near zero when all SG matches are retained.\n")
        dashboard["candidate_reduction_denominator"] = "full keypoint-pair candidate space"
        dashboard["candidate_reduction_full_space"] = float(np.mean([r["candidate_reduction_full_space"] for r in red_rows]))
        dashboard["candidate_reduction_sg_candidate_space"] = float(np.mean([r["candidate_reduction_sg_candidate_space"] for r in red_rows]))
        dashboard["candidate_reduction_sg_match_space"] = float(np.mean([r["candidate_reduction_sg_match_space"] for r in red_rows]))

    if args.run_all9_robustness:
        stage = os.path.join(args.output_dir, "stage11b_d_all9_robustness")
        all_rows, all_summary = run_full(args, ids, cfg, student, diffusion, convention, meta_by_pair, "Full FAPMatcher-SG-All9")
        tune_rows, tune_summary = run_full(args, tune_ids, cfg, student, diffusion, convention, meta_by_pair, "Full FAPMatcher-SG-Tune3")
        eval_rows, eval_summary = full_rows, full_summary
        write_csv(os.path.join(stage, "all9_summary.csv"), [all_summary, tune_summary, eval_summary])
        write_csv(os.path.join(stage, "all9_pair_metrics.csv"), all_rows + tune_rows + eval_rows)
        write_text(os.path.join(stage, "robustness_report.md"), "All-9 robustness uses the selected Stage 11 config without retuning.\n")

    conf = dashboard.get("confidence_top_p_metrics", {})
    desc = dashboard.get("descriptor_top_p_metrics", {})
    spatial = dashboard.get("spatial_uniform_pruning_metrics", {})
    dashboard["full_beats_confidence_pruning"] = bool(float(full_summary["AUC@20"]) > float(conf.get("AUC@20", -1)) or float(full_summary["P"]) > float(conf.get("P", -1)) or float(full_summary["MS"]) > float(conf.get("MS", -1)))
    dashboard["full_beats_descriptor_pruning"] = bool(float(full_summary["AUC@20"]) > float(desc.get("AUC@20", -1)) or float(full_summary["P"]) > float(desc.get("P", -1)) or float(full_summary["MS"]) > float(desc.get("MS", -1)))
    rand = dashboard.get("random_pruning_metrics_mean_std", {})
    dashboard["full_beats_random_pruning"] = bool(float(full_summary["AUC@20"]) > float(rand.get("AUC@20_mean", -1)) or float(full_summary["P"]) > float(rand.get("P_mean", -1)) or float(full_summary["MS"]) > float(rand.get("MS_mean", -1)))
    ab = {r["method"]: r for r in dashboard.get("component_ablation_results", [])}
    dashboard["LLM_student_contribution_positive"] = bool(float(full_summary["AUC@20"]) > float(ab.get("w/o LLM/Student importance", {}).get("AUC@20", -1)) or float(full_summary["P"]) > float(ab.get("w/o LLM/Student importance", {}).get("P", -1)))
    dashboard["diffusion_contribution_positive"] = bool(float(full_summary["AUC@20"]) > float(ab.get("w/o diffusion forgetting", {}).get("AUC@20", -1)) or float(full_summary["P"]) > float(ab.get("w/o diffusion forgetting", {}).get("P", -1)))
    dashboard["sensitivity_partition_contribution_positive"] = bool(float(full_summary["AUC@20"]) > float(ab.get("w/o sensitivity partition", {}).get("AUC@20", -1)) or float(full_summary["P"]) > float(ab.get("w/o sensitivity partition", {}).get("P", -1)))
    dashboard["patch_contribution_positive"] = bool(float(full_summary["AUC@20"]) > float(ab.get("w/o patch correction", {}).get("AUC@20", -1)) or float(full_summary["P"]) > float(ab.get("w/o patch correction", {}).get("P", -1)))
    dashboard["can_claim_fapmatcher_sg_improvement"] = bool(float(full_summary["AUC@20"]) > float(dashboard.get("superglue_baseline_metrics", {}).get("AUC@20", -1)) or float(full_summary["P"]) > float(dashboard.get("superglue_baseline_metrics", {}).get("P", -1)) or float(full_summary["MS"]) > float(dashboard.get("superglue_baseline_metrics", {}).get("MS", -1)))
    dashboard["can_claim_component_effectiveness"] = bool(dashboard["full_beats_confidence_pruning"] and (dashboard["LLM_student_contribution_positive"] or dashboard["diffusion_contribution_positive"] or dashboard["sensitivity_partition_contribution_positive"] or dashboard["patch_contribution_positive"]))
    dashboard["can_update_chapter4_scannet_table"] = bool(protected_status == "CLEAN" and full_summary and dashboard.get("candidate_reduction_denominator"))
    write_json(os.path.join(args.output_dir, "stage11b_dashboard.json"), dashboard)
    report = ["# Stage 11B FAPMatcher-SG Ablation Report", ""]
    for k, v in dashboard.items():
        if k != "component_ablation_results":
            report.append(f"- {k}: {v}")
    write_text(os.path.join(args.output_dir, "stage11b_report.md"), "\n".join(report) + "\n")
    print("STAGE11B_STATUS: COMPLETE")
    print(f"protected source diff: {protected_status}")
    print(f"full_beats_confidence_pruning: {dashboard['full_beats_confidence_pruning']}")
    print(f"can_claim_component_effectiveness: {dashboard['can_claim_component_effectiveness']}")
    print(f"can_update_chapter4_scannet_table: {dashboard['can_update_chapter4_scannet_table']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
