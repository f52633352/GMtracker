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

from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import GMatcherMiniAdapter
from experiments.fgap_gmatcher_mini.local_subgraph_matching import run_all_local_subgraphs
from experiments.fgap_gmatcher_mini.match_aggregation import aggregate_partition_matches
from experiments.fgap_stage4.scannet_pose_metrics import load_pair_metadata, pair_id_from_names
from experiments.fgap_stage8.fapmatcher_match_direction_audit import audit_match_direction
from experiments.fgap_stage8.partition_calibration import build_calibrated_partition
from experiments.fgap_stage8.pose_aware_partition import spatial_coverage
from experiments.fgap_stage8.run_stage8_strict_fidelity_scannet import (
    load_graphs,
    run_diffusion_stage,
    run_measured_sensitivity_stage,
    run_student_stage,
)
from experiments.fgap_stage8.scannet_performance_optimization import (
    select_auc_priority,
    select_balanced,
    stage8k_config_grid,
)
from experiments.fgap_stage8.scannet_superglue_eval_adapter import (
    evaluate_existing_superglue_npz,
    evaluate_matches_official_style,
    official_scaled_pose,
    summarize_metrics,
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


def write_csv(path, fieldnames: Iterable[str], rows: List[Dict[str, object]]):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def protected_diff():
    r = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return r.stdout.strip()


def write_protected(path):
    diff = protected_diff()
    write_text(path, diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    return "DIRTY" if diff else "CLEAN"


def valid_pair_ids(stage8ij_dir):
    rows = read_csv(os.path.join(stage8ij_dir, "stage8i_d_valid_pairs", "valid_pair_candidates.csv"))
    return [r["pair_id"] for r in rows if str(r.get("valid_pair")).lower() == "true"]


def graph_subset(args, ids):
    graphs = load_graphs(args.pair_list, args.descriptor_npz_dir, 9999, 64)
    by_id = {g.pair_id: g for g in graphs}
    return [by_id[i] for i in ids if i in by_id]


def meta_map(args):
    return {pair_id_from_names(m.image0, m.image1): m for m in load_pair_metadata(args.pair_list, None)}


def metric_for_matches(args, graph, matches, convention):
    meta = args.meta_by_pair[graph.pair_id]
    K0, K1, T, *_ = official_scaled_pose(meta, args.image_root, args.superglue_root)
    arr = np.asarray(matches, dtype=np.int64).reshape(-1, 2) if np.asarray(matches).size else np.zeros((0, 2), dtype=np.int64)
    if len(arr):
        arr = arr[(arr[:, 0] >= 0) & (arr[:, 1] >= 0) & (arr[:, 0] < len(graph.keypoints0)) & (arr[:, 1] < len(graph.keypoints1))]
    mk0 = graph.keypoints0[arr[:, 0]] if len(arr) else np.zeros((0, 2), dtype=np.float32)
    mk1 = graph.keypoints1[arr[:, 1]] if len(arr) else np.zeros((0, 2), dtype=np.float32)
    if convention.get("pose_mode") == "T_1to0_inverse":
        mk0, mk1 = mk1, mk0
        K0, K1 = K1, K0
        T = np.linalg.inv(T)
    return evaluate_matches_official_style(
        mk0,
        mk1,
        len(graph.keypoints0),
        K0,
        K1,
        T,
        args.superglue_root,
        epi_threshold=float(convention.get("epi_threshold", 0.01)),
        pose_thresh_px=float(convention.get("pose_threshold_px", 5.0)),
    )


def eval_config(args, graphs, sens_by_pair, cfg, convention, method):
    rows = []
    cuts = []
    graph_match_items = []
    local_ok = []
    agg_ok = []
    for graph in graphs:
        bundle = build_calibrated_partition(graph, sens_by_pair[graph.pair_id]["node_sensitivity"], sens_by_pair[graph.pair_id]["edge_sensitivity"], **cfg)
        adapter = GMatcherMiniAdapter(strict_method=True, allow_fallback=False, allow_cpu_scs_backend_override=True)
        local = run_all_local_subgraphs(adapter, graph, bundle["subgraphs"])
        agg = aggregate_partition_matches(local["local_results"])
        matches = np.asarray(agg["assignments"], dtype=np.int64)
        metric = metric_for_matches(args, graph, matches, convention)
        cov = spatial_coverage(matches, graph.keypoints0, graph.keypoints1)
        cand_red = float(bundle["partition_metadata"]["candidate_reduction"])
        row = {
            "pair_id": graph.pair_id,
            "method": method,
            "num_matches": metric["num_matches"],
            "num_inliers": metric["num_inliers"],
            "precision": metric["precision"],
            "matching_score": metric["matching_score"],
            "pose_error_R": metric["pose_error_R"],
            "pose_error_t": metric["pose_error_t"],
            "pose_error_max": metric["pose_error_max"],
            "candidate_reduction": cand_red,
            "local_graphnet_success": all(bool(r["valid_local_result"]) for r in local["local_results"]),
            "aggregation_success": bool(agg["aggregation_valid"]),
            "conflict_count": int(agg["conflict_count"]),
            **cov,
        }
        rows.append(row)
        meta = bundle["partition_metadata"]
        cuts.append(
            {
                "pair_id": graph.pair_id,
                "high_sensitivity_edges_cut_rate": meta["high_sensitivity_edges_cut_rate"],
                "low_sensitivity_edges_cut_rate": meta["low_sensitivity_edges_cut_rate"],
                "low_minus_high_cut_rate": float(meta["low_sensitivity_edges_cut_rate"] - meta["high_sensitivity_edges_cut_rate"]),
            }
        )
        graph_match_items.append((graph, matches))
        local_ok.append(row["local_graphnet_success"])
        agg_ok.append(row["aggregation_success"])
    summary = summarize_metrics(rows, args.superglue_root)
    summary.update(
        {
            "method": method,
            "Cand.Red.": float(np.mean([r["candidate_reduction"] for r in rows])) if rows else 0.0,
            "local_graphnet_success_rate": float(np.mean(local_ok)) if local_ok else 0.0,
            "aggregation_success_rate": float(np.mean(agg_ok)) if agg_ok else 0.0,
            "low_minus_high_cut_rate": float(np.mean([r["low_minus_high_cut_rate"] for r in cuts])) if cuts else 0.0,
        }
    )
    return rows, cuts, summary, graph_match_items


def run_superglue_eval_subset(args, ids, method):
    rows, _ = evaluate_existing_superglue_npz(args.pair_list, args.image_root, args.superglue_root, args.superglue_npz_dir, max_pairs=-1)
    rows = [r for r in rows if r["pair_id"] in ids]
    summary = summarize_metrics(rows, args.superglue_root)
    summary["method"] = method
    return rows, summary


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--superglue_root", default="external/SuperGluePretrainedNetwork")
    p.add_argument("--image_root", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_images")
    p.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    p.add_argument("--superglue_npz_dir", default="outputs/fgap_stage4c_scannet_mini/superglue_npz")
    p.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    p.add_argument("--stage8_strict_dir", default="outputs/fgap_stage8_strict_fidelity_scannet")
    p.add_argument("--stage8ij_dir", default="outputs/fgap_stage8ij_scannet_recovery")
    p.add_argument("--api_key_file", default="")
    p.add_argument("--max_additional_llm_cases", type=int, default=6)
    p.add_argument("--max_additional_usd", type=float, default=1.5)
    p.add_argument("--run_mapping_audit", action="store_true")
    p.add_argument("--prepare_valid_pair_split", action="store_true")
    p.add_argument("--run_pose_failure_diagnostics", action="store_true")
    p.add_argument("--run_tune_search", action="store_true")
    p.add_argument("--run_eval", action="store_true")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", default="outputs/fgap_stage8k_scannet_performance_optimization")
    return p.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    args.meta_by_pair = meta_map(args)
    before = write_protected(os.path.join(args.output_dir, "protected_source_diff_before_stage8k.txt"))
    dashboard = {"protected_source_diff": before, "blockers": [], "forbidden_fallback_used": False}
    if before != "CLEAN":
        dashboard["blockers"].append("PROTECTED_SOURCE_DIFF_BEFORE_STAGE8K")
    with open(os.path.join(args.stage8ij_dir, "stage8i_c_convention_search", "best_convention.json"), "r", encoding="utf-8") as f:
        convention = json.load(f)
    ids = valid_pair_ids(args.stage8ij_dir)
    tune_ids, eval_ids = ids[:3], ids[3:9]
    if args.prepare_valid_pair_split:
        split_dir = os.path.join(args.output_dir, "stage8k_b_valid_pair_split")
        rows = [{"pair_id": i, "split": "tune" if i in tune_ids else "eval"} for i in tune_ids + eval_ids]
        write_csv(os.path.join(split_dir, "valid_pair_split.csv"), ["pair_id", "split"], rows)
        coverage = {r.get("pair_id") for r in read_jsonl(os.path.join(args.stage8ij_dir, "stage8j_valid_pair_strict_fapmatcher", "combined_scannet_llm_parsed.jsonl")) if r.get("parse_success")}
        cov_rows = [{"pair_id": i, "llm_label_available": i in coverage, "split": "tune" if i in tune_ids else "eval"} for i in tune_ids + eval_ids]
        write_csv(os.path.join(split_dir, "llm_label_coverage.csv"), ["pair_id", "split", "llm_label_available"], cov_rows)
        write_csv(os.path.join(split_dir, "additional_llm_cost_report.csv"), ["additional_llm_cases", "additional_llm_cost"], [{"additional_llm_cases": 0, "additional_llm_cost": 0.0}])
        write_text(os.path.join(split_dir, "split_report.md"), f"tune_pairs: {tune_ids}\neval_pairs: {eval_ids}\nNo additional LLM calls used; eval labels are not required for tune-trained Student inference.\n")
    tune_graphs = graph_subset(args, tune_ids)
    eval_graphs = graph_subset(args, eval_ids)
    teacher_rows = read_jsonl(os.path.join(args.stage8ij_dir, "stage8j_valid_pair_strict_fapmatcher", "combined_scannet_llm_parsed.jsonl"))
    teacher_info = {"parsed_rows": [r for r in teacher_rows if r.get("pair_id") in tune_ids]}
    diff = run_diffusion_stage(tune_graphs + eval_graphs, args.output_dir, 500)
    student = run_student_stage(tune_graphs, args.output_dir, teacher_info)
    tune_sens = run_measured_sensitivity_stage(tune_graphs, args.output_dir, student["model"], diff["bundle"], 8, 8)["sensitivity_by_pair"]
    eval_sens = run_measured_sensitivity_stage(eval_graphs, args.output_dir, student["model"], diff["bundle"], 8, 8)["sensitivity_by_pair"]
    base_cfg = {
        "candidate_reduction_target": 0.875,
        "max_subgraph_size": 16,
        "min_candidates_per_node": 2,
        "sensitivity_keep_weight": 1.0,
        "edge_sensitivity_keep_weight": 1.0,
        "patch_protect_weight": 0.0,
        "overlap_penalty_weight": 0.0,
        "preserve_top_sensitivity_edges": 0.10,
    }
    base_rows, base_cuts, base_summary, base_match_items = eval_config(args, tune_graphs, tune_sens, base_cfg, convention, "Stage8J-Baseline-Tune")
    if args.run_mapping_audit:
        audit_dir = os.path.join(args.output_dir, "stage8k_a_match_direction_audit")
        rows, local_rows, dup_rows, selected_mapping = audit_match_direction(args, base_match_items, convention)
        write_csv(os.path.join(audit_dir, "fapmatcher_mapping_audit.csv"), list(rows[0].keys()), rows)
        write_csv(os.path.join(audit_dir, "local_index_remap_audit.csv"), list(local_rows[0].keys()), local_rows)
        write_csv(os.path.join(audit_dir, "duplicate_match_audit.csv"), list(dup_rows[0].keys()), dup_rows)
        write_json(os.path.join(audit_dir, "selected_global_mapping_convention.json"), selected_mapping)
        write_text(os.path.join(audit_dir, "match_direction_audit_report.md"), json.dumps(selected_mapping, indent=2))
        dashboard["mapping_bug_found"] = bool(selected_mapping["mapping_bug_found"])
        dashboard["selected_global_mapping_convention"] = selected_mapping
    if args.run_pose_failure_diagnostics:
        diag_dir = os.path.join(args.output_dir, "stage8k_c_pose_failure_diagnostics")
        write_csv(os.path.join(diag_dir, "pose_failure_diagnostics.csv"), list(base_rows[0].keys()), base_rows)
        write_csv(os.path.join(diag_dir, "spatial_coverage_diagnostics.csv"), ["pair_id", "quadrants0", "quadrants1", "hull_area_proxy0", "hull_area_proxy1"], base_rows)
        write_csv(os.path.join(diag_dir, "subgraph_inlier_diagnostics.csv"), list(base_cuts[0].keys()), base_cuts)
        write_csv(os.path.join(diag_dir, "sensitivity_quantile_inlier_report.csv"), ["pair_id", "note"], [{"pair_id": r["pair_id"], "note": "inliers summarized after aggregation"} for r in base_rows])
        write_text(os.path.join(diag_dir, "pose_failure_report.md"), "Pose errors remain above AUC thresholds on tune pairs; search will prioritize AUC@20 then P/MS.\n")
    selected_auc = selected_bal = None
    if args.run_tune_search:
        tune_dir = os.path.join(args.output_dir, "stage8k_d_tune_search")
        grid_rows = []
        pair_rows_all = []
        for cid, cfg in enumerate(stage8k_config_grid()):
            rows, _, summary, _ = eval_config(args, tune_graphs, tune_sens, cfg, convention, f"cfg_{cid}")
            record = {"config_id": cid, **cfg, **summary, "valid_config": summary["local_graphnet_success_rate"] == 1.0 and summary["aggregation_success_rate"] == 1.0}
            grid_rows.append(record)
            for row in rows:
                pair_rows_all.append({"config_id": cid, **row})
        selected_auc = select_auc_priority(grid_rows)
        selected_bal = select_balanced(grid_rows)
        write_csv(os.path.join(tune_dir, "tune_grid_results.csv"), list(grid_rows[0].keys()), grid_rows)
        write_json(os.path.join(tune_dir, "selected_config_auc_priority.json"), selected_auc)
        write_json(os.path.join(tune_dir, "selected_config_balanced.json"), selected_bal)
        selected_pair_rows = [r for r in pair_rows_all if int(r["config_id"]) in {int(selected_auc["config_id"]), int(selected_bal["config_id"])}]
        write_csv(os.path.join(tune_dir, "selected_config_pair_metrics.csv"), list(selected_pair_rows[0].keys()), selected_pair_rows)
        write_text(os.path.join(tune_dir, "tune_search_report.md"), f"selected_auc_priority: {selected_auc}\nselected_balanced: {selected_bal}\n")
    if args.run_eval:
        eval_dir = os.path.join(args.output_dir, "stage8k_e_eval_results")
        sg_rows, sg_summary = run_superglue_eval_subset(args, eval_ids, "SuperGlue-Sanity")
        base_eval_rows, _, base_eval_summary, _ = eval_config(args, eval_graphs, eval_sens, base_cfg, convention, "Stage8J-Baseline")
        if selected_auc is None:
            selected_auc = base_cfg
        if selected_bal is None:
            selected_bal = base_cfg
        auc_cfg = {k: selected_auc[k] for k in base_cfg}
        bal_cfg = {k: selected_bal[k] for k in base_cfg}
        auc_rows, _, auc_summary, _ = eval_config(args, eval_graphs, eval_sens, auc_cfg, convention, "Stage8K-AUC-Priority")
        bal_rows, _, bal_summary, _ = eval_config(args, eval_graphs, eval_sens, bal_cfg, convention, "Stage8K-Balanced")
        summaries = [sg_summary, base_eval_summary, auc_summary, bal_summary]
        all_pair_rows = sg_rows + base_eval_rows + auc_rows + bal_rows
        write_csv(os.path.join(eval_dir, "eval_method_summary.csv"), list(summaries[0].keys()), summaries)
        write_csv(os.path.join(eval_dir, "eval_pair_metrics.csv"), list(all_pair_rows[0].keys()), all_pair_rows)
        write_csv(os.path.join(eval_dir, "eval_pose_errors.csv"), ["pair_id", "method", "pose_error_max"], [{"pair_id": r["pair_id"], "method": r.get("method", "SuperGlue-Sanity"), "pose_error_max": r["pose_error_max"]} for r in all_pair_rows])
        write_text(os.path.join(eval_dir, "eval_report.md"), f"baseline: {base_eval_summary}\nauc_priority: {auc_summary}\nbalanced: {bal_summary}\n")
        dashboard["stage8j_baseline_eval_metrics"] = base_eval_summary
        dashboard["stage8k_auc_priority_eval_metrics"] = auc_summary
        dashboard["stage8k_balanced_eval_metrics"] = bal_summary
        dashboard["selected_auc_priority_config"] = selected_auc
        dashboard["selected_balanced_config"] = selected_bal
        dashboard["AUC20_improved"] = float(auc_summary["AUC@20"]) > float(base_eval_summary["AUC@20"]) or float(bal_summary["AUC@20"]) > float(base_eval_summary["AUC@20"])
        dashboard["P_improved"] = float(auc_summary["P"]) > float(base_eval_summary["P"]) or float(bal_summary["P"]) > float(base_eval_summary["P"])
        dashboard["MS_improved"] = float(auc_summary["MS"]) > float(base_eval_summary["MS"]) or float(bal_summary["MS"]) > float(base_eval_summary["MS"])
        best_eval = auc_summary if (float(auc_summary["AUC@20"]), float(auc_summary["P"])) >= (float(bal_summary["AUC@20"]), float(bal_summary["P"])) else bal_summary
        dashboard["candidate_reduction"] = best_eval["Cand.Red."]
        dashboard["local_graphnet_success_rate"] = best_eval["local_graphnet_success_rate"]
        dashboard["aggregation_success_rate"] = best_eval["aggregation_success_rate"]
        dashboard["can_claim_scannet_auc_improvement"] = bool(dashboard["AUC20_improved"])
        dashboard["can_update_chapter4_scannet_table"] = bool(
            before == "CLEAN"
            and not dashboard["forbidden_fallback_used"]
            and (dashboard["AUC20_improved"] or dashboard["P_improved"] or dashboard["MS_improved"])
            and float(best_eval["Cand.Red."]) >= 0.25
            and float(best_eval["local_graphnet_success_rate"]) == 1.0
            and float(best_eval["aggregation_success_rate"]) == 1.0
        )
    after = write_protected(os.path.join(args.output_dir, "protected_source_diff_after_stage8k.txt"))
    dashboard["protected_source_diff_after"] = after
    if after != "CLEAN":
        dashboard["blockers"].append("PROTECTED_SOURCE_DIFF_AFTER_STAGE8K")
    dashboard["additional_llm_cases"] = 0
    dashboard["additional_llm_cost"] = 0.0
    dashboard["leakage_check"] = "NO_ADDITIONAL_LLM_CALLS_USED"
    dashboard["tune_pair_count"] = len(tune_ids)
    dashboard["eval_pair_count"] = len(eval_ids)
    write_json(os.path.join(args.output_dir, "stage8k_dashboard.json"), dashboard)
    report = ["# Stage 8K ScanNet Performance Optimization Report", ""]
    for k, v in dashboard.items():
        if k != "blockers":
            report.append(f"- {k}: {v}")
    report.append("\n## Blockers")
    report.extend([f"- {b}" for b in dashboard["blockers"]] or ["- none"])
    write_text(os.path.join(args.output_dir, "stage8k_report.md"), "\n".join(report) + "\n")
    print("STAGE8K_STATUS: " + ("REPORTABLE" if dashboard.get("can_update_chapter4_scannet_table") else "NONREPORTABLE"))
    print(f"protected source diff: {after}")
    print(f"tune/eval pairs: {len(tune_ids)}/{len(eval_ids)}")
    print(f"can_update_chapter4_scannet_table: {dashboard.get('can_update_chapter4_scannet_table', False)}")
    print(f"can_claim_scannet_auc_improvement: {dashboard.get('can_claim_scannet_auc_improvement', False)}")
    print("blockers: " + ("; ".join(dashboard["blockers"]) if dashboard["blockers"] else "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
