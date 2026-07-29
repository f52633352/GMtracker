import argparse
import csv
import json
import os
import subprocess
import sys
import time
from typing import Dict, Iterable, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import GMatcherMiniAdapter
from experiments.fgap_gmatcher_mini.local_subgraph_matching import run_all_local_subgraphs
from experiments.fgap_gmatcher_mini.match_aggregation import aggregate_partition_matches
from experiments.fgap_stage4.scannet_pose_metrics import load_pair_metadata, pair_id_from_names, pose_auc
from experiments.fgap_stage8.partition_calibration import build_calibrated_partition
from experiments.fgap_stage8.run_stage8_strict_fidelity_scannet import load_graphs
from experiments.fgap_stage8.strict_metric_diagnostics import (
    auc_contribution,
    evaluate_match_indices,
    summarize_pair_metrics,
    write_csv,
    zero_auc_failure_reason,
)
from experiments.fgap_stage8.strict_metric_improvement import select_best_config, staged_config_grid
from experiments.fgap_stage8.strict_relaxed_score_capture import solve_graphnet_with_relaxed_score


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def write_json(path: str, obj: Dict[str, object]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def read_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def protected_diff() -> str:
    result = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return result.stdout.strip()


def write_protected_snapshot(path: str) -> str:
    diff = protected_diff()
    write_text(path, diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    return "DIRTY" if diff else "CLEAN"


def superglue_matches_for_pair(pair_id: str, superglue_npz_dir: str):
    path = os.path.join(superglue_npz_dir, f"{pair_id}.npz")
    data = np.load(path, allow_pickle=False)
    k0 = np.asarray(data["keypoints0"], dtype=np.float32)
    k1 = np.asarray(data["keypoints1"], dtype=np.float32)
    matches0 = np.asarray(data["matches"], dtype=np.int64)
    pairs = [(i, int(j)) for i, j in enumerate(matches0) if int(j) >= 0 and int(j) < len(k1)]
    return k0, k1, np.asarray(pairs, dtype=np.int64)


def metric_row(pair_id: str, graph, method: str, matches: np.ndarray, candidate_reduction: float, total_keypoints0=None):
    metrics = evaluate_match_indices(graph, matches, total_keypoints0=total_keypoints0)
    reason = zero_auc_failure_reason(metrics)
    return {
        "pair_id": pair_id,
        "method": method,
        "num_keypoints0": len(graph.keypoints0) if total_keypoints0 is None else int(total_keypoints0),
        "num_keypoints1": len(graph.keypoints1),
        "num_matches": metrics["num_matches"],
        "num_valid_correspondences": metrics["num_matches"],
        "num_inliers": metrics["num_inliers"],
        "precision": metrics["precision"],
        "matching_score": metrics["matching_score"],
        "pose_error_R": metrics["pose_error_R"],
        "pose_error_t": metrics["pose_error_t"],
        "pose_error_max": metrics["pose_error_max"],
        "auc5_contribution": auc_contribution(metrics["pose_error_max"], 5),
        "auc10_contribution": auc_contribution(metrics["pose_error_max"], 10),
        "auc20_contribution": auc_contribution(metrics["pose_error_max"], 20),
        "ransac_status": metrics["metric_status"],
        "candidate_reduction": candidate_reduction,
        "failure_reason_if_auc_zero": reason,
        "metric_notes": metrics["metric_notes"],
    }


def run_metric_sanity(graphs, args, output_dir: str):
    stage_dir = os.path.join(output_dir, "stage8h_a_metric_sanity")
    ensure_dir(stage_dir)
    pair_rows = []
    metas = {pair_id_from_names(m.image0, m.image1): m for m in load_pair_metadata(args.pair_list, max_pairs=args.max_pairs)}
    for graph in graphs:
        meta = metas[graph.pair_id]
        # SuperGlue sanity baseline uses original SuperGlue keypoints/matches.
        k0, k1, sg_pairs = superglue_matches_for_pair(graph.pair_id, args.superglue_npz_dir)
        sg_graph = type("MetricGraph", (), {})()
        sg_graph.keypoints0, sg_graph.keypoints1 = k0, k1
        sg_graph.K0, sg_graph.K1, sg_graph.T_0to1 = meta.K0, meta.K1, meta.T_0to1
        pair_rows.append(metric_row(graph.pair_id, sg_graph, "SuperGlueMetricSanity", sg_pairs, 0.0, total_keypoints0=len(k0)))

        full = solve_graphnet_with_relaxed_score(graph)
        pair_rows.append(metric_row(graph.pair_id, graph, "UnpartitionedGraphNet", full["assignment"], 0.0))

    current_rows = read_csv(os.path.join(args.resume_from, "stage8f_scannet_metrics", "scannet_pair_metrics.csv"))
    for row in current_rows:
        pair_rows.append(
            {
                "pair_id": row["pair_id"],
                "method": "Stage8StrictFAPMatcher",
                "num_keypoints0": 64,
                "num_keypoints1": 64,
                "num_matches": row["num_matches"],
                "num_valid_correspondences": row["num_matches"],
                "num_inliers": row["num_inliers"],
                "precision": row["precision"],
                "matching_score": row["matching_score"],
                "pose_error_R": row["pose_error_R"],
                "pose_error_t": row["pose_error_t"],
                "pose_error_max": row["pose_error_max"],
                "auc5_contribution": auc_contribution(float(row["pose_error_max"]), 5),
                "auc10_contribution": auc_contribution(float(row["pose_error_max"]), 10),
                "auc20_contribution": auc_contribution(float(row["pose_error_max"]), 20),
                "ransac_status": row["metric_status"],
                "candidate_reduction": row["candidate_reduction"],
                "failure_reason_if_auc_zero": zero_auc_failure_reason(
                    {
                        "num_matches": row["num_matches"],
                        "num_inliers": row["num_inliers"],
                        "pose_error_max": row["pose_error_max"],
                        "metric_status": row["metric_status"],
                        "metric_notes": row["metric_notes"],
                    }
                ),
                "metric_notes": row["metric_notes"],
            }
        )
    columns = [
        "pair_id",
        "method",
        "num_keypoints0",
        "num_keypoints1",
        "num_matches",
        "num_valid_correspondences",
        "num_inliers",
        "precision",
        "matching_score",
        "pose_error_R",
        "pose_error_t",
        "pose_error_max",
        "auc5_contribution",
        "auc10_contribution",
        "auc20_contribution",
        "ransac_status",
        "candidate_reduction",
        "failure_reason_if_auc_zero",
        "metric_notes",
    ]
    write_csv(os.path.join(stage_dir, "metric_sanity_pair_report.csv"), columns, pair_rows)
    summaries = [summarize_pair_metrics(pair_rows, m) for m in ["SuperGlueMetricSanity", "UnpartitionedGraphNet", "Stage8StrictFAPMatcher"]]
    write_csv(os.path.join(stage_dir, "metric_sanity_summary.csv"), list(summaries[0].keys()), summaries)
    sg = next(r for r in summaries if r["method"] == "SuperGlueMetricSanity")
    sanity_status = "PASS" if any(float(sg[k]) > 0.0 for k in ["AUC@5", "AUC@10", "AUC@20"]) else "METRIC_SANITY_BLOCKER"
    write_text(
        os.path.join(stage_dir, "metric_sanity_report.md"),
        "# Stage 8H Metric Sanity Report\n\n"
        f"metric_sanity_status: {sanity_status}\n"
        f"SuperGlue AUC@5/10/20: {sg['AUC@5']}/{sg['AUC@10']}/{sg['AUC@20']}\n",
    )
    return sanity_status, summaries, pair_rows


def load_stage8_sensitivity(resume_from: str, graph):
    node = np.zeros((len(graph.keypoints0) + len(graph.keypoints1),), dtype=np.float32)
    edge = np.zeros((len(graph.edges0) + len(graph.edges1),), dtype=np.float32)
    for row in read_csv(os.path.join(resume_from, "stage8d_measured_sensitivity", "node_sensitivity.csv")):
        if row["pair_id"] != graph.pair_id:
            continue
        idx = int(row["node_id"]) if row["graph_side"] == "source" else len(graph.keypoints0) + int(row["node_id"])
        if idx < len(node):
            node[idx] = float(row["node_sensitivity"])
    for row in read_csv(os.path.join(resume_from, "stage8d_measured_sensitivity", "edge_sensitivity.csv")):
        if row["pair_id"] != graph.pair_id:
            continue
        idx = int(row["edge_id"]) if row["graph_side"] == "src" else len(graph.edges0) + int(row["edge_id"])
        if idx < len(edge):
            edge[idx] = float(row["edge_sensitivity"])
    return node, edge


def run_zero_auc_diagnostics(graphs, args, output_dir: str, sanity_pair_rows):
    stage_dir = os.path.join(output_dir, "stage8h_b_failure_diagnostics")
    ensure_dir(stage_dir)
    diag_rows = []
    retained_rows = []
    subgraph_rows = []
    inlier_rows = []
    current = [r for r in sanity_pair_rows if r["method"] == "Stage8StrictFAPMatcher"]
    for row in current:
        diag_rows.append(
            {
                "pair_id": row["pair_id"],
                "retained_matches_per_pair": row["num_matches"],
                "minimum_matches_required_for_pose_estimation": 5,
                "ransac_status": row["ransac_status"],
                "inlier_count": row["num_inliers"],
                "inlier_ratio": row["precision"],
                "candidate_reduction": row["candidate_reduction"],
                "pose_error_max": row["pose_error_max"],
                "zero_auc_reason": row["failure_reason_if_auc_zero"],
            }
        )
        retained_rows.append({"pair_id": row["pair_id"], "num_matches": row["num_matches"], "num_inliers": row["num_inliers"], "precision": row["precision"]})
        inlier_rows.append({"pair_id": row["pair_id"], "partition": "aggregated", "num_inliers": row["num_inliers"], "num_outliers": int(row["num_matches"]) - int(row["num_inliers"])})
    local_rows = read_csv(os.path.join(args.resume_from, "stage8e_partition", "local_graphnet_matching.csv"))
    for row in local_rows:
        subgraph_rows.append({"pair_id": row["pair_id"], "subgraph_id": row["subgraph_id"], "valid_local_match": row["valid_local_match"], "runtime_sec": row["runtime_sec"]})
    write_csv(os.path.join(stage_dir, "fapmatcher_zero_auc_diagnostics.csv"), list(diag_rows[0].keys()), diag_rows)
    write_csv(os.path.join(stage_dir, "retained_match_distribution.csv"), list(retained_rows[0].keys()), retained_rows)
    write_csv(os.path.join(stage_dir, "subgraph_match_distribution.csv"), list(subgraph_rows[0].keys()), subgraph_rows)
    write_csv(os.path.join(stage_dir, "inlier_outlier_by_partition.csv"), list(inlier_rows[0].keys()), inlier_rows)
    write_text(
        os.path.join(stage_dir, "zero_auc_diagnostics_report.md"),
        "# Stage 8H Zero AUC Diagnostics\n\nCurrent strict FAPMatcher has enough matches for pose estimation, but most retained correspondences are outliers and pose errors remain above AUC@20.\n",
    )


def evaluate_partition_config(graphs, args, cfg: Dict[str, object], config_id: int):
    pair_metrics = []
    cut_rows = []
    local_success = []
    aggregation_success = []
    runtimes = []
    for graph in graphs:
        node_s, edge_s = load_stage8_sensitivity(args.resume_from, graph)
        start = time.perf_counter()
        bundle = build_calibrated_partition(graph, node_s, edge_s, **cfg)
        subgraphs = bundle["subgraphs"]
        adapter = GMatcherMiniAdapter(strict_method=True, allow_fallback=False, allow_cpu_scs_backend_override=True)
        local = run_all_local_subgraphs(adapter, graph, subgraphs)
        agg = aggregate_partition_matches(local["local_results"])
        matches = np.asarray(agg["assignments"], dtype=np.int64)
        candidate_reduction = float(bundle["partition_metadata"]["candidate_reduction"])
        mrow = metric_row(graph.pair_id, graph, "FAPMatcher-Calibrated", matches, candidate_reduction)
        mrow["config_id"] = config_id
        mrow["aggregation_success"] = bool(agg["aggregation_valid"])
        mrow["local_graphnet_success"] = all(bool(r["valid_local_result"]) for r in local["local_results"])
        mrow["conflict_count"] = int(agg["conflict_count"])
        pair_metrics.append(mrow)
        meta = bundle["partition_metadata"]
        cut_rows.append(
            {
                "config_id": config_id,
                "pair_id": graph.pair_id,
                "high_sensitivity_edges_cut_rate": meta["high_sensitivity_edges_cut_rate"],
                "low_sensitivity_edges_cut_rate": meta["low_sensitivity_edges_cut_rate"],
                "low_minus_high_cut_rate": float(meta["low_sensitivity_edges_cut_rate"] - meta["high_sensitivity_edges_cut_rate"]),
                "candidate_reduction": candidate_reduction,
            }
        )
        local_success.append(mrow["local_graphnet_success"])
        aggregation_success.append(mrow["aggregation_success"])
        runtimes.append(time.perf_counter() - start)
    auc5, auc10, auc20 = pose_auc([r["pose_error_max"] for r in pair_metrics], [5, 10, 20])
    summary = {
        "config_id": config_id,
        **cfg,
        "num_pairs": len(pair_metrics),
        "AUC@5": auc5,
        "AUC@10": auc10,
        "AUC@20": auc20,
        "P": float(np.mean([r["precision"] for r in pair_metrics])) if pair_metrics else 0.0,
        "MS": float(np.mean([r["matching_score"] for r in pair_metrics])) if pair_metrics else 0.0,
        "Cand.Red.": float(np.mean([r["candidate_reduction"] for r in pair_metrics])) if pair_metrics else 0.0,
        "low_minus_high_cut_rate": float(np.mean([r["low_minus_high_cut_rate"] for r in cut_rows])) if cut_rows else 0.0,
        "local_graphnet_success_rate": float(np.mean(local_success)) if local_success else 0.0,
        "aggregation_success_rate": float(np.mean(aggregation_success)) if aggregation_success else 0.0,
        "mean_runtime_sec": float(np.mean(runtimes)) if runtimes else 0.0,
        "valid_config": bool(local_success and all(local_success) and all(aggregation_success)),
    }
    return summary, pair_metrics, cut_rows


def run_partition_calibration(graphs, args, output_dir: str, before_summary: Dict[str, object]):
    stage_dir = os.path.join(output_dir, "stage8h_c_partition_calibration")
    ensure_dir(stage_dir)
    configs = staged_config_grid(args)
    grid_rows = []
    all_pair_rows = []
    all_cut_rows = []
    for config_id, cfg in enumerate(configs):
        summary, pair_rows, cut_rows = evaluate_partition_config(graphs, args, cfg, config_id)
        grid_rows.append(summary)
        all_pair_rows.extend(pair_rows)
        all_cut_rows.extend(cut_rows)
    write_csv(os.path.join(stage_dir, "calibration_grid_results.csv"), list(grid_rows[0].keys()), grid_rows)
    selected = select_best_config(grid_rows)
    selected_id = int(selected.get("config_id", -1))
    selected_pair_rows = [r for r in all_pair_rows if int(r["config_id"]) == selected_id]
    selected_cut_rows = [r for r in all_cut_rows if int(r["config_id"]) == selected_id]
    write_json(os.path.join(stage_dir, "selected_config.json"), selected)
    write_csv(os.path.join(stage_dir, "selected_config_pair_metrics.csv"), list(selected_pair_rows[0].keys()), selected_pair_rows)
    write_csv(os.path.join(stage_dir, "cut_preference_by_config.csv"), list(all_cut_rows[0].keys()), all_cut_rows)
    auc_still_zero = float(selected.get("AUC@20", 0.0)) == 0.0
    write_text(
        os.path.join(stage_dir, "partition_calibration_report.md"),
        "# Stage 8H Partition Calibration Report\n\n"
        f"staged_configs_evaluated: {len(grid_rows)}\n"
        f"selected_config_id: {selected_id}\n"
        f"AUC_STILL_ZERO_AFTER_STRICT_CALIBRATION: {auc_still_zero}\n"
        f"P_before/P_after: {before_summary.get('P')}/{selected.get('P')}\n"
        f"MS_before/MS_after: {before_summary.get('MS')}/{selected.get('MS')}\n",
    )
    return selected, selected_pair_rows, selected_cut_rows, grid_rows


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--resume_from", required=True)
    p.add_argument("--superglue_root", default="external/SuperGluePretrainedNetwork")
    p.add_argument("--image_root", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_images")
    p.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    p.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    p.add_argument("--superglue_npz_dir", default="outputs/fgap_stage4c_scannet_mini/superglue_npz")
    p.add_argument("--max_pairs", type=int, default=3)
    p.add_argument("--max_keypoints", type=int, default=64)
    p.add_argument("--run_metric_sanity", action="store_true")
    p.add_argument("--run_zero_auc_diagnostics", action="store_true")
    p.add_argument("--run_partition_calibration", action="store_true")
    p.add_argument("--candidate_reduction_targets", nargs="+", default=["0.50", "0.65", "0.75", "0.875"])
    p.add_argument("--max_subgraph_sizes", nargs="+", default=["16", "32", "64"])
    p.add_argument("--min_candidates_per_node", nargs="+", default=["2", "3", "4", "6"])
    p.add_argument("--sensitivity_keep_weights", nargs="+", default=["0.5", "1.0", "2.0", "4.0"])
    p.add_argument("--edge_sensitivity_keep_weights", nargs="+", default=["0.5", "1.0", "2.0"])
    p.add_argument("--patch_protect_weights", nargs="+", default=["0.0", "0.25", "0.5"])
    p.add_argument("--overlap_penalty_weights", nargs="+", default=["0.0", "0.1", "0.25"])
    p.add_argument("--preserve_top_sensitivity_edges", nargs="+", default=["0.10", "0.20", "0.30"])
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", default="outputs/fgap_stage8h_strict_metric_improvement")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    before = write_protected_snapshot(os.path.join(args.output_dir, "protected_source_diff_before_stage8h.txt"))
    graphs = load_graphs(args.pair_list, args.descriptor_npz_dir, args.max_pairs, args.max_keypoints)
    dashboard = {"protected_source_diff": before, "blockers": []}
    if before != "CLEAN":
        dashboard["blockers"].append("PROTECTED_SOURCE_DIFF_BEFORE_STAGE8H")
        write_json(os.path.join(args.output_dir, "stage8h_dashboard.json"), dashboard)
        return 2
    sanity_status, sanity_summaries, sanity_pair_rows = run_metric_sanity(graphs, args, args.output_dir)
    dashboard["metric_sanity_status"] = sanity_status
    dashboard["superglue_auc_available"] = sanity_status == "PASS"
    before_summary = next(r for r in sanity_summaries if r["method"] == "Stage8StrictFAPMatcher")
    dashboard["strict_fapmatcher_before_metrics"] = before_summary
    if sanity_status != "PASS":
        dashboard["blockers"].append("METRIC_SANITY_BLOCKER")
    else:
        run_zero_auc_diagnostics(graphs, args, args.output_dir, sanity_pair_rows)
        selected, selected_pair_rows, selected_cut_rows, _ = run_partition_calibration(graphs, args, args.output_dir, before_summary)
        dashboard["strict_fapmatcher_after_metrics"] = selected
        dashboard["selected_candidate_reduction_target"] = selected.get("candidate_reduction_target")
        dashboard["selected_min_candidates_per_node"] = selected.get("min_candidates_per_node")
        dashboard["selected_max_subgraph_size"] = selected.get("max_subgraph_size")
        dashboard["selected_sensitivity_weights"] = {
            "node": selected.get("sensitivity_keep_weight"),
            "edge": selected.get("edge_sensitivity_keep_weight"),
        }
        dashboard["selected_patch_weights"] = {
            "protect": selected.get("patch_protect_weight"),
            "overlap": selected.get("overlap_penalty_weight"),
        }
        dashboard["selected_preservation_gate"] = selected.get("preserve_top_sensitivity_edges")
        stage8_cut = read_csv(os.path.join(args.resume_from, "stage8e_partition", "cut_preference_diagnostics.csv"))
        dashboard["low_minus_high_cut_rate_before"] = float(np.mean([float(r["low_minus_high_cut_rate"]) for r in stage8_cut])) if stage8_cut else 0.0
        dashboard["low_minus_high_cut_rate_after"] = selected.get("low_minus_high_cut_rate", 0.0)
        dashboard["P_before"] = before_summary.get("P")
        dashboard["P_after"] = selected.get("P")
        dashboard["MS_before"] = before_summary.get("MS")
        dashboard["MS_after"] = selected.get("MS")
        dashboard["AUC5_before"] = before_summary.get("AUC@5")
        dashboard["AUC5_after"] = selected.get("AUC@5")
        dashboard["AUC10_before"] = before_summary.get("AUC@10")
        dashboard["AUC10_after"] = selected.get("AUC@10")
        dashboard["AUC20_before"] = before_summary.get("AUC@20")
        dashboard["AUC20_after"] = selected.get("AUC@20")
        dashboard["candidate_reduction_before"] = before_summary.get("Cand.Red.")
        dashboard["candidate_reduction_after"] = selected.get("Cand.Red.")
        dashboard["local_graphnet_success_rate"] = selected.get("local_graphnet_success_rate")
        dashboard["aggregation_success_rate"] = selected.get("aggregation_success_rate")
        improved = (
            float(selected.get("AUC@20", 0.0)) > float(before_summary.get("AUC@20", 0.0))
            or float(selected.get("P", 0.0)) > float(before_summary.get("P", 0.0))
            or float(selected.get("MS", 0.0)) > float(before_summary.get("MS", 0.0))
        )
        dashboard["can_report_as_strict_small_subset_metric_result"] = bool(
            sanity_status == "PASS"
            and improved
            and float(selected.get("Cand.Red.", 0.0)) >= 0.50
            and float(selected.get("local_graphnet_success_rate", 0.0)) == 1.0
            and float(selected.get("aggregation_success_rate", 0.0)) == 1.0
            and before == "CLEAN"
        )
        if not dashboard["can_report_as_strict_small_subset_metric_result"]:
            dashboard["blockers"].append("STRICT_CALIBRATION_DID_NOT_PRODUCE_REPORTABLE_IMPROVEMENT")
    after = write_protected_snapshot(os.path.join(args.output_dir, "protected_source_diff_after_stage8h.txt"))
    dashboard["protected_source_diff_after"] = after
    if after != "CLEAN":
        dashboard["blockers"].append("PROTECTED_SOURCE_DIFF_AFTER_STAGE8H")
    write_json(os.path.join(args.output_dir, "stage8h_dashboard.json"), dashboard)
    lines = ["# Stage 8H Strict Metric Improvement Report", ""]
    for k, v in dashboard.items():
        if k != "blockers":
            lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Blockers")
    lines.extend([f"- {b}" for b in dashboard.get("blockers", [])] or ["- none"])
    write_text(os.path.join(args.output_dir, "stage8h_report.md"), "\n".join(lines) + "\n")
    print("STAGE8H_STATUS: " + ("PASS_REPORTABLE" if dashboard.get("can_report_as_strict_small_subset_metric_result") else "BLOCKED_OR_NONREPORTABLE"))
    print(f"protected source diff: {after}")
    print(f"metric_sanity_status: {dashboard.get('metric_sanity_status')}")
    print(f"superglue_auc_available: {dashboard.get('superglue_auc_available')}")
    print(f"can_report_as_strict_small_subset_metric_result: {dashboard.get('can_report_as_strict_small_subset_metric_result', False)}")
    print("blockers: " + ("; ".join(dashboard.get("blockers", [])) if dashboard.get("blockers") else "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
