import argparse
import csv
import json
import os
import subprocess
import sys
from typing import Dict, Iterable, List, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import GMatcherMiniAdapter
from experiments.fgap_gmatcher_mini.local_subgraph_matching import run_all_local_subgraphs
from experiments.fgap_gmatcher_mini.match_aggregation import aggregate_partition_matches
from experiments.fgap_stage4.scannet_pose_metrics import load_pair_metadata, pair_id_from_names
from experiments.fgap_stage8.partition_calibration import build_calibrated_partition
from experiments.fgap_stage8.run_stage8_strict_fidelity_scannet import (
    load_graphs,
    run_diffusion_stage,
    run_measured_sensitivity_stage,
    run_student_stage,
)
from experiments.fgap_stage8.scannet_affinity_recalibration import (
    affinity_configs,
    apply_affinity_config_to_graphs,
)
from experiments.fgap_stage8.scannet_edge_feature_rebuild import (
    apply_edge_config_to_graphs,
    edge_configs,
)
from experiments.fgap_stage8.scannet_graphnet_adapter_audit import (
    graphnet_failure_diagnostics,
    match_overlap_with_superglue,
    selected_match_rank,
    summarize_diagnostics,
)
from experiments.fgap_stage8.scannet_match_quality_recovery import (
    joint_partition_configs,
    select_auc_priority,
    select_balanced,
)
from experiments.fgap_stage8.scannet_superglue_eval_adapter import (
    evaluate_existing_superglue_npz,
    evaluate_matches_official_style,
    official_scaled_pose,
    summarize_metrics,
)


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_json(path: str, obj: Dict[str, object]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_csv(path: str, fieldnames: Iterable[str], rows: List[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def union_fieldnames(rows: List[Dict[str, object]]) -> List[str]:
    fields = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fields.append(key)
    return fields or ["empty"]


def read_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path: str) -> List[Dict[str, object]]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def protected_diff() -> str:
    result = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return result.stdout.strip()


def write_protected(path: str) -> str:
    diff = protected_diff()
    write_text(path, diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    return "DIRTY" if diff else "CLEAN"


def valid_pair_ids(stage8ij_dir: str) -> List[str]:
    rows = read_csv(os.path.join(stage8ij_dir, "stage8i_d_valid_pairs", "valid_pair_candidates.csv"))
    return [r["pair_id"] for r in rows if str(r.get("valid_pair")).lower() == "true"]


def meta_map(args):
    return {pair_id_from_names(m.image0, m.image1): m for m in load_pair_metadata(args.pair_list, None)}


def graph_subset(args, ids: List[str]):
    graphs = load_graphs(args.pair_list, args.descriptor_npz_dir, 9999, 64)
    by_id = {g.pair_id: g for g in graphs}
    return [by_id[i] for i in ids if i in by_id]


def variant_graphs(args, ids: List[str], affinity_cfg: Dict[str, object], edge_cfg: Dict[str, object]):
    graphs = graph_subset(args, ids)
    graphs = apply_affinity_config_to_graphs(graphs, args.superglue_npz_dir, affinity_cfg)
    graphs = apply_edge_config_to_graphs(graphs, edge_cfg, args.superglue_npz_dir)
    return graphs


def metric_for_matches(args, graph, matches, convention: Dict[str, object]):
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
    rows, cuts, match_items = [], [], []
    local_ok, agg_ok = [], []
    for graph in graphs:
        bundle = build_calibrated_partition(
            graph,
            sens_by_pair[graph.pair_id]["node_sensitivity"],
            sens_by_pair[graph.pair_id]["edge_sensitivity"],
            **cfg,
        )
        adapter = GMatcherMiniAdapter(strict_method=True, allow_fallback=False, allow_cpu_scs_backend_override=True)
        local = run_all_local_subgraphs(adapter, graph, bundle["subgraphs"])
        agg = aggregate_partition_matches(local["local_results"])
        matches = np.asarray(agg["assignments"], dtype=np.int64)
        metric = metric_for_matches(args, graph, matches, convention)
        cand_red = float(bundle["partition_metadata"]["candidate_reduction"])
        local_success = all(bool(r.get("valid_local_result")) for r in local["local_results"]) if local["local_results"] else False
        agg_success = bool(agg.get("aggregation_valid"))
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
            "metric_status": metric["metric_status"],
            "Cand.Red.": cand_red,
            "num_subgraphs": len(bundle["subgraphs"]),
            "local_graphnet_success": local_success,
            "aggregation_success": agg_success,
            "conflict_count": int(agg.get("conflict_count", 0)),
            "affinity_id": getattr(graph, "adapter_variant", "").split("+")[0],
            "adapter_variant": getattr(graph, "adapter_variant", ""),
        }
        rows.append(row)
        cuts.append({"pair_id": graph.pair_id, **bundle["partition_metadata"]})
        match_items.append({"graph": graph, "matches": matches, "metric": metric, "local": local, "aggregation": agg})
        local_ok.append(local_success)
        agg_ok.append(agg_success)
    summary = summarize_metrics(rows, args.superglue_root)
    summary.update(
        {
            "method": method,
            "Cand.Red.": float(np.mean([r["Cand.Red."] for r in rows])) if rows else 0.0,
            "local_graphnet_success_rate": float(np.mean(local_ok)) if local_ok else 0.0,
            "aggregation_success_rate": float(np.mean(agg_ok)) if agg_ok else 0.0,
            "low_minus_high_cut_rate": float(np.mean([float(r.get("low_minus_high_cut_rate", 0.0)) for r in cuts])) if cuts else 0.0,
        }
    )
    return rows, cuts, summary, match_items


def strict_eval_variant(args, ids, affinity_cfg, edge_cfg, partition_cfg, convention, student, diffusion, stage_dir, method):
    graphs = variant_graphs(args, ids, affinity_cfg, edge_cfg)
    sens = get_or_run_sensitivity(graphs, stage_dir, student, diffusion)
    return eval_config(args, graphs, sens, partition_cfg, convention, method)


def sensitivity_cache(stage_dir: str, graphs) -> Dict[str, object]:
    node_path = os.path.join(stage_dir, "stage8d_measured_sensitivity", "node_sensitivity.csv")
    edge_path = os.path.join(stage_dir, "stage8d_measured_sensitivity", "edge_sensitivity.csv")
    if not (os.path.exists(node_path) and os.path.exists(edge_path)):
        return {}
    node_rows = read_csv(node_path)
    edge_rows = read_csv(edge_path)
    by_pair = {}
    graph_map = {g.pair_id: g for g in graphs}
    for pid, graph in graph_map.items():
        by_pair[pid] = {
            "node_sensitivity": np.zeros((len(graph.keypoints0) + len(graph.keypoints1),), dtype=np.float32),
            "edge_sensitivity": np.zeros((len(graph.edges0) + len(graph.edges1),), dtype=np.float32),
        }
    for row in node_rows:
        pid = row.get("pair_id", "")
        if pid not in by_pair:
            continue
        graph = graph_map[pid]
        local = int(row["node_id"])
        side = row["graph_side"]
        idx = local if side == "source" else len(graph.keypoints0) + local
        if 0 <= idx < len(by_pair[pid]["node_sensitivity"]):
            by_pair[pid]["node_sensitivity"][idx] = float(row["node_sensitivity"])
    for row in edge_rows:
        pid = row.get("pair_id", "")
        if pid not in by_pair:
            continue
        graph = graph_map[pid]
        local = int(row["edge_id"])
        side = row["graph_side"]
        idx = local if side == "src" else len(graph.edges0) + local
        if 0 <= idx < len(by_pair[pid]["edge_sensitivity"]):
            by_pair[pid]["edge_sensitivity"][idx] = float(row["edge_sensitivity"])
    return by_pair


def get_or_run_sensitivity(graphs, stage_dir: str, student, diffusion) -> Dict[str, object]:
    cached = sensitivity_cache(stage_dir, graphs)
    if cached and len(cached) == len(graphs):
        return cached
    return run_measured_sensitivity_stage(graphs, stage_dir, student["model"], diffusion["bundle"], 8, 8)["sensitivity_by_pair"]


def run_superglue_subset(args, ids):
    rows, _ = evaluate_existing_superglue_npz(args.pair_list, args.image_root, args.superglue_root, args.superglue_npz_dir, max_pairs=-1)
    rows = [dict(r, method="SuperGlue-Sanity") for r in rows if r["pair_id"] in ids]
    summary = summarize_metrics(rows, args.superglue_root)
    summary["method"] = "SuperGlue-Sanity"
    return rows, summary


def base_partition_cfg():
    return {
        "candidate_reduction_target": 0.50,
        "max_subgraph_size": 64,
        "min_candidates_per_node": 8,
        "sensitivity_keep_weight": 2.0,
        "edge_sensitivity_keep_weight": 2.0,
        "patch_protect_weight": 0.25,
        "overlap_penalty_weight": 0.1,
        "preserve_top_sensitivity_edges": 0.30,
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--superglue_root", default="external/SuperGluePretrainedNetwork")
    p.add_argument("--image_root", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_images")
    p.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    p.add_argument("--superglue_npz_dir", default="outputs/fgap_stage4c_scannet_mini/superglue_npz")
    p.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    p.add_argument("--stage8ij_dir", default="outputs/fgap_stage8ij_scannet_recovery")
    p.add_argument("--stage8k_dir", default="outputs/fgap_stage8k_scannet_performance_optimization")
    p.add_argument("--run_graphnet_vs_superglue_diagnostic", action="store_true")
    p.add_argument("--run_affinity_recalibration", action="store_true")
    p.add_argument("--run_edge_feature_rebuild", action="store_true")
    p.add_argument("--run_joint_adapter_search", action="store_true")
    p.add_argument("--run_eval", action="store_true")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", default="outputs/fgap_stage8l_scannet_adapter_recovery")
    return p.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    args.meta_by_pair = meta_map(args)
    before = write_protected(os.path.join(args.output_dir, "protected_source_diff_before_stage8l.txt"))
    dashboard = {"protected_source_diff": before, "forbidden_fallback_used": False, "blockers": []}
    if before != "CLEAN":
        dashboard["blockers"].append("PROTECTED_SOURCE_DIFF_BEFORE_STAGE8L")

    with open(os.path.join(args.stage8ij_dir, "stage8i_c_convention_search", "best_convention.json"), "r", encoding="utf-8") as f:
        convention = json.load(f)
    ids = valid_pair_ids(args.stage8ij_dir)
    tune_ids, eval_ids = ids[:3], ids[3:9]
    dashboard["tune_pair_count"] = len(tune_ids)
    dashboard["eval_pair_count"] = len(eval_ids)

    base_graphs = graph_subset(args, tune_ids + eval_ids)
    teacher_rows = read_jsonl(os.path.join(args.stage8ij_dir, "stage8j_valid_pair_strict_fapmatcher", "combined_scannet_llm_parsed.jsonl"))
    teacher_info = {"parsed_rows": [r for r in teacher_rows if r.get("pair_id") in tune_ids]}
    diffusion = run_diffusion_stage(base_graphs, args.output_dir, 500)
    student = run_student_stage(graph_subset(args, tune_ids), args.output_dir, teacher_info)

    aff_cfgs = affinity_configs()
    edge_cfgs = edge_configs()
    default_aff = aff_cfgs[0]
    default_edge = edge_cfgs[0]
    p_cfg = base_partition_cfg()

    # Diagnostic with the old Stage 8K-style adapter inputs.
    diag_match_items = []
    if args.run_graphnet_vs_superglue_diagnostic:
        diag_dir = os.path.join(args.output_dir, "stage8l_a_graphnet_vs_superglue")
        rows, _, _, diag_match_items = strict_eval_variant(
            args, tune_ids + eval_ids, default_aff, default_edge, p_cfg, convention, student, diffusion, os.path.join(diag_dir, "strict_eval"), "GraphNet-Default-Diagnostic"
        )
        overlap_rows, rank_rows, failure_rows = [], [], []
        for item in diag_match_items:
            graph = item["graph"]
            matches = item["matches"]
            overlap_rows.append(match_overlap_with_superglue(graph, matches, args.superglue_npz_dir))
            rank_rows.extend(selected_match_rank(graph, matches, args.superglue_npz_dir))
            failure_rows.append(graphnet_failure_diagnostics(graph, matches, item["metric"], args.superglue_npz_dir))
        write_csv(os.path.join(diag_dir, "match_overlap_with_superglue.csv"), list(overlap_rows[0].keys()), overlap_rows)
        write_csv(os.path.join(diag_dir, "graphnet_selected_match_rank.csv"), list(rank_rows[0].keys()) if rank_rows else ["pair_id"], rank_rows)
        write_csv(os.path.join(diag_dir, "graphnet_inlier_failure_diagnostics.csv"), list(failure_rows[0].keys()), failure_rows)
        diag_summary = summarize_diagnostics(failure_rows)
        write_text(os.path.join(diag_dir, "graphnet_vs_superglue_report.md"), json.dumps(diag_summary, indent=2) + "\n")
        dashboard["graphnet_vs_superglue_diagnostic"] = diag_summary

    aff_rows = []
    if args.run_affinity_recalibration:
        aff_dir = os.path.join(args.output_dir, "stage8l_b_affinity_recalibration")
        existing_aff = os.path.join(aff_dir, "affinity_variant_tune_results.csv")
        if os.path.exists(existing_aff):
            aff_rows = read_csv(existing_aff)
            selected_aff = select_auc_priority(aff_rows)
        else:
            for cfg in aff_cfgs:
                _, _, summary, _ = strict_eval_variant(
                    args, tune_ids, cfg, default_edge, p_cfg, convention, student, diffusion, os.path.join(aff_dir, "subruns", str(cfg["affinity_id"])), f"affinity_{cfg['affinity_id']}"
                )
                aff_rows.append({"affinity_id": cfg["affinity_id"], **cfg, **summary, "valid_config": summary["local_graphnet_success_rate"] == 1.0 and summary["aggregation_success_rate"] == 1.0})
            selected_aff = select_auc_priority(aff_rows)
            write_csv(os.path.join(aff_dir, "affinity_variant_tune_results.csv"), list(aff_rows[0].keys()), aff_rows)
            write_json(os.path.join(aff_dir, "selected_affinity_config.json"), selected_aff)
            write_text(os.path.join(aff_dir, "affinity_recalibration_report.md"), f"selected_affinity_config: {selected_aff}\n")
        dashboard["selected_affinity_config"] = selected_aff
    else:
        aff_selected_path = os.path.join(args.output_dir, "stage8l_b_affinity_recalibration", "selected_affinity_config.json")
        if os.path.exists(aff_selected_path):
            with open(aff_selected_path, "r", encoding="utf-8") as f:
                selected_aff = json.load(f)
        else:
            selected_aff = {**default_aff, "affinity_id": default_aff["affinity_id"]}

    edge_rows = []
    selected_aff_cfg = next((c for c in aff_cfgs if c["affinity_id"] == selected_aff["affinity_id"]), default_aff)
    if args.run_edge_feature_rebuild:
        edge_dir = os.path.join(args.output_dir, "stage8l_c_edge_feature_rebuild")
        existing_edge = os.path.join(edge_dir, "edge_variant_tune_results.csv")
        if os.path.exists(existing_edge):
            edge_rows = read_csv(existing_edge)
            selected_edge = select_auc_priority(edge_rows)
        else:
            for cfg in edge_cfgs:
                _, _, summary, _ = strict_eval_variant(
                    args, tune_ids, selected_aff_cfg, cfg, p_cfg, convention, student, diffusion, os.path.join(edge_dir, "subruns", str(cfg["edge_id"])), f"edge_{cfg['edge_id']}"
                )
                edge_rows.append({"edge_id": cfg["edge_id"], **cfg, **summary, "valid_config": summary["local_graphnet_success_rate"] == 1.0 and summary["aggregation_success_rate"] == 1.0})
            selected_edge = select_auc_priority(edge_rows)
            write_csv(os.path.join(edge_dir, "edge_variant_tune_results.csv"), list(edge_rows[0].keys()), edge_rows)
            write_json(os.path.join(edge_dir, "selected_edge_config.json"), selected_edge)
            write_text(os.path.join(edge_dir, "edge_feature_rebuild_report.md"), f"selected_edge_config: {selected_edge}\n")
        dashboard["selected_edge_config"] = selected_edge
    else:
        edge_selected_path = os.path.join(args.output_dir, "stage8l_c_edge_feature_rebuild", "selected_edge_config.json")
        if os.path.exists(edge_selected_path):
            with open(edge_selected_path, "r", encoding="utf-8") as f:
                selected_edge = json.load(f)
        else:
            selected_edge = {**default_edge, "edge_id": default_edge["edge_id"]}

    selected_auc = selected_bal = None
    if args.run_joint_adapter_search:
        joint_dir = os.path.join(args.output_dir, "stage8l_d_joint_adapter_search")
        top_aff_ids = [r["affinity_id"] for r in sorted(aff_rows or [selected_aff], key=lambda r: (float(r.get("AUC@20", 0)), float(r.get("P", 0))), reverse=True)[:2]]
        top_edge_ids = [r["edge_id"] for r in sorted(edge_rows or [selected_edge], key=lambda r: (float(r.get("AUC@20", 0)), float(r.get("P", 0))), reverse=True)[:2]]
        joint_rows = []
        for aff_id in top_aff_ids:
            aff_cfg = next(c for c in aff_cfgs if c["affinity_id"] == aff_id)
            for edge_id in top_edge_ids:
                edge_cfg = next(c for c in edge_cfgs if c["edge_id"] == edge_id)
                graphs = variant_graphs(args, tune_ids, aff_cfg, edge_cfg)
                sens = get_or_run_sensitivity(graphs, os.path.join(joint_dir, "subruns", f"{aff_id}_{edge_id}"), student, diffusion)
                for cid, cfg in enumerate(joint_partition_configs()):
                    _, _, summary, _ = eval_config(args, graphs, sens, cfg, convention, f"joint_{aff_id}_{edge_id}_{cid}")
                    joint_rows.append(
                        {
                            "joint_id": f"{aff_id}_{edge_id}_{cid}",
                            "affinity_id": aff_id,
                            "edge_id": edge_id,
                            "partition_config_id": cid,
                            **cfg,
                            **summary,
                            "valid_config": summary["local_graphnet_success_rate"] == 1.0 and summary["aggregation_success_rate"] == 1.0,
                        }
                    )
        selected_auc = select_auc_priority(joint_rows)
        selected_bal = select_balanced(joint_rows)
        write_csv(os.path.join(joint_dir, "joint_adapter_tune_results.csv"), list(joint_rows[0].keys()), joint_rows)
        write_json(os.path.join(joint_dir, "selected_adapter_auc_priority.json"), selected_auc)
        write_json(os.path.join(joint_dir, "selected_adapter_balanced.json"), selected_bal)
        write_text(os.path.join(joint_dir, "joint_adapter_search_report.md"), f"selected_auc: {selected_auc}\nselected_balanced: {selected_bal}\n")
        dashboard["selected_joint_adapter_config"] = selected_auc
    else:
        auc_path = os.path.join(args.output_dir, "stage8l_d_joint_adapter_search", "selected_adapter_auc_priority.json")
        bal_path = os.path.join(args.output_dir, "stage8l_d_joint_adapter_search", "selected_adapter_balanced.json")
        if os.path.exists(auc_path):
            with open(auc_path, "r", encoding="utf-8") as f:
                selected_auc = json.load(f)
        if os.path.exists(bal_path):
            with open(bal_path, "r", encoding="utf-8") as f:
                selected_bal = json.load(f)

    if args.run_eval:
        eval_dir = os.path.join(args.output_dir, "stage8l_e_eval_results")
        sg_rows, sg_summary = run_superglue_subset(args, eval_ids)
        old_summary_rows = read_csv(os.path.join(args.stage8k_dir, "stage8k_e_eval_results", "eval_method_summary.csv"))
        old_stage8k = next((r for r in old_summary_rows if r.get("method") == "Stage8K-AUC-Priority"), {})
        if selected_auc is None:
            selected_auc = {**selected_aff, **selected_edge, **p_cfg, "affinity_id": selected_aff["affinity_id"], "edge_id": selected_edge["edge_id"]}
        if selected_bal is None:
            selected_bal = selected_auc

        def cfg_parts(selected):
            aff = next(c for c in aff_cfgs if c["affinity_id"] == selected["affinity_id"])
            edge = next(c for c in edge_cfgs if c["edge_id"] == selected["edge_id"])
            part = {k: selected[k] for k in p_cfg}
            return aff, edge, part

        auc_aff, auc_edge, auc_part = cfg_parts(selected_auc)
        bal_aff, bal_edge, bal_part = cfg_parts(selected_bal)
        auc_rows, _, auc_summary, _ = strict_eval_variant(args, eval_ids, auc_aff, auc_edge, auc_part, convention, student, diffusion, os.path.join(eval_dir, "auc_priority_subrun"), "Stage8L-AUC-Priority")
        bal_rows, _, bal_summary, _ = strict_eval_variant(args, eval_ids, bal_aff, bal_edge, bal_part, convention, student, diffusion, os.path.join(eval_dir, "balanced_subrun"), "Stage8L-Balanced")
        summaries = [sg_summary, auc_summary, bal_summary]
        if old_stage8k:
            old_stage8k = {k: (float(v) if k in {"AUC@5", "AUC@10", "AUC@20", "P", "MS", "Cand.Red.", "local_graphnet_success_rate", "aggregation_success_rate"} and v != "" else v) for k, v in old_stage8k.items()}
            summaries.insert(1, old_stage8k)
        all_rows = sg_rows + auc_rows + bal_rows
        write_csv(os.path.join(eval_dir, "eval_method_summary.csv"), union_fieldnames(summaries), summaries)
        write_csv(os.path.join(eval_dir, "eval_pair_metrics.csv"), union_fieldnames(all_rows), all_rows)
        write_csv(os.path.join(eval_dir, "eval_pose_errors.csv"), ["pair_id", "method", "pose_error_max"], [{"pair_id": r["pair_id"], "method": r.get("method", ""), "pose_error_max": r["pose_error_max"]} for r in all_rows])
        write_text(os.path.join(eval_dir, "eval_report.md"), f"old_stage8k: {old_stage8k}\nauc_priority: {auc_summary}\nbalanced: {bal_summary}\n")
        dashboard["old_stage8k_eval_metrics"] = old_stage8k
        dashboard["stage8l_auc_priority_eval_metrics"] = auc_summary
        dashboard["stage8l_balanced_eval_metrics"] = bal_summary
        base_auc20 = float(old_stage8k.get("AUC@20", 0.0) or 0.0)
        base_p = float(old_stage8k.get("P", 0.0) or 0.0)
        base_ms = float(old_stage8k.get("MS", 0.0) or 0.0)
        best_eval = auc_summary if (float(auc_summary["AUC@20"]), float(auc_summary["P"])) >= (float(bal_summary["AUC@20"]), float(bal_summary["P"])) else bal_summary
        dashboard["AUC20_improved"] = float(best_eval["AUC@20"]) > base_auc20
        dashboard["P_improved"] = float(best_eval["P"]) > base_p
        dashboard["MS_improved"] = float(best_eval["MS"]) > base_ms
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

    after = write_protected(os.path.join(args.output_dir, "protected_source_diff_after_stage8l.txt"))
    dashboard["protected_source_diff_after"] = after
    if after != "CLEAN":
        dashboard["blockers"].append("PROTECTED_SOURCE_DIFF_AFTER_STAGE8L")
    write_json(os.path.join(args.output_dir, "stage8l_dashboard.json"), dashboard)
    report = ["# Stage 8L ScanNet Adapter Recovery Report", ""]
    for k, v in dashboard.items():
        if k != "blockers":
            report.append(f"- {k}: {v}")
    report.append("\n## Blockers")
    report.extend([f"- {b}" for b in dashboard["blockers"]] or ["- none"])
    write_text(os.path.join(args.output_dir, "stage8l_report.md"), "\n".join(report) + "\n")
    print("STAGE8L_STATUS: " + ("REPORTABLE" if dashboard.get("can_update_chapter4_scannet_table") else "NONREPORTABLE"))
    print(f"protected source diff: {after}")
    print(f"can_update_chapter4_scannet_table: {dashboard.get('can_update_chapter4_scannet_table', False)}")
    print(f"can_claim_scannet_auc_improvement: {dashboard.get('can_claim_scannet_auc_improvement', False)}")
    print("blockers: " + ("; ".join(dashboard["blockers"]) if dashboard["blockers"] else "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
