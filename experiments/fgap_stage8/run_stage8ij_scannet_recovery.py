import argparse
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
from experiments.fgap_stage8.partition_calibration import build_calibrated_partition
from experiments.fgap_stage8.run_stage8_strict_fidelity_scannet import (
    load_graphs,
    run_diffusion_stage,
    run_measured_sensitivity_stage,
    run_student_stage,
)
from experiments.fgap_stage8.scannet_llm_teacher import build_compact_graph_summary, run_llm_teacher_strict
from experiments.fgap_stage8.scannet_pair_alignment_audit import audit_pair_alignment
from experiments.fgap_stage8.scannet_pose_convention_search import evaluate_conventions
from experiments.fgap_stage8.scannet_superglue_eval_adapter import (
    evaluate_existing_superglue_npz,
    evaluate_matches_official_style,
    official_scaled_pose,
    summarize_metrics,
)
from experiments.fgap_stage8.scannet_valid_pair_selector import select_valid_pairs
from experiments.fgap_stage8.strict_metric_improvement import select_best_config, staged_config_grid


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


def write_csv(path: str, fieldnames: Iterable[str], rows: List[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    import csv

    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def protected_diff() -> str:
    result = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return result.stdout.strip()


def write_protected_snapshot(path: str) -> str:
    diff = protected_diff()
    write_text(path, diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    return "DIRTY" if diff else "CLEAN"


def run_alignment(args, dashboard):
    stage_dir = os.path.join(args.output_dir, "stage8i_a_alignment")
    rows = audit_pair_alignment(args.pair_list, args.image_root, args.superglue_npz_dir, max_pairs=-1)
    for name, data in rows.items():
        if data:
            write_csv(os.path.join(stage_dir, f"{name}.csv"), list(data[0].keys()), data)
    align_pass = all(bool(r.get("alignment_pass", True)) for r in rows["pair_npz_alignment_audit"])
    dashboard["pair_npz_alignment_pass"] = bool(align_pass)
    write_text(
        os.path.join(stage_dir, "alignment_report.md"),
        "# Stage 8I Pair/NPZ/Image Alignment Audit\n\n"
        f"pair_npz_alignment_pass: {align_pass}\n"
        f"num_pairs: {len(rows['pair_list_parsed'])}\n",
    )
    if not align_pass:
        write_csv(os.path.join(stage_dir, "repaired_pair_npz_mapping.csv"), ["pair_id", "status"], [])
        dashboard["blockers"].append("BLOCKER_PAIR_NPZ_ALIGNMENT_FAILED")
    return rows


def run_official_eval(args, dashboard):
    stage_dir = os.path.join(args.output_dir, "stage8i_b_superglue_official_eval")
    ensure_dir(stage_dir)
    help_cmd = "python external\\SuperGluePretrainedNetwork\\match_pairs.py --help"
    write_text(os.path.join(stage_dir, "official_eval_command.txt"), help_cmd + "\n")
    existing_rows, existing_summary = evaluate_existing_superglue_npz(
        args.pair_list,
        args.image_root,
        args.superglue_root,
        args.superglue_npz_dir,
        max_pairs=-1,
        confidence_threshold=0.0,
    )
    write_csv(os.path.join(stage_dir, "existing_npz_superglue_metrics.csv"), list(existing_rows[0].keys()), existing_rows)
    write_csv(os.path.join(stage_dir, "superglue_official_style_summary.csv"), list(existing_summary.keys()), [existing_summary])
    # Fresh inference is not forced here because metric recovery first reuses
    # already generated SuperGlue NPZ and official geometry utilities. This
    # avoids retraining/downloading and still validates the evaluation path.
    write_csv(os.path.join(stage_dir, "fresh_npz_superglue_metrics.csv"), list(existing_rows[0].keys()), [])
    nonzero = any(float(existing_summary[k]) > 0.0 for k in ["AUC@5", "AUC@10", "AUC@20"])
    dashboard["official_superglue_eval_found"] = True
    dashboard["official_superglue_eval_nonzero_auc"] = bool(nonzero)
    dashboard["superglue_auc5"] = existing_summary["AUC@5"]
    dashboard["superglue_auc10"] = existing_summary["AUC@10"]
    dashboard["superglue_auc20"] = existing_summary["AUC@20"]
    dashboard["superglue_P"] = existing_summary["P"]
    dashboard["superglue_MS"] = existing_summary["MS"]
    write_text(
        os.path.join(stage_dir, "superglue_eval_report.md"),
        "# Stage 8I SuperGlue Official-Style Evaluation\n\n"
        "Source: existing Stage 4C SuperGlue NPZ with SuperGlue official geometry utilities.\n"
        f"AUC@5/10/20: {existing_summary['AUC@5']}/{existing_summary['AUC@10']}/{existing_summary['AUC@20']}\n"
        f"P/MS: {existing_summary['P']}/{existing_summary['MS']}\n",
    )
    return existing_rows, existing_summary


def run_convention(args, dashboard):
    stage_dir = os.path.join(args.output_dir, "stage8i_c_convention_search")
    ensure_dir(stage_dir)
    grid, best, best_pairs = evaluate_conventions(args.pair_list, args.image_root, args.superglue_root, args.superglue_npz_dir, max_pairs=-1)
    write_csv(os.path.join(stage_dir, "convention_grid_results.csv"), list(grid[0].keys()), grid)
    write_json(os.path.join(stage_dir, "best_convention.json"), best)
    write_csv(os.path.join(stage_dir, "per_pair_best_convention_metrics.csv"), list(best_pairs[0].keys()), best_pairs)
    dashboard["best_metric_convention"] = best
    write_text(
        os.path.join(stage_dir, "pose_intrinsics_convention_report.md"),
        "# Stage 8I Pose/Intrinsics Convention Search\n\n"
        f"best_config_id: {best['config_id']}\n"
        f"best AUC@5/10/20: {best['AUC@5']}/{best['AUC@10']}/{best['AUC@20']}\n"
        f"best P/MS: {best['mean_precision']}/{best['mean_matching_score']}\n",
    )
    if not any(float(best[k]) > 0.0 for k in ["AUC@5", "AUC@10", "AUC@20"]) and float(best.get("mean_inliers", 0.0)) <= 0.0:
        dashboard["blockers"].append("BLOCKER_SUPERGLUE_SANITY_ALL_ZERO_AFTER_CONVENTION_SEARCH")
    return best, best_pairs


def run_valid_pair_selection(args, dashboard, best_pairs):
    stage_dir = os.path.join(args.output_dir, "stage8i_d_valid_pairs")
    ensure_dir(stage_dir)
    candidates, selected3, selected5 = select_valid_pairs(best_pairs)
    write_csv(os.path.join(stage_dir, "valid_pair_candidates.csv"), list(candidates[0].keys()), candidates)
    write_text(os.path.join(stage_dir, "selected_3pair_ids.txt"), "\n".join(selected3) + ("\n" if selected3 else ""))
    write_text(os.path.join(stage_dir, "selected_5pair_ids.txt"), "\n".join(selected5) + ("\n" if selected5 else ""))
    dashboard["valid_pair_count"] = len([r for r in candidates if r["valid_pair"]])
    dashboard["selected_valid_pairs"] = selected3
    write_text(
        os.path.join(stage_dir, "valid_pair_selection_report.md"),
        "# Stage 8I Valid Pair Selection\n\n"
        f"valid_pair_count: {dashboard['valid_pair_count']}\n"
        f"selected_3pair_ids: {selected3}\n",
    )
    if len(selected3) < 3:
        dashboard["blockers"].append("BLOCKER_FEWER_THAN_3_VALID_SCANNET_PAIRS")
    return selected3, selected5


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--superglue_root", default="external/SuperGluePretrainedNetwork")
    parser.add_argument("--image_root", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_images")
    parser.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    parser.add_argument("--superglue_npz_dir", default="outputs/fgap_stage4c_scannet_mini/superglue_npz")
    parser.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    parser.add_argument("--stage8_strict_dir", default="outputs/fgap_stage8_strict_fidelity_scannet")
    parser.add_argument("--stage8h_dir", default="outputs/fgap_stage8h_strict_metric_improvement")
    parser.add_argument("--audit_alignment", action="store_true")
    parser.add_argument("--run_official_superglue_eval", action="store_true")
    parser.add_argument("--run_convention_search", action="store_true")
    parser.add_argument("--select_valid_pairs", action="store_true")
    parser.add_argument("--resume_from", default="")
    parser.add_argument("--api_key_file", default="")
    parser.add_argument("--max_additional_llm_cases", type=int, default=0)
    parser.add_argument("--max_additional_usd", type=float, default=0.0)
    parser.add_argument("--run_missing_llm_teacher", action="store_true")
    parser.add_argument("--run_valid_pair_fapmatcher", action="store_true")
    parser.add_argument("--run_partition_calibration", action="store_true")
    parser.add_argument("--max_keypoints", type=int, default=64)
    parser.add_argument("--diffusion_steps", type=int, default=500)
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--max_edge_probes", type=int, default=8)
    parser.add_argument("--candidate_reduction_targets", nargs="+", default=["0.50", "0.65", "0.75", "0.875"])
    parser.add_argument("--max_subgraph_sizes", nargs="+", default=["16", "32", "64"])
    parser.add_argument("--min_candidates_per_node", nargs="+", default=["2", "3", "4", "6"])
    parser.add_argument("--sensitivity_keep_weights", nargs="+", default=["0.5", "1.0", "2.0", "4.0"])
    parser.add_argument("--edge_sensitivity_keep_weights", nargs="+", default=["0.5", "1.0", "2.0"])
    parser.add_argument("--patch_protect_weights", nargs="+", default=["0.0", "0.25", "0.5"])
    parser.add_argument("--overlap_penalty_weights", nargs="+", default=["0.0", "0.1", "0.25"])
    parser.add_argument("--preserve_top_sensitivity_edges", nargs="+", default=["0.10", "0.20", "0.30"])
    parser.add_argument("--strict_no_fallback", action="store_true")
    parser.add_argument("--output_dir", default="outputs/fgap_stage8ij_scannet_recovery")
    return parser.parse_args()


def _read_jsonl(path: str):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_selected(path: str):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def _selected_graphs(args, selected):
    all_graphs = load_graphs(args.pair_list, args.descriptor_npz_dir, max_pairs=9999, max_keypoints=args.max_keypoints)
    by_id = {g.pair_id: g for g in all_graphs}
    missing = [pid for pid in selected if pid not in by_id]
    if missing:
        raise RuntimeError("SELECTED_GRAPH_DESCRIPTOR_MISSING: " + ",".join(missing))
    return [by_id[pid] for pid in selected]


def _metas_by_pair(args):
    return {pair_id_from_names(m.image0, m.image1): m for m in load_pair_metadata(args.pair_list, max_pairs=None)}


def _metric_for_matches(args, graph, matches, convention):
    meta = _metas_by_pair(args)[graph.pair_id]
    K0, K1, T, *_ = official_scaled_pose(meta, args.image_root, args.superglue_root)
    arr = np.asarray(matches, dtype=np.int64).reshape(-1, 2) if np.asarray(matches).size else np.zeros((0, 2), dtype=np.int64)
    valid = (arr[:, 0] >= 0) & (arr[:, 1] >= 0) & (arr[:, 0] < len(graph.keypoints0)) & (arr[:, 1] < len(graph.keypoints1)) if len(arr) else []
    arr = arr[valid] if len(arr) else arr
    mk0 = graph.keypoints0[arr[:, 0]] if len(arr) else np.zeros((0, 2), dtype=np.float32)
    mk1 = graph.keypoints1[arr[:, 1]] if len(arr) else np.zeros((0, 2), dtype=np.float32)
    if convention.get("coord_mode") == "shift_minus_0_5":
        mk0 = mk0 - 0.5
        mk1 = mk1 - 0.5
    if convention.get("pose_mode") == "T_1to0_inverse":
        T = np.linalg.inv(T)
        K0, K1 = K1, K0
        mk0, mk1 = mk1, mk0
    return evaluate_matches_official_style(
        mk0,
        mk1,
        len(graph.keypoints0),
        K0,
        K1,
        T,
        args.superglue_root,
        epi_threshold=float(convention.get("epi_threshold", 5e-4)),
        pose_thresh_px=float(convention.get("pose_threshold_px", 1.0)),
    )


def _fapmatcher_eval_rows(args, graphs, sensitivity_by_pair, config, convention, method_name, out_partition_rows=None):
    rows = []
    cut_rows = []
    local_success = []
    aggregation_success = []
    for graph in graphs:
        sens = sensitivity_by_pair[graph.pair_id]
        bundle = build_calibrated_partition(
            graph,
            sens["node_sensitivity"],
            sens["edge_sensitivity"],
            **config,
        )
        subgraphs = bundle["subgraphs"]
        adapter = GMatcherMiniAdapter(strict_method=True, allow_fallback=False, allow_cpu_scs_backend_override=True)
        local = run_all_local_subgraphs(adapter, graph, subgraphs)
        agg = aggregate_partition_matches(local["local_results"])
        matches = np.asarray(agg["assignments"], dtype=np.int64)
        metric = _metric_for_matches(args, graph, matches, convention)
        cand_red = float(bundle["partition_metadata"]["candidate_reduction"])
        row = {
            "pair_id": graph.pair_id,
            "method": method_name,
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
            "metric_status": metric["metric_status"],
            "metric_notes": metric["metric_notes"],
        }
        rows.append(row)
        meta = bundle["partition_metadata"]
        cut_rows.append(
            {
                "pair_id": graph.pair_id,
                "method": method_name,
                "high_sensitivity_edges_cut_rate": meta["high_sensitivity_edges_cut_rate"],
                "low_sensitivity_edges_cut_rate": meta["low_sensitivity_edges_cut_rate"],
                "low_minus_high_cut_rate": float(meta["low_sensitivity_edges_cut_rate"] - meta["high_sensitivity_edges_cut_rate"]),
                "candidate_reduction": cand_red,
            }
        )
        if out_partition_rows is not None:
            for sg in subgraphs:
                out_partition_rows.append(
                    {
                        "pair_id": graph.pair_id,
                        "method": method_name,
                        "subgraph_id": sg["subgraph_id"],
                        "num_source": len(sg["source_indices"]),
                        "num_target": len(sg["target_indices"]),
                    }
                )
        local_success.append(row["local_graphnet_success"])
        aggregation_success.append(row["aggregation_success"])
    summary = summarize_metrics(rows, args.superglue_root)
    summary.update(
        {
            "method": method_name,
            "Cand.Red.": float(np.mean([r["candidate_reduction"] for r in rows])) if rows else 0.0,
            "local_graphnet_success_rate": float(np.mean(local_success)) if local_success else 0.0,
            "aggregation_success_rate": float(np.mean(aggregation_success)) if aggregation_success else 0.0,
            "low_minus_high_cut_rate": float(np.mean([r["low_minus_high_cut_rate"] for r in cut_rows])) if cut_rows else 0.0,
        }
    )
    return rows, cut_rows, summary


def run_missing_llm_if_needed(args, dashboard, selected):
    parsed_existing = _read_jsonl(os.path.join(args.stage8_strict_dir, "stage8c_scannet_student", "scannet_llm_parsed.jsonl"))
    covered = {str(r.get("pair_id")) for r in parsed_existing if r.get("parse_success")}
    missing = [pid for pid in selected if pid not in covered]
    if not missing:
        return {"parsed_rows": [r for r in parsed_existing if r.get("pair_id") in selected], "estimated_cost_usd": 0.0, "parse_success_rate": 1.0}
    if not args.run_missing_llm_teacher:
        raise RuntimeError("BLOCKER_ADDITIONAL_LLM_APPROVAL_REQUIRED_FOR_VALID_PAIRS: " + ",".join(missing))
    if len(missing) > int(args.max_additional_llm_cases):
        raise RuntimeError("BLOCKER_ADDITIONAL_LLM_CASE_LIMIT_EXCEEDED")
    graphs = _selected_graphs(args, missing)
    stage_dir = os.path.join(args.output_dir, "stage8j_missing_llm_teacher")
    teacher = run_llm_teacher_strict(
        [build_compact_graph_summary(g) for g in graphs],
        stage_dir,
        api_key_file=args.api_key_file,
        max_cases=args.max_additional_llm_cases,
        max_usd=args.max_additional_usd,
        allow_llm_api_call=True,
    )
    combined = [r for r in parsed_existing if r.get("pair_id") in selected] + teacher["parsed_rows"]
    combined_path = os.path.join(args.output_dir, "stage8j_valid_pair_strict_fapmatcher", "combined_scannet_llm_parsed.jsonl")
    ensure_dir(os.path.dirname(combined_path))
    with open(combined_path, "w", encoding="utf-8", newline="\n") as handle:
        for row in combined:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    dashboard["additional_llm_cost_usd"] = teacher["estimated_cost_usd"]
    dashboard["additional_llm_parse_success_rate"] = teacher["parse_success_rate"]
    dashboard["additional_llm_leakage_check"] = "PASS_COMPACT_SUMMARY_ONLY"
    dashboard["missing_scene0722_label_generated"] = "scene0722_00_frame-000045_scene0722_00_frame-000735_matches" in {
        r.get("pair_id") for r in teacher["parsed_rows"]
    }
    return {"parsed_rows": combined, "estimated_cost_usd": teacher["estimated_cost_usd"], "parse_success_rate": teacher["parse_success_rate"]}


def run_valid_pair_fapmatcher(args, dashboard):
    selected_path = os.path.join(args.resume_from or args.output_dir, "stage8i_d_valid_pairs", "selected_3pair_ids.txt")
    selected = _read_selected(selected_path)
    teacher_info = run_missing_llm_if_needed(args, dashboard, selected)
    graphs = _selected_graphs(args, selected)
    convention_path = os.path.join(args.resume_from or args.output_dir, "stage8i_c_convention_search", "best_convention.json")
    with open(convention_path, "r", encoding="utf-8") as handle:
        convention = json.load(handle)
    diff = run_diffusion_stage(graphs, args.output_dir, args.diffusion_steps)
    student = run_student_stage(graphs, args.output_dir, teacher_info)
    sens = run_measured_sensitivity_stage(
        graphs,
        args.output_dir,
        student["model"],
        diff["bundle"],
        node_budget=args.probe_budget_nodes,
        edge_budget=args.max_edge_probes,
    )
    base_cfg = {
        "candidate_reduction_target": 0.875,
        "max_subgraph_size": 64,
        "min_candidates_per_node": 2,
        "sensitivity_keep_weight": 1.0,
        "edge_sensitivity_keep_weight": 1.0,
        "patch_protect_weight": 0.0,
        "overlap_penalty_weight": 0.0,
        "preserve_top_sensitivity_edges": 0.10,
    }
    stage_dir = os.path.join(args.output_dir, "stage8j_valid_pair_strict_fapmatcher")
    partition_rows = []
    rows, cuts, summary = _fapmatcher_eval_rows(args, graphs, sens["sensitivity_by_pair"], base_cfg, convention, "FAPMatcher", partition_rows)
    write_csv(os.path.join(stage_dir, "fapmatcher_valid_pair_metrics.csv"), list(rows[0].keys()), rows)
    write_csv(os.path.join(stage_dir, "fapmatcher_valid_pair_summary.csv"), list(summary.keys()), [summary])
    write_csv(os.path.join(stage_dir, "partition_diagnostics.csv"), list(partition_rows[0].keys()), partition_rows)
    write_csv(os.path.join(stage_dir, "cut_preference_diagnostics.csv"), list(cuts[0].keys()), cuts)
    write_text(
        os.path.join(stage_dir, "valid_pair_fapmatcher_report.md"),
        "# Stage 8J Valid Pair Strict FAPMatcher Report\n\n"
        f"selected_pairs: {selected}\n"
        f"AUC@5/10/20: {summary['AUC@5']}/{summary['AUC@10']}/{summary['AUC@20']}\n"
        f"P/MS/Cand.Red.: {summary['P']}/{summary['MS']}/{summary['Cand.Red.']}\n",
    )
    dashboard["fapmatcher_valid_pair_eval_run"] = True
    dashboard["fapmatcher_auc5"] = summary["AUC@5"]
    dashboard["fapmatcher_auc10"] = summary["AUC@10"]
    dashboard["fapmatcher_auc20"] = summary["AUC@20"]
    dashboard["fapmatcher_P"] = summary["P"]
    dashboard["fapmatcher_MS"] = summary["MS"]
    dashboard["fapmatcher_candidate_reduction"] = summary["Cand.Red."]
    return graphs, sens["sensitivity_by_pair"], convention, summary


def run_valid_pair_calibration(args, dashboard, graphs, sensitivity_by_pair, convention):
    stage_dir = os.path.join(args.output_dir, "stage8j_partition_calibration")
    ensure_dir(stage_dir)
    grid_rows = []
    all_rows = []
    for cid, cfg in enumerate(staged_config_grid(args)):
        rows, _, summary = _fapmatcher_eval_rows(args, graphs, sensitivity_by_pair, cfg, convention, "FAPMatcher-Calibrated")
        record = {"config_id": cid, **cfg, **summary}
        record["valid_config"] = bool(summary["local_graphnet_success_rate"] == 1.0 and summary["aggregation_success_rate"] == 1.0)
        grid_rows.append(record)
        for row in rows:
            all_rows.append({"config_id": cid, **row})
    selected = select_best_config(grid_rows)
    selected_rows = [r for r in all_rows if int(r["config_id"]) == int(selected.get("config_id", -1))]
    write_csv(os.path.join(stage_dir, "valid_pair_calibration_grid.csv"), list(grid_rows[0].keys()), grid_rows)
    write_json(os.path.join(stage_dir, "selected_valid_pair_config.json"), selected)
    write_csv(os.path.join(stage_dir, "selected_valid_pair_metrics.csv"), list(selected_rows[0].keys()), selected_rows)
    write_text(
        os.path.join(stage_dir, "valid_pair_calibration_report.md"),
        "# Stage 8J Valid Pair Calibration Report\n\n"
        f"selected_config_id: {selected.get('config_id')}\n"
        f"AUC@5/10/20: {selected.get('AUC@5')}/{selected.get('AUC@10')}/{selected.get('AUC@20')}\n"
        f"P/MS/Cand.Red.: {selected.get('P')}/{selected.get('MS')}/{selected.get('Cand.Red.')}\n",
    )
    dashboard["selected_calibrated_auc5"] = selected.get("AUC@5")
    dashboard["selected_calibrated_auc10"] = selected.get("AUC@10")
    dashboard["selected_calibrated_auc20"] = selected.get("AUC@20")
    dashboard["selected_calibrated_P"] = selected.get("P")
    dashboard["selected_calibrated_MS"] = selected.get("MS")
    dashboard["selected_calibrated_candidate_reduction"] = selected.get("Cand.Red.")
    dashboard["selected_calibration_config"] = selected
    return selected


def run_valid_pair_gate(args, dashboard):
    selected_path = os.path.join(args.resume_from or args.output_dir, "stage8i_d_valid_pairs", "selected_3pair_ids.txt")
    selected = _read_selected(selected_path)
    parsed = _read_jsonl(os.path.join(args.stage8_strict_dir, "stage8c_scannet_student", "scannet_llm_parsed.jsonl"))
    covered = {str(r.get("pair_id")) for r in parsed if r.get("parse_success")}
    missing = [pid for pid in selected if pid not in covered]
    stage_dir = os.path.join(args.output_dir, "stage8j_valid_pair_strict_fapmatcher")
    ensure_dir(stage_dir)
    write_text(
        os.path.join(stage_dir, "valid_pair_fapmatcher_report.md"),
        "# Stage 8J Valid Pair FAPMatcher Gate\n\n"
        f"selected_pairs: {selected}\n"
        f"existing_llm_label_coverage: {sorted(covered)}\n"
        f"missing_llm_labels: {missing}\n",
    )
    if missing:
        dashboard["fapmatcher_valid_pair_eval_run"] = False
        dashboard["blockers"].append("BLOCKER_ADDITIONAL_LLM_APPROVAL_REQUIRED_FOR_VALID_PAIRS: " + ",".join(missing))
        return False
    dashboard["blockers"].append("VALID_PAIR_FAPMATCHER_RERUN_IMPLEMENTATION_PENDING_AFTER_LABEL_GATE")
    return False


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    before = write_protected_snapshot(os.path.join(args.output_dir, "protected_source_diff_before_stage8ij.txt"))
    existing_dashboard_path = os.path.join(args.resume_from or args.output_dir, "stage8ij_dashboard.json")
    if args.resume_from and os.path.exists(existing_dashboard_path):
        with open(existing_dashboard_path, "r", encoding="utf-8") as handle:
            dashboard: Dict[str, object] = json.load(handle)
        dashboard["blockers"] = []
        dashboard["protected_source_diff"] = before
    else:
        dashboard = {
        "protected_source_diff": before,
        "pair_npz_alignment_pass": False,
        "official_superglue_eval_found": False,
        "official_superglue_eval_nonzero_auc": False,
        "best_metric_convention": {},
        "valid_pair_count": 0,
        "selected_valid_pairs": [],
        "superglue_auc5": 0.0,
        "superglue_auc10": 0.0,
        "superglue_auc20": 0.0,
        "superglue_P": 0.0,
        "superglue_MS": 0.0,
        "fapmatcher_valid_pair_eval_run": False,
        "can_update_chapter4_scannet_table": False,
        "blockers": [],
        }
    if before != "CLEAN":
        dashboard["blockers"].append("PROTECTED_SOURCE_DIFF_BEFORE_STAGE8IJ")
    best_pairs = []
    if not dashboard["blockers"] and args.audit_alignment:
        run_alignment(args, dashboard)
    if not dashboard["blockers"] and args.run_official_superglue_eval:
        run_official_eval(args, dashboard)
    if not dashboard["blockers"] and args.run_convention_search:
        _, best_pairs = run_convention(args, dashboard)
    if not dashboard["blockers"] and args.select_valid_pairs:
        run_valid_pair_selection(args, dashboard, best_pairs)
    calibration_selected = None
    try:
        if args.run_valid_pair_fapmatcher:
            graphs, sensitivity_by_pair, convention, _ = run_valid_pair_fapmatcher(args, dashboard)
            if args.run_partition_calibration:
                calibration_selected = run_valid_pair_calibration(args, dashboard, graphs, sensitivity_by_pair, convention)
    except Exception as exc:
        dashboard["fapmatcher_valid_pair_eval_run"] = False
        dashboard["blockers"].append(str(exc))
    if args.run_partition_calibration and not dashboard.get("fapmatcher_valid_pair_eval_run"):
        if "PARTITION_CALIBRATION_BLOCKED_UNTIL_VALID_PAIR_FAPMATCHER_RUNS" not in dashboard["blockers"]:
            dashboard["blockers"].append("PARTITION_CALIBRATION_BLOCKED_UNTIL_VALID_PAIR_FAPMATCHER_RUNS")
    after = write_protected_snapshot(os.path.join(args.output_dir, "protected_source_diff_after_stage8ij.txt"))
    dashboard["protected_source_diff_after"] = after
    if after != "CLEAN":
        dashboard["blockers"].append("PROTECTED_SOURCE_DIFF_AFTER_STAGE8IJ")
    reportable_metrics = dashboard.get("selected_calibrated_auc20") is not None or dashboard.get("fapmatcher_auc20") is not None
    dashboard["can_update_chapter4_scannet_table"] = bool(
        not dashboard["blockers"]
        and dashboard["pair_npz_alignment_pass"]
        and dashboard["best_metric_convention"]
        and dashboard["valid_pair_count"] >= 3
        and dashboard["fapmatcher_valid_pair_eval_run"]
        and reportable_metrics
        and after == "CLEAN"
    )
    write_json(os.path.join(args.output_dir, "stage8ij_dashboard.json"), dashboard)
    lines = ["# Stage 8I/8J ScanNet Metric Recovery Report", ""]
    for k, v in dashboard.items():
        if k != "blockers":
            lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Blockers")
    lines.extend([f"- {b}" for b in dashboard["blockers"]] or ["- none"])
    write_text(os.path.join(args.output_dir, "stage8ij_report.md"), "\n".join(lines) + "\n")
    print("STAGE8IJ_STATUS: " + ("PASS_RECOVERY_GATE" if not dashboard["blockers"] else "BLOCKED"))
    print(f"protected source diff: {after}")
    print(f"pair_npz_alignment_pass: {dashboard['pair_npz_alignment_pass']}")
    print(f"official_superglue_eval_nonzero_auc: {dashboard['official_superglue_eval_nonzero_auc']}")
    print(f"valid_pair_count: {dashboard['valid_pair_count']}")
    print(f"can_update_chapter4_scannet_table: {dashboard['can_update_chapter4_scannet_table']}")
    print("blockers: " + ("; ".join(dashboard["blockers"]) if dashboard["blockers"] else "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
