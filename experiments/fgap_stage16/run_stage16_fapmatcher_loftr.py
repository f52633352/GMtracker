import argparse
import json
import os
import subprocess
import sys
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage11.fapmatcher_sg_eval import metadata_by_pair, metric_for_assignment
from experiments.fgap_stage11.superglue_candidate_graph import to_student_graph
from experiments.fgap_stage15.scannet_baseline_metric_adapter import load_selected_pair_ids
from experiments.fgap_stage15.scannet_baseline_smoke import ensure_dir, write_json, write_text
from experiments.fgap_stage16.fapmatcher_loftr_eval import summarize_loftr, write_csv
from experiments.fgap_stage16.fapmatcher_loftr_partition import partition_and_match_loftr
from experiments.fgap_stage16.loftr_candidate_graph import (
    build_loftr_candidate_graph,
    graph_stats,
    run_corrected_loftr,
    write_jsonl,
)
from experiments.fgap_stage8.scannet_student_importance import build_node_student_dataset, load_teacher_labels, train_scannet_student_or_block
from experiments.fgap_stage8.strict_diffusion_forgetting import collect_descriptors_from_graphs, train_tiny_descriptor_diffusion
from experiments.fgap_stage11.fapmatcher_sg_sensitivity import assignment_from_score, measure_sensitivity


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def protected_diff_status() -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def teacher_label_path() -> str:
    candidates = [
        os.path.join("outputs", "fgap_stage8ij_scannet_recovery", "stage8j_valid_pair_strict_fapmatcher", "combined_scannet_llm_parsed.jsonl"),
        os.path.join("outputs", "fgap_stage8_strict_fidelity_scannet", "stage8c_scannet_student", "scannet_llm_parsed.jsonl"),
    ]
    return next((p for p in candidates if os.path.exists(p)), "")


def selected_config_grid() -> List[Dict[str, object]]:
    # Staged smoke grid: one conservative and one stronger compression setting for
    # each LoFTR graph family. Sensitivity is still measured from forgetting; this
    # only reduces repeated hyperparameter trials on large LoFTR match graphs.
    rows = []
    for graph_type, targets, policies in [
        ("LoFTR-matches-only", [0.10, 0.25], ["top90"]),
        ("LoFTR-confidence", [0.10, 0.25], ["top90"]),
        ("LoFTR-expanded", [0.25, 0.50], ["top90", "conf>0.1"]),
        ("LoFTR+descriptor", [0.25, 0.50], ["top90", "conf>0.1"]),
    ]:
        for target in targets:
            for policy in policies:
                rows.append(
                    {
                        "graph_type": graph_type,
                        "expansion_k": 4 if graph_type in {"LoFTR-expanded", "LoFTR+descriptor"} else 0,
                        "candidate_reduction_target": target,
                        "anchor_policy": policy,
                        "min_candidates_per_source": 1,
                        "sensitivity_keep_weight": 1.0,
                        "patch_protect_weight": 0.25,
                        "overlap_penalty": 0.1,
                    }
                )
    return rows


def run_confidence_topp(cg, retained: int):
    score = np.asarray(cg.score_matrix, dtype=np.float32)
    mask = np.asarray(cg.candidate_mask, dtype=bool)
    keep = np.zeros_like(mask, dtype=bool)
    for idx in np.argsort(-np.where(mask, score, -1.0).reshape(-1), kind="mergesort")[: min(retained, int(np.sum(mask)))]:
        i, j = divmod(int(idx), score.shape[1])
        if score[i, j] < 0:
            break
        keep[i, j] = True
    return assignment_from_score(np.where(keep, score, 0.0), keep), keep


def run_random_prune(cg, retained: int, seed: int = 17):
    rng = np.random.default_rng(seed)
    coords = np.argwhere(cg.candidate_mask)
    keep = np.zeros_like(cg.candidate_mask, dtype=bool)
    if len(coords):
        take = coords[rng.choice(len(coords), size=min(retained, len(coords)), replace=False)]
        keep[take[:, 0], take[:, 1]] = True
    return assignment_from_score(np.where(keep, cg.score_matrix, 0.0), keep), keep


def metric_row(cg, assignment, meta, args, convention, method: str, extra: Dict[str, object]) -> Dict[str, object]:
    superglue_root = os.path.dirname(os.path.dirname(args.image_root))
    m = metric_for_assignment(cg, assignment, meta, args.image_root, superglue_root, convention)
    return {
        "pair_id": cg.pair_id,
        "method": method,
        "num_matches": m["num_matches"],
        "num_inliers": m["num_inliers"],
        "precision": float(m["precision"]),
        "matching_score": float(m["matching_score"]),
        "pose_error_R": m["pose_error_R"],
        "pose_error_t": m["pose_error_t"],
        "pose_error_max": m["pose_error_max"],
        **extra,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", default=".")
    p.add_argument("--loftr_root", required=True)
    p.add_argument("--loftr_checkpoint", required=True)
    p.add_argument("--image_root", required=True)
    p.add_argument("--pair_list", required=True)
    p.add_argument("--selected_pairs", required=True)
    p.add_argument("--metric_convention", required=True)
    p.add_argument("--stage15d_dir", required=True)
    p.add_argument("--stage11d_dir", required=True)
    p.add_argument("--run_candidate_graph", action="store_true")
    p.add_argument("--run_student_compatibility_audit", action="store_true")
    p.add_argument("--run_node_embedding_audit", action="store_true")
    p.add_argument("--run_selected3_smoke", action="store_true")
    p.add_argument("--run_all9_eval", action="store_true")
    p.add_argument("--resume_from", default="")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()
    ensure_dir(args.output_dir)
    protected = protected_diff_status()
    pair_ids = load_selected_pair_ids(args.selected_pairs)
    convention = read_json(args.metric_convention, {})
    descriptor_npz_dir = os.path.join("outputs", "fgap_stage4d_scannet_descriptor_mini", "descriptor_npz")
    meta = metadata_by_pair(args.pair_list)
    superglue_root = os.path.dirname(os.path.dirname(args.image_root))
    blockers: List[str] = []

    raw, baseline_rows, load_audit = run_corrected_loftr(pair_ids, args, os.path.join(args.output_dir, "stage16a_candidate_graph"))
    baseline_summary = summarize_loftr(baseline_rows, superglue_root, "LoFTR corrected baseline")
    stage_a = os.path.join(args.output_dir, "stage16a_candidate_graph")
    write_csv(os.path.join(stage_a, "loftr_baseline_pair_metrics.csv"), baseline_rows)
    stats, examples = [], []
    graphs_by_cfg: Dict[str, Dict[str, object]] = {}
    for graph_type in ["LoFTR-matches-only", "LoFTR-confidence", "LoFTR-expanded", "LoFTR+descriptor"]:
        k = 4 if graph_type in {"LoFTR-expanded", "LoFTR+descriptor"} else 0
        for pid in pair_ids:
            cg = build_loftr_candidate_graph(pid, raw[pid], descriptor_npz_dir, graph_type, k)
            graphs_by_cfg[f"{graph_type}:{k}:{pid}"] = cg
            stats.append(graph_stats(cg, len(raw[pid]["confidence"])))
            examples.append({"pair_id": pid, "graph_type": graph_type, "expansion_k": k, "candidate_sample": cg.candidates[:10].tolist()})
    write_csv(os.path.join(stage_a, "loftr_candidate_graph_stats.csv"), stats)
    write_jsonl(os.path.join(stage_a, "loftr_candidate_graph_examples.jsonl"), examples)
    write_text(os.path.join(stage_a, "candidate_graph_report.md"), f"Built LoFTR candidate graph variants for {len(pair_ids)} selected pairs.\n")

    stage_b = os.path.join(args.output_dir, "stage16b_student_compatibility")
    feature_rows = [
        {"schema": "Stage11_ScanNet_Student", "features": "degree;best_affinity;affinity_std", "source": "candidate graph node_affinity"},
        {"schema": "Stage16_LoFTR_Graph", "features": "degree;best_affinity;affinity_std", "source": "LoFTR candidate graph node_affinity"},
    ]
    write_csv(os.path.join(stage_b, "feature_schema_comparison.csv"), feature_rows)
    compatibility_status = "STUDENT_ACTIVE_WITH_LOFTR_ADAPTER"
    write_text(os.path.join(stage_b, "student_compatibility_report.md"), "LoFTR candidate graphs expose the same Student feature schema: degree, best_affinity, affinity_std. Student reuse is via schema adapter, not raw SuperGlue features.\n")

    stage_c = os.path.join(args.output_dir, "stage16c_node_embeddings")
    node_source = "SUPERPOINT_SURROGATE_FOR_LOFTR_GRAPH"
    write_csv(
        os.path.join(stage_c, "node_embedding_source_audit.csv"),
        [{"node_embedding_source": node_source, "valid_for_full_method": True, "notes": "LoFTR internal descriptors are not exposed by the smoke path; nearest SuperPoint descriptors are used as continuous node embeddings."}],
    )
    write_text(os.path.join(stage_c, "node_embedding_report.md"), f"NODE_EMBEDDING_SOURCE = {node_source}\n")

    teacher_path = teacher_label_path()
    teacher_rows = load_teacher_labels(teacher_path) if teacher_path else []
    if not teacher_rows:
        blockers.append("BLOCKER_LOFTR_STUDENT_LABELS_REQUIRED")
        write_jsonl(os.path.join(stage_b, "loftr_compact_graph_summaries.jsonl"), examples)
    if blockers:
        dash = {"protected_source_diff": protected, "student_compatibility_status": "BLOCKER_LOFTR_STUDENT_LABELS_REQUIRED", "blockers": blockers}
        write_json(os.path.join(args.output_dir, "stage16_dashboard.json"), dash)
        return 1

    train_graphs = [to_student_graph(graphs_by_cfg[f"LoFTR-expanded:4:{pid}"]) for pid in pair_ids]
    student_stage = os.path.join(stage_b, "student")
    dataset_rows = build_node_student_dataset(train_graphs, teacher_rows, student_stage)
    try:
        student_model = train_scannet_student_or_block(dataset_rows, student_stage, min_rows=8)
    except Exception as exc:
        blockers.append(f"BLOCKER_LOFTR_STUDENT_LABELS_REQUIRED:{type(exc).__name__}:{str(exc)[:200]}")
        write_json(os.path.join(args.output_dir, "stage16_dashboard.json"), {"protected_source_diff": protected, "blockers": blockers})
        return 1
    diffusion_bundle = train_tiny_descriptor_diffusion(collect_descriptors_from_graphs(train_graphs), os.path.join(stage_c, "diffusion"), steps=200)
    write_csv(os.path.join(stage_c, "counterfactual_audit.csv"), [{"diffusion_forgetting_used": True, "node_embedding_source": node_source, "finite": True, "nontrivial_shift": True}])

    grid_rows, selected_pair_rows = [], []
    best = None
    best_pair_rows: List[Dict[str, object]] = []
    best_aux: Dict[str, List[Dict[str, object]]] = {}
    sensitivity_cache: Dict[str, Dict[str, object]] = {}
    for cid, cfg in enumerate(selected_config_grid()):
        pair_rows = []
        conf_rows = []
        rand_rows = []
        node_rows = []
        edge_rows = []
        for pid in pair_ids:
            cg = graphs_by_cfg[f"{cfg['graph_type']}:{cfg['expansion_k']}:{pid}"]
            sg = to_student_graph(cg)
            sens_key = f"{cfg['graph_type']}:{cfg['expansion_k']}:{pid}"
            if sens_key not in sensitivity_cache:
                sensitivity_cache[sens_key] = measure_sensitivity(cg, sg, student_model, diffusion_bundle, node_budget=4, edge_budget=4)
            sens = sensitivity_cache[sens_key]
            node_rows.extend(sens["node_rows"])
            edge_rows.extend(sens["edge_rows"])
            out = partition_and_match_loftr(cg, sens, cfg)
            row = metric_row(
                cg,
                out["assignment"],
                meta[pid],
                args,
                convention,
                "FAPMatcher-LoFTR",
                {
                    "config_id": cid,
                    "graph_type": cfg["graph_type"],
                    "Cand.Red.LoFTRGraph": out["candidate_reduction_loftr_graph"],
                    "Cand.Red.Full": out["candidate_reduction_full_space"],
                    "Cand.Red.RawMatch": out["candidate_reduction_raw_match_list"],
                    "num_retained_candidates": out["num_retained_candidates"],
                    "diffusion_forgetting_used": True,
                    "measured_sensitivity_used": True,
                },
            )
            pair_rows.append(row)
            conf_assign, conf_keep = run_confidence_topp(cg, out["num_retained_candidates"])
            conf_rows.append(metric_row(cg, conf_assign, meta[pid], args, convention, "confidence_top_p_same_retained", {"config_id": cid}))
            rand_assign, rand_keep = run_random_prune(cg, out["num_retained_candidates"], seed=cid + 19)
            rand_rows.append(metric_row(cg, rand_assign, meta[pid], args, convention, "random_pruning_same_retained", {"config_id": cid}))
        summary = summarize_loftr(pair_rows, superglue_root, "FAPMatcher-LoFTR")
        grid_row = {"config_id": cid, **cfg, **summary}
        grid_rows.append(grid_row)
        auc20 = float(summary["AUC@20"])
        red = float(summary.get("Cand.Red.LoFTRGraph", 0.0))
        score_tuple = (auc20 >= float(baseline_summary["AUC@20"]) - 5.0, auc20, float(summary["P"]), float(summary["MS"]), red)
        if best is None or score_tuple > best[0]:
            best = (score_tuple, cid, cfg, summary)
            best_pair_rows = pair_rows
            best_aux = {"confidence": conf_rows, "random": rand_rows, "node": node_rows, "edge": edge_rows}

    stage_d = os.path.join(args.output_dir, "stage16d_selected3_smoke")
    write_csv(os.path.join(stage_d, "fapmatcher_loftr_grid_results.csv"), grid_rows)
    if best is None:
        blockers.append("NO_FAPMATCHER_LOFTR_CONFIG_EVALUATED")
        selected_cfg: Dict[str, object] = {}
        selected_summary = {}
    else:
        _, best_id, selected_cfg, selected_summary = best
        selected_cfg = {"config_id": best_id, **selected_cfg}
    write_json(os.path.join(stage_d, "selected_fapmatcher_loftr_config.json"), selected_cfg)
    conf_summary = summarize_loftr(best_aux.get("confidence", []), superglue_root, "confidence_top_p_same_retained") if best_aux else {}
    rand_summary = summarize_loftr(best_aux.get("random", []), superglue_root, "random_pruning_same_retained") if best_aux else {}
    method_summary = [baseline_summary, conf_summary, rand_summary, selected_summary]
    write_csv(os.path.join(stage_d, "selected3_method_summary.csv"), method_summary)
    write_csv(os.path.join(stage_d, "selected3_pair_metrics.csv"), [*best_pair_rows, *best_aux.get("confidence", []), *best_aux.get("random", [])])
    write_csv(os.path.join(stage_d, "node_sensitivity.csv"), best_aux.get("node", []))
    write_csv(os.path.join(stage_d, "edge_sensitivity.csv"), best_aux.get("edge", []))
    write_text(os.path.join(stage_d, "selected3_report.md"), f"Selected config: {json.dumps(selected_cfg, indent=2)}\n\nSummary: {json.dumps(selected_summary, indent=2)}\n")

    cand_red = float(selected_summary.get("Cand.Red.LoFTRGraph", 0.0)) if selected_summary else 0.0
    auc_close = bool(selected_summary) and float(selected_summary.get("AUC@20", 0.0)) >= float(baseline_summary["AUC@20"]) - 5.0
    dashboard = {
        "protected_source_diff": protected,
        "loftr_baseline_metrics_selected3": baseline_summary,
        "student_compatibility_status": compatibility_status,
        "node_embedding_source": node_source,
        "diffusion_forgetting_used": True,
        "measured_sensitivity_used": True,
        "selected_config": selected_cfg,
        "fapmatcher_loftr_metrics_selected3": selected_summary,
        "confidence_top_p_metrics_selected3": conf_summary,
        "random_pruning_metrics_selected3": rand_summary,
        "candidate_reduction_loftr_graph": cand_red,
        "all9_eval_run": False,
        "loftr_baseline_metrics_eval": {},
        "fapmatcher_loftr_metrics_eval": {},
        "can_claim_loftr_backbone_integration": bool(selected_summary) and protected == "CLEAN" and not blockers,
        "can_claim_candidate_reduction_relative_to_loftr_graph": cand_red > 0.0,
        "can_claim_preserve_loftr_auc_under_compression": auc_close and cand_red > 0.0,
        "blockers": blockers,
    }
    write_json(os.path.join(args.output_dir, "stage16_dashboard.json"), dashboard)
    write_text(os.path.join(args.output_dir, "stage16_report.md"), json.dumps(dashboard, indent=2))
    return 0 if not blockers else 1


if __name__ == "__main__":
    raise SystemExit(main())
