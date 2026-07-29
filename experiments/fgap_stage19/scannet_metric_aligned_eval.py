from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Tuple

import numpy as np

from experiments.fgap_stage11.fapmatcher_sg_eval import metadata_by_pair, metric_for_assignment
from experiments.fgap_stage11.fapmatcher_sg_sensitivity import assignment_from_score, measure_sensitivity
from experiments.fgap_stage11.superglue_candidate_graph import to_student_graph
from experiments.fgap_stage16.fapmatcher_loftr_eval import summarize_loftr
from experiments.fgap_stage16.fapmatcher_loftr_partition import partition_and_match_loftr
from experiments.fgap_stage16.loftr_candidate_graph import build_loftr_candidate_graph, graph_stats, run_corrected_loftr
from experiments.fgap_stage8.scannet_student_importance import build_node_student_dataset, load_teacher_labels, train_scannet_student_or_block
from experiments.fgap_stage8.strict_diffusion_forgetting import collect_descriptors_from_graphs, train_tiny_descriptor_diffusion


def read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def valid_pair_ids(valid_pairs_dir: str) -> List[str]:
    csv_path = Path(valid_pairs_dir) / "valid_pair_candidates.csv"
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if str(row.get("valid_pair", "")).lower() == "true":
                rows.append(row["pair_id"])
    return rows


def teacher_label_path() -> str:
    candidates = [
        os.path.join("outputs", "fgap_stage8ij_scannet_recovery", "stage8j_valid_pair_strict_fapmatcher", "combined_scannet_llm_parsed.jsonl"),
        os.path.join("outputs", "fgap_stage8_strict_fidelity_scannet", "stage8c_scannet_student", "scannet_llm_parsed.jsonl"),
    ]
    return next((p for p in candidates if os.path.exists(p)), "")


def run_confidence_topp(cg, retained: int):
    score = np.asarray(cg.score_matrix, dtype=np.float32)
    mask = np.asarray(cg.candidate_mask, dtype=bool)
    keep = np.zeros_like(mask, dtype=bool)
    flat = np.where(mask, score, -1.0).reshape(-1)
    for idx in np.argsort(-flat, kind="mergesort")[: min(retained, int(np.sum(mask)))]:
        i, j = divmod(int(idx), score.shape[1])
        if score[i, j] < 0:
            break
        keep[i, j] = True
    return assignment_from_score(np.where(keep, score, 0.0), keep)


def run_random_prune(cg, retained: int, seed: int):
    rng = np.random.default_rng(seed)
    coords = np.argwhere(cg.candidate_mask)
    keep = np.zeros_like(cg.candidate_mask, dtype=bool)
    if len(coords):
        take = coords[rng.choice(len(coords), size=min(retained, len(coords)), replace=False)]
        keep[take[:, 0], take[:, 1]] = True
    return assignment_from_score(np.where(keep, cg.score_matrix, 0.0), keep)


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


def load_stage16_config(stage16_dir: str) -> Dict[str, object]:
    path = Path(stage16_dir) / "stage16d_selected3_smoke" / "selected_fapmatcher_loftr_config.json"
    cfg = read_json(str(path), {})
    if not cfg:
        cfg = {
            "graph_type": "LoFTR-expanded",
            "expansion_k": 4,
            "candidate_reduction_target": 0.25,
            "anchor_policy": "top90",
            "min_candidates_per_source": 1,
            "sensitivity_keep_weight": 1.0,
            "patch_protect_weight": 0.25,
            "overlap_penalty": 0.1,
        }
    cfg.pop("config_id", None)
    return cfg


def run_scannet_metric_aligned(args, output_dir: str) -> Dict[str, object]:
    pair_ids = valid_pair_ids(args.scannet_valid_pairs_dir)
    tune_pairs = pair_ids[:3]
    eval_pairs = pair_ids[3:9]
    all_pairs = tune_pairs + eval_pairs
    convention = read_json(args.scannet_metric_convention, {})
    descriptor_npz_dir = os.path.join("outputs", "fgap_stage4d_scannet_descriptor_mini", "descriptor_npz")
    meta = metadata_by_pair(args.scannet_pair_list)
    superglue_root = os.path.dirname(os.path.dirname(args.scannet_image_root))
    stage_b = Path(output_dir) / "stage19b_scannet"
    stage_b.mkdir(parents=True, exist_ok=True)

    loftr_args = SimpleNamespace(
        loftr_root=args.loftr_root,
        loftr_checkpoint=args.loftr_checkpoint,
        image_root=args.scannet_image_root,
        pair_list=args.scannet_pair_list,
    )
    raw, baseline_rows, _audit = run_corrected_loftr(all_pairs, loftr_args, str(stage_b / "loftr_raw"))
    eval_baseline = [r for r in baseline_rows if r["pair_id"] in set(eval_pairs)]
    baseline_summary = summarize_loftr(eval_baseline, superglue_root, "LoFTR corrected baseline heldout6")

    cfg = load_stage16_config(args.stage16_dir)
    train_graphs = []
    eval_graphs = {}
    stats = []
    for pid in all_pairs:
        cg = build_loftr_candidate_graph(pid, raw[pid], descriptor_npz_dir, str(cfg["graph_type"]), int(cfg.get("expansion_k", 0)))
        stats.append(graph_stats(cg, len(raw[pid]["confidence"])))
        if pid in tune_pairs:
            train_graphs.append(to_student_graph(cg))
        if pid in eval_pairs:
            eval_graphs[pid] = cg

    teacher_rows = load_teacher_labels(teacher_label_path())
    if not teacher_rows:
        raise RuntimeError("BLOCKED_SCANNET_TEACHER_LABELS_MISSING_FOR_STAGE19")
    student_stage = stage_b / "student"
    dataset_rows = build_node_student_dataset(train_graphs, teacher_rows, str(student_stage))
    student_model = train_scannet_student_or_block(dataset_rows, str(student_stage), min_rows=8)
    diffusion_bundle = train_tiny_descriptor_diffusion(collect_descriptors_from_graphs(train_graphs), str(stage_b / "diffusion"), steps=200)

    fap_rows: List[Dict[str, object]] = []
    conf_rows: List[Dict[str, object]] = []
    random_rows: List[Dict[str, object]] = []
    node_rows: List[Dict[str, object]] = []
    edge_rows: List[Dict[str, object]] = []
    for pid, cg in eval_graphs.items():
        sens = measure_sensitivity(cg, to_student_graph(cg), student_model, diffusion_bundle, node_budget=4, edge_budget=4)
        node_rows.extend(sens["node_rows"])
        edge_rows.extend(sens["edge_rows"])
        out = partition_and_match_loftr(cg, sens, cfg)
        fap_rows.append(metric_row(cg, out["assignment"], meta[pid], loftr_args, convention, "FAPMatcher-LoFTR heldout6", {
            "Cand.Red.LoFTRGraph": out["candidate_reduction_loftr_graph"],
            "Cand.Red.Full": out["candidate_reduction_full_space"],
            "Cand.Red.RawMatch": out["candidate_reduction_raw_match_list"],
            "num_retained_candidates": out["num_retained_candidates"],
            "diffusion_forgetting_used": True,
            "measured_sensitivity_used": True,
        }))
        conf_assign = run_confidence_topp(cg, out["num_retained_candidates"])
        conf_rows.append(metric_row(cg, conf_assign, meta[pid], loftr_args, convention, "confidence_top_p_same_retained", {}))
        for seed in range(5):
            rand_assign = run_random_prune(cg, out["num_retained_candidates"], seed=101 + seed)
            random_rows.append(metric_row(cg, rand_assign, meta[pid], loftr_args, convention, f"random_pruning_same_retained_seed{seed}", {"seed": seed}))

    fap_summary = summarize_loftr(fap_rows, superglue_root, "FAPMatcher-LoFTR heldout6")
    conf_summary = summarize_loftr(conf_rows, superglue_root, "confidence_top_p_same_retained")
    random_summary = summarize_loftr(random_rows, superglue_root, "random_pruning_same_retained_5seed_pooled")

    return {
        "pair_ids": pair_ids,
        "tune_pairs": tune_pairs,
        "eval_pairs": eval_pairs,
        "baseline_rows": baseline_rows,
        "eval_baseline_rows": eval_baseline,
        "baseline_summary": baseline_summary,
        "fap_rows": fap_rows,
        "fap_summary": fap_summary,
        "confidence_summary": conf_summary,
        "random_summary": random_summary,
        "confidence_rows": conf_rows,
        "random_rows": random_rows,
        "node_rows": node_rows,
        "edge_rows": edge_rows,
        "candidate_stats": stats,
        "selected_config": cfg,
    }

