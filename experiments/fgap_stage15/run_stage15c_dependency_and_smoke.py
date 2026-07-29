import argparse
import csv
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage15.dependency_setup_check import (
    install_missing_dependencies,
    resolve_dependency_versions,
    run_import_checks,
)
from experiments.fgap_stage15.scannet_baseline_metric_adapter import evaluate_superglue_selected, load_selected_pair_ids, metadata_map
from experiments.fgap_stage15.scannet_baseline_smoke import ensure_dir, read_json, write_csv, write_json, write_text


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def protected_diff_status() -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def _purge_src_modules() -> None:
    for name in list(sys.modules):
        if name == "src" or name.startswith("src."):
            del sys.modules[name]


def _image_path(image_root: str, name: str) -> str:
    return os.path.join(image_root, name)


def _load_gray_640(path: str):
    import cv2

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"failed to read image: {path}")
    return cv2.resize(img, (640, 480))


def _metric_for_points(mkpts0: np.ndarray, mkpts1: np.ndarray, pair_id: str, pair_list: str, image_root: str, superglue_root: str) -> Dict[str, object]:
    from experiments.fgap_stage8.scannet_superglue_eval_adapter import evaluate_matches_official_style, official_scaled_pose

    metas = metadata_map(pair_list)
    meta = metas[pair_id]
    K0, K1, T, *_ = official_scaled_pose(meta, image_root, superglue_root)
    metric = evaluate_matches_official_style(mkpts0, mkpts1, max(1, len(mkpts0)), K0, K1, T, superglue_root)
    return {
        "num_matches": metric["num_matches"],
        "num_inliers": metric["num_inliers"],
        "precision": 100.0 * float(metric["precision"]),
        "matching_score": 100.0 * float(metric["matching_score"]),
        "pose_error_R": metric["pose_error_R"],
        "pose_error_t": metric["pose_error_t"],
        "pose_error_max": metric["pose_error_max"],
        "metric_status": metric["metric_status"],
        "metric_notes": metric["metric_notes"],
    }


def _auc_summary(rows: List[Dict[str, object]], superglue_root: str, method: str) -> Dict[str, object]:
    from experiments.fgap_stage8.scannet_superglue_eval_adapter import summarize_metrics

    normalized = []
    for r in rows:
        normalized.append({**r, "precision": float(r["precision"]) / 100.0, "matching_score": float(r["matching_score"]) / 100.0})
    s = summarize_metrics(normalized, superglue_root)
    s["method"] = method
    return s


def run_loftr_pairs(pair_ids: List[str], args) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    import cv2
    import torch

    repo = os.path.abspath(os.path.join(args.scannet_baseline_root, "LoFTR"))
    _purge_src_modules()
    sys.path.insert(0, repo)
    try:
        from src.loftr import LoFTR, default_cfg
    finally:
        if sys.path[0] == repo:
            sys.path.pop(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    matcher = LoFTR(config=default_cfg)
    state = torch.load(args.loftr_checkpoint, map_location="cpu")
    matcher.load_state_dict(state["state_dict"], strict=False)
    matcher.eval().to(device)
    metas = metadata_map(args.pair_list)
    rows: List[Dict[str, object]] = []
    with torch.no_grad():
        for pid in pair_ids:
            meta = metas[pid]
            t0 = time.time()
            img0 = _load_gray_640(_image_path(args.image_root, meta.image0))
            img1 = _load_gray_640(_image_path(args.image_root, meta.image1))
            batch = {
                "image0": torch.from_numpy(img0)[None, None].float().to(device) / 255.0,
                "image1": torch.from_numpy(img1)[None, None].float().to(device) / 255.0,
            }
            matcher(batch)
            mkpts0 = batch["mkpts0_f"].detach().cpu().numpy()
            mkpts1 = batch["mkpts1_f"].detach().cpu().numpy()
            conf = batch["mconf"].detach().cpu().numpy() if "mconf" in batch else np.ones(len(mkpts0), dtype=np.float32)
            metric = _metric_for_points(mkpts0, mkpts1, pid, args.pair_list, args.image_root, os.path.join(args.scannet_baseline_root, "SuperGluePretrainedNetwork"))
            rows.append(
                {
                    "pair_id": pid,
                    "method": "LoFTR indoor baseline",
                    **metric,
                    "runtime_sec": time.time() - t0,
                    "device": device,
                    "mean_confidence": float(np.mean(conf)) if len(conf) else 0.0,
                }
            )
    return rows, _auc_summary(rows, os.path.join(args.scannet_baseline_root, "SuperGluePretrainedNetwork"), "LoFTR indoor baseline")


def run_quadtree_pairs(pair_ids: List[str], args) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    import torch

    repo = os.path.abspath(os.path.join(args.scannet_baseline_root, "QuadTreeAttention", "FeatureMatching"))
    _purge_src_modules()
    sys.path.insert(0, repo)
    try:
        from src.config.default import get_cfg_defaults
        from src.loftr import LoFTR
        from src.utils.misc import lower_config
    finally:
        if sys.path[0] == repo:
            sys.path.pop(0)
    cfg_path = os.path.join(repo, "configs", "loftr", "indoor", "scannet", "loftr_ds_quadtree_eval.py")
    config = get_cfg_defaults()
    config.merge_from_file(cfg_path)
    config = lower_config(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    matcher = LoFTR(config=config["loftr"])
    state = torch.load(args.quadtree_checkpoint, map_location="cpu")
    matcher.load_state_dict(state["state_dict"], strict=True)
    matcher.eval().to(device)
    metas = metadata_map(args.pair_list)
    rows: List[Dict[str, object]] = []
    import torch
    with torch.no_grad():
        for pid in pair_ids:
            meta = metas[pid]
            t0 = time.time()
            img0 = _load_gray_640(_image_path(args.image_root, meta.image0))
            img1 = _load_gray_640(_image_path(args.image_root, meta.image1))
            batch = {
                "image0": torch.from_numpy(img0)[None, None].float().to(device) / 255.0,
                "image1": torch.from_numpy(img1)[None, None].float().to(device) / 255.0,
            }
            matcher(batch)
            mkpts0 = batch["mkpts0_f"].detach().cpu().numpy()
            mkpts1 = batch["mkpts1_f"].detach().cpu().numpy()
            conf = batch["mconf"].detach().cpu().numpy() if "mconf" in batch else np.ones(len(mkpts0), dtype=np.float32)
            metric = _metric_for_points(mkpts0, mkpts1, pid, args.pair_list, args.image_root, os.path.join(args.scannet_baseline_root, "SuperGluePretrainedNetwork"))
            rows.append(
                {
                    "pair_id": pid,
                    "method": "QuadTree/LoFTR indoor baseline",
                    **metric,
                    "runtime_sec": time.time() - t0,
                    "device": device,
                    "mean_confidence": float(np.mean(conf)) if len(conf) else 0.0,
                }
            )
    return rows, _auc_summary(rows, os.path.join(args.scannet_baseline_root, "SuperGluePretrainedNetwork"), "QuadTree/LoFTR indoor baseline")


def run_fapmatcher_sg_same_pairs(pair_ids: List[str], args) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    from experiments.fgap_stage11.fapmatcher_sg_anchor_eval import summarize_anchor
    from experiments.fgap_stage11.fapmatcher_sg_anchor_preserving import build_anchor_graph, local_match_anchor_preserving, sg_confidence_matrix_for_graph
    from experiments.fgap_stage11.fapmatcher_sg_eval import metadata_by_pair, metric_for_assignment
    from experiments.fgap_stage11.fapmatcher_sg_sensitivity import measure_sensitivity
    from experiments.fgap_stage11.superglue_candidate_graph import to_student_graph
    from experiments.fgap_stage8.scannet_student_importance import build_node_student_dataset, load_teacher_labels, train_scannet_student_or_block
    from experiments.fgap_stage8.strict_diffusion_forgetting import collect_descriptors_from_graphs, train_tiny_descriptor_diffusion

    stage8ij_dir = os.path.join("outputs", "fgap_stage8ij_scannet_recovery")
    teacher_candidates = [
        os.path.join(stage8ij_dir, "stage8j_valid_pair_strict_fapmatcher", "combined_scannet_llm_parsed.jsonl"),
        os.path.join("outputs", "fgap_stage8_strict_fidelity_scannet", "stage8c_scannet_student", "scannet_llm_parsed.jsonl"),
    ]
    teacher_path = next((p for p in teacher_candidates if os.path.exists(p)), "")
    if not teacher_path:
        raise RuntimeError("Stage 8/11 teacher labels not found for FAPMatcher-SG same-pair run")
    stage = os.path.join(args.output_dir, "stage15c_d_same_pair_fapmatcher_sg", "student_tmp")
    cfg = {
        "graph_type": "SG+spatial-neighborhood expansion",
        "expansion_k": 2,
        "anchor_policy": "conf>0.2",
        "candidate_reduction_target_expanded": 0.5,
        "alternative_conflict_penalty": 1.0,
        "sensitivity_keep_weight": 1.0,
        "patch_protect_weight": 0.25,
        "overlap_penalty": 0.1,
        "aggregation": "anchor-first highest corrected score",
    }
    descriptor_npz_dir = os.path.join("outputs", "fgap_stage4d_scannet_descriptor_mini", "descriptor_npz")
    superglue_npz_dir = os.path.join("outputs", "fgap_stage4c_scannet_mini", "superglue_npz")
    train_graphs = [to_student_graph(build_anchor_graph(pid, descriptor_npz_dir, superglue_npz_dir, cfg)) for pid in pair_ids]
    teacher_rows = load_teacher_labels(teacher_path)
    dataset_rows = build_node_student_dataset(train_graphs, teacher_rows, stage)
    student_model = train_scannet_student_or_block(dataset_rows, stage, min_rows=8)
    diffusion_bundle = train_tiny_descriptor_diffusion(collect_descriptors_from_graphs(train_graphs), os.path.join(stage, "diffusion"), steps=200)
    with open(args.metric_convention, "r", encoding="utf-8") as f:
        convention = json.load(f)
    meta = metadata_by_pair(args.pair_list)
    rows: List[Dict[str, object]] = []
    for pid in pair_ids:
        cg = build_anchor_graph(pid, descriptor_npz_dir, superglue_npz_dir, cfg)
        sens = measure_sensitivity(cg, to_student_graph(cg), student_model, diffusion_bundle, node_budget=8, edge_budget=8)
        out = local_match_anchor_preserving(cg, sens, sg_confidence_matrix_for_graph(cg, superglue_npz_dir), cfg)
        metric = metric_for_assignment(cg, out["assignment"], meta[pid], args.image_root, os.path.join(args.scannet_baseline_root, "SuperGluePretrainedNetwork"), convention)
        rows.append(
            {
                "pair_id": pid,
                "method": "FAPMatcher-SG Anchor-Preserving same3",
                "num_matches": metric["num_matches"],
                "num_inliers": metric["num_inliers"],
                "precision": metric["precision"],
                "matching_score": metric["matching_score"],
                "pose_error_R": metric["pose_error_R"],
                "pose_error_t": metric["pose_error_t"],
                "pose_error_max": metric["pose_error_max"],
                "Cand.Red.Full": out["candidate_reduction_full_space"],
                "Cand.Red.SGMatch": out["candidate_reduction_sg_match_space"],
                "Cand.Red.Expanded": out["candidate_reduction_expanded_graph"],
                "num_retained_candidates": out["num_retained_candidates"],
                "local_matching_success": out["local_matching_success"],
                "aggregation_success": out["aggregation_success"],
            }
        )
    return rows, summarize_anchor(rows, os.path.join(args.scannet_baseline_root, "SuperGluePretrainedNetwork"), "FAPMatcher-SG Anchor-Preserving same3")


def blocked_summary(method: str, status: str) -> Dict[str, object]:
    return {"method": method, "status": status, "num_pairs": 0, "AUC@5": "NA", "AUC@10": "NA", "AUC@20": "NA", "P": "NA", "MS": "NA"}


def write_report(path: str, title: str, summaries: List[Dict[str, object]]) -> None:
    lines = [f"# {title}", ""]
    for s in summaries:
        lines.append(f"## {s.get('method')}")
        for k, v in s.items():
            if k != "method":
                lines.append(f"- {k}: `{v}`")
        lines.append("")
    write_text(path, "\n".join(lines))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", default=".")
    p.add_argument("--scannet_baseline_root", required=True)
    p.add_argument("--image_root", required=True)
    p.add_argument("--pair_list", required=True)
    p.add_argument("--selected_pairs", required=True)
    p.add_argument("--metric_convention", required=True)
    p.add_argument("--loftr_checkpoint", required=True)
    p.add_argument("--quadtree_checkpoint", required=True)
    p.add_argument("--stage15b_dir", required=True)
    p.add_argument("--stage11d_dir", required=True)
    p.add_argument("--resolve_dependencies", action="store_true")
    p.add_argument("--install_missing_python_deps", action="store_true")
    p.add_argument("--run_import_check", action="store_true")
    p.add_argument("--run_baseline_smoke", action="store_true")
    p.add_argument("--run_same_pair_fapmatcher_sg", action="store_true")
    p.add_argument("--run_same_pair_comparison", action="store_true")
    p.add_argument("--skip_mot17", action="store_true")
    p.add_argument("--skip_3dmatch", action="store_true")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()
    ensure_dir(args.output_dir)
    protected = protected_diff_status()

    resolution = resolve_dependency_versions(args.scannet_baseline_root, args.output_dir)
    install_result = install_missing_dependencies(resolution, args.output_dir, args.install_missing_python_deps)
    import_ok, import_rows = run_import_checks(args.output_dir)
    pair_ids = load_selected_pair_ids(args.selected_pairs)

    superglue_rows: List[Dict[str, object]] = []
    loftr_rows: List[Dict[str, object]] = []
    quadtree_rows: List[Dict[str, object]] = []
    fap_rows: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []

    if not install_result.get("install_success") or not import_ok:
        summaries = [
            blocked_summary("SuperGlue baseline", "BLOCKED_DEPENDENCY_INSTALL_OR_IMPORT_FAILED"),
            blocked_summary("LoFTR indoor baseline", "BLOCKED_DEPENDENCY_INSTALL_OR_IMPORT_FAILED"),
            blocked_summary("QuadTree/LoFTR indoor baseline", "BLOCKED_DEPENDENCY_INSTALL_OR_IMPORT_FAILED"),
        ]
        blockers = ["DEPENDENCY_INSTALL_OR_IMPORT_FAILED"]
    else:
        blockers = []
        convention = read_json(args.metric_convention, {})
        superglue_rows, sg_summary = evaluate_superglue_selected(
            pair_ids,
            args.pair_list,
            args.image_root,
            os.path.join(args.scannet_baseline_root, "SuperGluePretrainedNetwork"),
            os.path.join("outputs", "fgap_stage4c_scannet_mini", "superglue_npz"),
            confidence_threshold=float(convention.get("confidence_threshold", 0.0) if isinstance(convention, dict) else 0.0),
        )
        try:
            loftr_rows, loftr_summary = run_loftr_pairs(pair_ids, args)
        except Exception as exc:
            loftr_summary = blocked_summary("LoFTR indoor baseline", f"BLOCKED_RUNTIME_ERROR:{type(exc).__name__}:{str(exc)[:300]}")
            blockers.append(str(loftr_summary["status"]))
        try:
            quadtree_rows, quadtree_summary = run_quadtree_pairs(pair_ids, args)
        except Exception as exc:
            quadtree_summary = blocked_summary("QuadTree/LoFTR indoor baseline", f"BLOCKED_RUNTIME_ERROR:{type(exc).__name__}:{str(exc)[:300]}")
            blockers.append(str(quadtree_summary["status"]))
        summaries = [sg_summary, loftr_summary, quadtree_summary]
        if args.run_same_pair_fapmatcher_sg:
            try:
                fap_rows, fap_summary = run_fapmatcher_sg_same_pairs(pair_ids, args)
                summaries.append(fap_summary)
            except Exception as exc:
                fap_summary = blocked_summary("FAPMatcher-SG Anchor-Preserving same3", f"BLOCKED_RUNTIME_ERROR:{type(exc).__name__}:{str(exc)[:300]}")
                summaries.append(fap_summary)
                blockers.append(str(fap_summary["status"]))

    smoke_dir = os.path.join(args.output_dir, "stage15c_c_baseline_smoke")
    write_csv(os.path.join(smoke_dir, "superglue_smoke_metrics.csv"), superglue_rows)
    write_csv(os.path.join(smoke_dir, "loftr_smoke_metrics.csv"), loftr_rows)
    write_csv(os.path.join(smoke_dir, "quadtree_smoke_metrics.csv"), quadtree_rows)
    write_csv(os.path.join(smoke_dir, "baseline_smoke_summary.csv"), summaries[:3])
    write_report(os.path.join(smoke_dir, "baseline_smoke_report.md"), "Stage 15C Baseline Smoke", summaries[:3])

    fap_dir = os.path.join(args.output_dir, "stage15c_d_same_pair_fapmatcher_sg")
    write_csv(os.path.join(fap_dir, "fapmatcher_sg_same3_pair_metrics.csv"), fap_rows)
    fap_summary = next((s for s in summaries if str(s.get("method", "")).startswith("FAPMatcher-SG")), blocked_summary("FAPMatcher-SG Anchor-Preserving same3", "NOT_RUN"))
    write_csv(os.path.join(fap_dir, "fapmatcher_sg_same3_summary.csv"), [fap_summary])
    write_report(os.path.join(fap_dir, "same_pair_fapmatcher_sg_report.md"), "Stage 15C Same-Pair FAPMatcher-SG", [fap_summary])

    comp_dir = os.path.join(args.output_dir, "stage15c_e_comparison")
    write_csv(os.path.join(comp_dir, "same_pair_baseline_vs_fapmatcher_sg.csv"), summaries)
    write_report(os.path.join(comp_dir, "same_pair_comparison_report.md"), "Stage 15C Same-Pair Comparison", summaries)

    dash = {
        "protected_source_diff": protected,
        "dependencies_installed": bool(install_result.get("install_success")),
        "install_result": install_result,
        "import_check_pass": import_ok,
        "loftr_checkpoint_available": os.path.exists(args.loftr_checkpoint),
        "loftr_smoke_run": bool(loftr_rows),
        "loftr_auc5": next((s.get("AUC@5") for s in summaries if s.get("method") == "LoFTR indoor baseline"), "NA"),
        "loftr_auc10": next((s.get("AUC@10") for s in summaries if s.get("method") == "LoFTR indoor baseline"), "NA"),
        "loftr_auc20": next((s.get("AUC@20") for s in summaries if s.get("method") == "LoFTR indoor baseline"), "NA"),
        "loftr_P": next((s.get("P") for s in summaries if s.get("method") == "LoFTR indoor baseline"), "NA"),
        "loftr_MS": next((s.get("MS") for s in summaries if s.get("method") == "LoFTR indoor baseline"), "NA"),
        "quadtree_checkpoint_available": os.path.exists(args.quadtree_checkpoint),
        "quadtree_smoke_run": bool(quadtree_rows),
        "quadtree_auc5": next((s.get("AUC@5") for s in summaries if s.get("method") == "QuadTree/LoFTR indoor baseline"), "NA"),
        "quadtree_auc10": next((s.get("AUC@10") for s in summaries if s.get("method") == "QuadTree/LoFTR indoor baseline"), "NA"),
        "quadtree_auc20": next((s.get("AUC@20") for s in summaries if s.get("method") == "QuadTree/LoFTR indoor baseline"), "NA"),
        "quadtree_P": next((s.get("P") for s in summaries if s.get("method") == "QuadTree/LoFTR indoor baseline"), "NA"),
        "quadtree_MS": next((s.get("MS") for s in summaries if s.get("method") == "QuadTree/LoFTR indoor baseline"), "NA"),
        "superglue_smoke_metrics": next((s for s in summaries if s.get("method") == "SuperGlue baseline"), {}),
        "fapmatcher_sg_same_pair_metrics_available": bool(fap_rows),
        "fapmatcher_sg_same_pair_metrics": fap_summary,
        "same_pair_comparison_available": bool(summaries),
        "next_recommended_action": "Resolve blockers, then rerun Stage 15C." if blockers else "If LoFTR/QuadTree metrics are valid, plan FAPMatcher integration into the strongest baseline candidate graph.",
        "blockers": blockers,
    }
    write_json(os.path.join(args.output_dir, "stage15c_dashboard.json"), dash)
    write_report(os.path.join(args.output_dir, "stage15c_report.md"), "Stage 15C Final Report", summaries)
    return 0 if not blockers else 1


if __name__ == "__main__":
    raise SystemExit(main())
