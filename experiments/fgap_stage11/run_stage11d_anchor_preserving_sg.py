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

from experiments.fgap_stage8.scannet_student_importance import (
    build_node_student_dataset,
    load_teacher_labels,
    train_scannet_student_or_block,
)
from experiments.fgap_stage8.strict_diffusion_forgetting import collect_descriptors_from_graphs, train_tiny_descriptor_diffusion
from experiments.fgap_stage11.fapmatcher_sg_anchor_eval import baseline_summary, read_csv, summarize_anchor, write_csv
from experiments.fgap_stage11.fapmatcher_sg_anchor_preserving import (
    anchor_config_grid,
    anchor_mask_from_policy,
    build_anchor_graph,
    local_match_anchor_preserving,
    select_anchor_auc,
    select_anchor_balanced,
    sg_confidence_matrix_for_graph,
)
from experiments.fgap_stage11.fapmatcher_sg_eval import metadata_by_pair, metric_for_assignment
from experiments.fgap_stage11.fapmatcher_sg_expanded_graph import expanded_graph_stats, write_jsonl
from experiments.fgap_stage11.fapmatcher_sg_sensitivity import assignment_from_score, measure_sensitivity
from experiments.fgap_stage11.superglue_candidate_graph import to_student_graph


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def protected_diff() -> str:
    r = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return r.stdout.strip()


def valid_pair_ids(stage8ij_dir: str) -> List[str]:
    rows = read_csv(os.path.join(stage8ij_dir, "stage8i_d_valid_pairs", "valid_pair_candidates.csv"))
    return [r["pair_id"] for r in rows if str(r.get("valid_pair")).lower() == "true"]


def teacher_label_path(stage8ij_dir: str) -> str:
    candidates = [
        os.path.join(stage8ij_dir, "stage8j_valid_pair_strict_fapmatcher", "combined_scannet_llm_parsed.jsonl"),
        os.path.join(stage8ij_dir, "stage8c_scannet_student", "scannet_llm_parsed.jsonl"),
        os.path.join("outputs", "fgap_stage8_strict_fidelity_scannet", "stage8c_scannet_student", "scannet_llm_parsed.jsonl"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return ""


def load_convention(stage8ij_dir: str) -> Dict[str, object]:
    with open(os.path.join(stage8ij_dir, "stage8i_c_convention_search", "best_convention.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def run_anchor_chain(args, ids, cfg, student_model, diffusion_bundle, convention, meta_by_pair, method, stage_dir=""):
    pair_rows, node_rows, edge_rows = [], [], []
    for pid in ids:
        cg = build_anchor_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, cfg)
        sg_conf = sg_confidence_matrix_for_graph(cg, args.superglue_npz_dir)
        sens = measure_sensitivity(cg, to_student_graph(cg), student_model, diffusion_bundle, node_budget=8, edge_budget=8)
        node_rows.extend(sens["node_rows"])
        edge_rows.extend(sens["edge_rows"])
        out = local_match_anchor_preserving(cg, sens, sg_conf, cfg)
        metric = metric_for_assignment(cg, out["assignment"], meta_by_pair[cg.pair_id], args.image_root, args.superglue_root, convention)
        pair_rows.append(
            {
                "pair_id": cg.pair_id,
                "method": method,
                "graph_type": cfg["graph_type"],
                "expansion_k": cfg.get("expansion_k", 0),
                "anchor_policy": cfg.get("anchor_policy", ""),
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
                "num_anchors": out["num_anchors"],
                "num_retained_candidates": out["num_retained_candidates"],
                "expanded_candidate_count": int(np.sum(cg.candidate_mask)),
                "local_matching_success": out["local_matching_success"],
                "aggregation_success": out["aggregation_success"],
            }
        )
    if stage_dir:
        write_csv(os.path.join(stage_dir, "node_sensitivity.csv"), node_rows)
        write_csv(os.path.join(stage_dir, "edge_sensitivity.csv"), edge_rows)
    return pair_rows, summarize_anchor(pair_rows, args.superglue_root, method)


def run_same_count_baseline(args, ids, cfg, convention, meta_by_pair, retained_by_pair: Dict[str, int], method: str, mode: str):
    rows = []
    for pid in ids:
        cg = build_anchor_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, cfg)
        n = int(retained_by_pair.get(pid, 1))
        if mode == "confidence":
            score = sg_confidence_matrix_for_graph(cg, args.superglue_npz_dir)
        else:
            score = np.asarray(cg.descriptors0 @ cg.descriptors1.T, dtype=np.float32)
        score = np.where(cg.candidate_mask, score, -1.0)
        keep = np.zeros_like(cg.candidate_mask, dtype=bool)
        for idx in np.argsort(-score.reshape(-1), kind="mergesort")[: min(n, int(np.sum(cg.candidate_mask)))]:
            i, j = divmod(int(idx), score.shape[1])
            if score[i, j] < -0.5:
                break
            keep[i, j] = True
        assignment = assignment_from_score(np.where(keep, score, 0.0), keep)
        metric = metric_for_assignment(cg, assignment, meta_by_pair[cg.pair_id], args.image_root, args.superglue_root, convention)
        retained = int(np.sum(keep))
        rows.append(
            {
                "pair_id": pid,
                "method": method,
                "num_matches": metric["num_matches"],
                "num_inliers": metric["num_inliers"],
                "precision": metric["precision"],
                "matching_score": metric["matching_score"],
                "pose_error_R": metric["pose_error_R"],
                "pose_error_t": metric["pose_error_t"],
                "pose_error_max": metric["pose_error_max"],
                "Cand.Red.Full": float(1.0 - retained / max(1, len(cg.keypoints0) * len(cg.keypoints1))),
                "Cand.Red.SGMatch": float(1.0 - retained / max(1, int(np.sum(sg_confidence_matrix_for_graph(cg, args.superglue_npz_dir) > 0)))),
                "Cand.Red.Expanded": float(1.0 - retained / max(1, int(np.sum(cg.candidate_mask)))),
                "num_retained_candidates": retained,
                "expanded_candidate_count": int(np.sum(cg.candidate_mask)),
            }
        )
    return rows, summarize_anchor(rows, args.superglue_root, method)


def run_anchor_analysis(args, ids, convention, meta_by_pair, out_dir):
    policies = ["top50", "top75", "top90", "conf>0.1", "conf>0.2", "conf>0.3", "sg_matches_only_fapmatcher_selected"]
    rows, spatial_rows = [], []
    for pid in ids:
        cfg = {"graph_type": "SG-matches-only", "expansion_k": 0}
        cg = build_anchor_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, cfg)
        sg_conf = sg_confidence_matrix_for_graph(cg, args.superglue_npz_dir)
        vals = sg_conf[sg_conf > 0]
        for policy in policies:
            mask = anchor_mask_from_policy(cg, sg_conf, policy)
            assignment = assignment_from_score(np.where(mask, sg_conf, 0.0), mask)
            metric = metric_for_assignment(cg, assignment, meta_by_pair[pid], args.image_root, args.superglue_root, convention)
            rows.append(
                {
                    "pair_id": pid,
                    "anchor_policy": policy,
                    "sg_match_count": int(np.sum(sg_conf > 0)),
                    "anchor_count": int(np.sum(mask)),
                    "confidence_min": float(np.min(vals)) if vals.size else 0.0,
                    "confidence_median": float(np.median(vals)) if vals.size else 0.0,
                    "confidence_max": float(np.max(vals)) if vals.size else 0.0,
                    "num_matches": metric["num_matches"],
                    "num_inliers": metric["num_inliers"],
                    "precision": metric["precision"],
                    "matching_score": metric["matching_score"],
                    "pose_error_max": metric["pose_error_max"],
                }
            )
            pts = cg.keypoints0[np.where(np.any(mask, axis=1))[0]] if np.any(mask) else np.zeros((0, 2))
            area = 0.0
            if len(pts):
                span = np.ptp(pts, axis=0)
                full_span = np.ptp(cg.keypoints0, axis=0)
                area = float(np.prod(span) / max(1e-6, np.prod(full_span)))
            spatial_rows.append({"pair_id": pid, "anchor_policy": policy, "anchor_spatial_area_ratio": area})
    write_csv(os.path.join(out_dir, "anchor_quality_by_confidence.csv"), rows)
    write_csv(os.path.join(out_dir, "anchor_spatial_coverage.csv"), spatial_rows)
    write_text(os.path.join(out_dir, "anchor_analysis_report.md"), f"Anchor policies evaluated on {len(ids)} valid pairs.\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--superglue_root", default="external/SuperGluePretrainedNetwork")
    p.add_argument("--image_root", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_images")
    p.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    p.add_argument("--superglue_npz_dir", default="outputs/fgap_stage4c_scannet_mini/superglue_npz")
    p.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    p.add_argument("--stage8ij_dir", default="outputs/fgap_stage8ij_scannet_recovery")
    p.add_argument("--stage11_dir", default="outputs/fgap_stage11_fapmatcher_sg")
    p.add_argument("--stage11b_dir", default="outputs/fgap_stage11b_fapmatcher_sg_ablation")
    p.add_argument("--stage11c_dir", default="outputs/fgap_stage11c_fapmatcher_sg_expanded")
    p.add_argument("--run_anchor_analysis", action="store_true")
    p.add_argument("--run_anchor_graphs", action="store_true")
    p.add_argument("--run_tune", action="store_true")
    p.add_argument("--run_eval", action="store_true")
    p.add_argument("--run_claim_audit", action="store_true")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", default="outputs/fgap_stage11d_anchor_preserving_sg")
    return p.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    diff = protected_diff()
    protected_status = "DIRTY" if diff else "CLEAN"
    write_text(os.path.join(args.output_dir, "protected_source_diff_stage11d.txt"), diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    ids = valid_pair_ids(args.stage8ij_dir)
    tune_ids, eval_ids = ids[:3], ids[3:9]
    convention = load_convention(args.stage8ij_dir)
    meta_by_pair = metadata_by_pair(args.pair_list)
    dashboard = {"protected_source_diff": protected_status, "blockers": [], "forbidden_fallback_used": False}

    if args.run_anchor_analysis:
        run_anchor_analysis(args, ids, convention, meta_by_pair, os.path.join(args.output_dir, "stage11d_a_anchor_analysis"))

    if args.run_anchor_graphs:
        stage_b = os.path.join(args.output_dir, "stage11d_b_anchor_graphs")
        rows, examples = [], []
        for graph_type in ["SG+spatial-neighborhood expansion", "SG+descriptor-top-k", "SG+low-confidence expansion"]:
            for k in [2, 4, 8]:
                for policy in ["top75", "top90", "conf>0.2", "sg_matches_only_fapmatcher_selected"]:
                    cfg = {"graph_type": graph_type, "expansion_k": k, "anchor_policy": policy}
                    for pid in ids:
                        cg = build_anchor_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, cfg)
                        sg_conf = sg_confidence_matrix_for_graph(cg, args.superglue_npz_dir)
                        anchors = anchor_mask_from_policy(cg, sg_conf, policy)
                        stat = expanded_graph_stats(cg)
                        stat["anchor_policy"] = policy
                        stat["anchor_count"] = int(np.sum(anchors))
                        rows.append(stat)
                        examples.append({"pair_id": pid, "graph_type": graph_type, "expansion_k": k, "anchor_policy": policy, "anchor_count": int(np.sum(anchors)), "candidate_sample": cg.candidates[:10].tolist()})
        write_csv(os.path.join(stage_b, "anchor_expanded_graph_stats.csv"), rows)
        write_jsonl(os.path.join(stage_b, "anchor_graph_examples.jsonl"), examples)
        write_text(os.path.join(stage_b, "anchor_graph_report.md"), f"Anchor-preserving graph variants built for {len(ids)} valid pairs.\n")

    teacher_path = teacher_label_path(args.stage8ij_dir)
    teacher_rows = load_teacher_labels(teacher_path) if teacher_path else []
    if not teacher_rows:
        dashboard["blockers"].append("SCANNET_LLM_TEACHER_LABELS_MISSING")
        write_json(os.path.join(args.output_dir, "stage11d_dashboard.json"), dashboard)
        return 2
    student_stage = os.path.join(args.output_dir, "stage11d_student")
    train_graphs = [to_student_graph(build_anchor_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, {"graph_type": "SG+spatial-neighborhood expansion", "expansion_k": 4})) for pid in tune_ids]
    dataset_rows = build_node_student_dataset(train_graphs, teacher_rows, student_stage)
    student_model = train_scannet_student_or_block(dataset_rows, student_stage, min_rows=8)
    desc_pool_graphs = [to_student_graph(build_anchor_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, {"graph_type": "SG+spatial-neighborhood expansion", "expansion_k": 4})) for pid in ids]
    diffusion_bundle = train_tiny_descriptor_diffusion(collect_descriptors_from_graphs(desc_pool_graphs), os.path.join(student_stage, "diffusion"), steps=200)

    selected_auc = selected_bal = None
    if args.run_tune:
        stage_c = os.path.join(args.output_dir, "stage11d_c_tune")
        rows = []
        reduced = [
            c
            for c in anchor_config_grid()
            if c["graph_type"] in {"SG+spatial-neighborhood expansion", "SG+descriptor-top-k"}
            and c["expansion_k"] in {2, 4, 8}
            and c["anchor_policy"] in {"top75", "top90", "conf>0.2", "sg_matches_only_fapmatcher_selected"}
            and c["candidate_reduction_target_expanded"] in {0.10, 0.25, 0.50}
            and c["alternative_conflict_penalty"] in {0.5, 1.0}
        ]
        for cid, cfg in enumerate(reduced):
            pair_rows, summary = run_anchor_chain(args, tune_ids, cfg, student_model, diffusion_bundle, convention, meta_by_pair, f"cfg_{cid}", os.path.join(stage_c, "subruns", f"cfg_{cid}"))
            rows.append({"config_id": cid, **cfg, **summary})
        selected_auc = select_anchor_auc(rows)
        selected_bal = select_anchor_balanced(rows)
        write_csv(os.path.join(stage_c, "anchor_tune_grid_results.csv"), rows)
        write_json(os.path.join(stage_c, "selected_anchor_auc_config.json"), selected_auc)
        write_json(os.path.join(stage_c, "selected_anchor_balanced_config.json"), selected_bal)
        write_text(os.path.join(stage_c, "tune_report.md"), f"Selected AUC config:\n{json.dumps(selected_auc, indent=2)}\n\nSelected balanced config:\n{json.dumps(selected_bal, indent=2)}\n")

    if args.run_eval:
        stage_d = os.path.join(args.output_dir, "stage11d_d_eval")
        if selected_auc is None:
            with open(os.path.join(args.output_dir, "stage11d_c_tune", "selected_anchor_auc_config.json"), "r", encoding="utf-8") as f:
                selected_auc = json.load(f)
        if selected_bal is None:
            with open(os.path.join(args.output_dir, "stage11d_c_tune", "selected_anchor_balanced_config.json"), "r", encoding="utf-8") as f:
                selected_bal = json.load(f)
        auc_rows, auc_summary = run_anchor_chain(args, eval_ids, selected_auc, student_model, diffusion_bundle, convention, meta_by_pair, "AnchorPreserving-FAPMatcher-SG-AUC", os.path.join(stage_d, "auc_subrun"))
        bal_rows, bal_summary = run_anchor_chain(args, eval_ids, selected_bal, student_model, diffusion_bundle, convention, meta_by_pair, "AnchorPreserving-FAPMatcher-SG-Balanced", os.path.join(stage_d, "balanced_subrun"))
        retained_by_pair = {r["pair_id"]: int(r["num_retained_candidates"]) for r in auc_rows}
        conf_rows, conf_summary = run_same_count_baseline(args, eval_ids, selected_auc, convention, meta_by_pair, retained_by_pair, "confidence_top_p_same_retained", "confidence")
        desc_rows, desc_summary = run_same_count_baseline(args, eval_ids, selected_auc, convention, meta_by_pair, retained_by_pair, "descriptor_top_p_same_retained", "descriptor")
        sg_only = baseline_summary(args.stage11b_dir, "Full FAPMatcher-SG")
        stage11c_rows = read_csv(os.path.join(args.stage11c_dir, "stage11c_c_eval", "expanded_eval_summary.csv"))
        stage11c = next((r for r in stage11c_rows if r.get("method") == "FAPMatcher-SG-Expanded-AUC"), {})
        summary_rows = [sg_only, stage11c, auc_summary, bal_summary, conf_summary, desc_summary]
        pair_rows = auc_rows + bal_rows + conf_rows + desc_rows
        write_csv(os.path.join(stage_d, "anchor_eval_summary.csv"), summary_rows)
        write_csv(os.path.join(stage_d, "anchor_eval_pair_metrics.csv"), pair_rows)
        write_text(os.path.join(stage_d, "anchor_eval_report.md"), "\n".join([json.dumps(r, ensure_ascii=False) for r in summary_rows]) + "\n")
        best = auc_summary if (auc_summary["AUC@20"], auc_summary["P"], auc_summary["MS"]) >= (bal_summary["AUC@20"], bal_summary["P"], bal_summary["MS"]) else bal_summary
        sg_auc20 = float(sg_only.get("AUC@20", 0.0))
        sg_p = float(sg_only.get("P", 0.0))
        dashboard.update(
            {
                "anchor_preserving_graph_used": True,
                "selected_anchor_policy": selected_auc.get("anchor_policy"),
                "candidate_reduction_full_space": best["Cand.Red.Full"],
                "candidate_reduction_sg_match_space": best["Cand.Red.SGMatch"],
                "candidate_reduction_expanded_graph": best["Cand.Red.Expanded"],
                "sg_matches_only_metrics": sg_only,
                "stage11c_expanded_metrics": stage11c,
                "anchor_auc_priority_metrics": auc_summary,
                "anchor_balanced_metrics": bal_summary,
                "confidence_top_p_metrics": conf_summary,
                "descriptor_top_p_metrics": desc_summary,
                "recovers_sg_auc": float(best["AUC@20"]) >= sg_auc20 * 0.95 and float(best["P"]) >= sg_p * 0.95,
                "improves_ms_over_sg": float(best["MS"]) > float(sg_only.get("MS", 0.0)),
                "beats_confidence_top_p": float(best["AUC@20"]) > float(conf_summary.get("AUC@20", 0.0)),
                "beats_descriptor_top_p": float(best["AUC@20"]) > float(desc_summary.get("AUC@20", 0.0)),
                "can_claim_candidate_reduction_relative_to_expanded_graph": float(best["Cand.Red.Expanded"]) > 0.0,
            }
        )
        dashboard["can_claim_fapmatcher_sg_expanded_tradeoff_improvement"] = bool(
            dashboard["recovers_sg_auc"]
            and dashboard["can_claim_candidate_reduction_relative_to_expanded_graph"]
            and (dashboard["improves_ms_over_sg"] or dashboard["beats_confidence_top_p"] or dashboard["beats_descriptor_top_p"])
        )
        dashboard["can_update_chapter4_scannet_table"] = bool(protected_status == "CLEAN" and not dashboard["forbidden_fallback_used"] and float(best["Cand.Red.Expanded"]) > 0.0)

    if args.run_claim_audit:
        stage_e = os.path.join(args.output_dir, "stage11d_e_claim_audit")
        rows = [
            {"claim": "recovers_sg_auc", "supported": dashboard.get("recovers_sg_auc", False), "evidence": dashboard.get("anchor_auc_priority_metrics", {}).get("AUC@20", "")},
            {"claim": "expanded_graph_reduction_nonzero", "supported": dashboard.get("can_claim_candidate_reduction_relative_to_expanded_graph", False), "evidence": dashboard.get("candidate_reduction_expanded_graph", "")},
            {"claim": "improves_ms_over_sg", "supported": dashboard.get("improves_ms_over_sg", False), "evidence": dashboard.get("anchor_auc_priority_metrics", {}).get("MS", "")},
            {"claim": "beats_confidence_top_p", "supported": dashboard.get("beats_confidence_top_p", False), "evidence": dashboard.get("confidence_top_p_metrics", {}).get("AUC@20", "")},
            {"claim": "beats_descriptor_top_p", "supported": dashboard.get("beats_descriptor_top_p", False), "evidence": dashboard.get("descriptor_top_p_metrics", {}).get("AUC@20", "")},
        ]
        write_csv(os.path.join(stage_e, "anchor_claim_audit.csv"), rows)
        write_text(os.path.join(stage_e, "anchor_claim_report.md"), "\n".join([f"- {r['claim']}: {r['supported']} ({r['evidence']})" for r in rows]) + "\n")

    if "can_update_chapter4_scannet_table" not in dashboard:
        dashboard["can_update_chapter4_scannet_table"] = False
    if "can_claim_fapmatcher_sg_expanded_tradeoff_improvement" not in dashboard:
        dashboard["can_claim_fapmatcher_sg_expanded_tradeoff_improvement"] = False
    write_json(os.path.join(args.output_dir, "stage11d_dashboard.json"), dashboard)
    report = ["# Stage 11D Anchor-Preserving FAPMatcher-SG Report", ""]
    for k, v in dashboard.items():
        report.append(f"- {k}: {v}")
    write_text(os.path.join(args.output_dir, "stage11d_report.md"), "\n".join(report) + "\n")
    print("STAGE11D_STATUS: COMPLETE")
    print(f"protected source diff: {protected_status}")
    print(f"selected anchor policy: {dashboard.get('selected_anchor_policy', 'NA')}")
    print(f"candidate reduction expanded graph: {dashboard.get('candidate_reduction_expanded_graph', 'NA')}")
    print(f"can_update_chapter4_scannet_table: {dashboard.get('can_update_chapter4_scannet_table', False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
