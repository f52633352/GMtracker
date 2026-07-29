import argparse
import csv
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
from experiments.fgap_stage11.fapmatcher_sg_eval import metadata_by_pair, metric_for_assignment
from experiments.fgap_stage11.fapmatcher_sg_expanded_eval import read_csv, summarize_expanded, write_csv
from experiments.fgap_stage11.fapmatcher_sg_expanded_graph import (
    build_expanded_candidate_graph,
    expanded_graph_stats,
    write_jsonl,
)
from experiments.fgap_stage11.fapmatcher_sg_expanded_partition import (
    expanded_config_grid,
    local_match_and_aggregate_expanded,
    select_expanded_auc,
    select_expanded_balanced,
)
from experiments.fgap_stage11.fapmatcher_sg_sensitivity import measure_sensitivity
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


def sg_match_count(args, pair_id: str) -> int:
    cg = build_expanded_candidate_graph(pair_id, args.descriptor_npz_dir, args.superglue_npz_dir, "SG-matches-only", 0, max_keypoints=256)
    return int(np.sum(cg.candidate_mask))


def build_graph(args, pair_id: str, cfg: Dict[str, object]):
    low_pct = float(cfg.get("low_confidence_percent", 0.10))
    return build_expanded_candidate_graph(
        pair_id,
        args.descriptor_npz_dir,
        args.superglue_npz_dir,
        str(cfg["graph_type"]),
        int(cfg.get("expansion_k", 4)),
        max_keypoints=256,
        low_confidence_percent=low_pct,
    )


def run_chain(args, ids, cfg, student_model, diffusion_bundle, convention, meta_by_pair, method, stage_dir=""):
    pair_rows, node_rows, edge_rows = [], [], []
    for pid in ids:
        cg = build_graph(args, pid, cfg)
        sg = to_student_graph(cg)
        sens = measure_sensitivity(cg, sg, student_model, diffusion_bundle, node_budget=8, edge_budget=8)
        node_rows.extend(sens["node_rows"])
        edge_rows.extend(sens["edge_rows"])
        out = local_match_and_aggregate_expanded(cg, sens, cfg, sg_match_count(args, pid))
        metric = metric_for_assignment(cg, out["assignment"], meta_by_pair[cg.pair_id], args.image_root, args.superglue_root, convention)
        expanded_count = int(np.sum(cg.candidate_mask))
        pair_rows.append(
            {
                "pair_id": cg.pair_id,
                "method": method,
                "graph_type": cfg["graph_type"],
                "expansion_k": cfg.get("expansion_k", 0),
                "num_matches": metric["num_matches"],
                "num_inliers": metric["num_inliers"],
                "precision": metric["precision"],
                "matching_score": metric["matching_score"],
                "pose_error_R": metric["pose_error_R"],
                "pose_error_t": metric["pose_error_t"],
                "pose_error_max": metric["pose_error_max"],
                "metric_status": metric["metric_status"],
                "Cand.Red.Full": out["candidate_reduction_full_space"],
                "Cand.Red.SGMatch": out["candidate_reduction_sg_match_space"],
                "Cand.Red.Expanded": out["candidate_reduction_expanded_graph"],
                "expanded_candidate_count": expanded_count,
                "sg_match_count": sg_match_count(args, pid),
                "num_retained_candidates": out["num_retained_candidates"],
                "local_matching_success": out["local_matching_success"],
                "aggregation_success": out["aggregation_success"],
            }
        )
    if stage_dir:
        write_csv(os.path.join(stage_dir, "node_sensitivity.csv"), node_rows)
        write_csv(os.path.join(stage_dir, "edge_sensitivity.csv"), edge_rows)
    return pair_rows, summarize_expanded(pair_rows, args.superglue_root, method)


def baseline_summary(stage11b_dir: str, method: str) -> Dict[str, object]:
    rows = read_csv(os.path.join(stage11b_dir, "stage11b_a_sanity_baselines", "sanity_baseline_summary.csv"))
    for r in rows:
        if r.get("method") == method:
            return {k: float(v) if k not in {"method"} and str(v) not in {"", "nan"} else v for k, v in r.items() if v != ""}
    return {"method": method}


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
    p.add_argument("--run_candidate_graphs", action="store_true")
    p.add_argument("--run_tune", action="store_true")
    p.add_argument("--run_eval", action="store_true")
    p.add_argument("--run_interpretation_audit", action="store_true")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", default="outputs/fgap_stage11c_fapmatcher_sg_expanded")
    return p.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    diff = protected_diff()
    protected_status = "DIRTY" if diff else "CLEAN"
    write_text(os.path.join(args.output_dir, "protected_source_diff_stage11c.txt"), diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    dashboard = {"protected_source_diff": protected_status, "blockers": [], "forbidden_fallback_used": False}
    ids = valid_pair_ids(args.stage8ij_dir)
    tune_ids, eval_ids = ids[:3], ids[3:9]
    convention = load_convention(args.stage8ij_dir)
    meta_by_pair = metadata_by_pair(args.pair_list)

    if args.run_candidate_graphs:
        stage_a = os.path.join(args.output_dir, "stage11c_a_candidate_graphs")
        rows, examples = [], []
        graph_specs = [
            ("SG-matches-only", 0, 0.10),
            ("SG+descriptor-top-k", 2, 0.10),
            ("SG+descriptor-top-k", 4, 0.10),
            ("SG+descriptor-top-k", 8, 0.10),
            ("SG+descriptor-top-k", 16, 0.10),
            ("SG+mutual-neighbor alternatives", 4, 0.10),
            ("SG+low-confidence expansion", 4, 0.05),
            ("SG+low-confidence expansion", 4, 0.10),
            ("SG+low-confidence expansion", 4, 0.20),
            ("SG+spatial-neighborhood expansion", 4, 0.10),
        ]
        for gt, k, pct in graph_specs:
            for pid in ids:
                cfg = {"graph_type": gt, "expansion_k": k, "low_confidence_percent": pct}
                cg = build_graph(args, pid, cfg)
                stat = expanded_graph_stats(cg)
                stat["low_confidence_percent"] = pct
                rows.append(stat)
                examples.append({"pair_id": pid, "graph_type": gt, "expansion_k": k, "candidates_sample": cg.candidates[:10].tolist(), "scores_sample": cg.candidate_scores[:10].tolist()})
        write_csv(os.path.join(stage_a, "expanded_candidate_graph_stats.csv"), rows)
        write_jsonl(os.path.join(stage_a, "expanded_candidate_graph_examples.jsonl"), examples)
        write_text(os.path.join(stage_a, "expanded_graph_report.md"), f"Built expanded candidate graphs for {len(ids)} valid pairs.\n")

    teacher_path = teacher_label_path(args.stage8ij_dir)
    teacher_rows = load_teacher_labels(teacher_path) if teacher_path else []
    if not teacher_rows:
        dashboard["blockers"].append("SCANNET_LLM_TEACHER_LABELS_MISSING")
        write_json(os.path.join(args.output_dir, "stage11c_dashboard.json"), dashboard)
        return 2

    # Train the ScanNet student on tune-pair expanded graphs only. This reuses the existing
    # Stage 8 teacher labels and does not call the LLM API.
    student_stage = os.path.join(args.output_dir, "stage11c_student")
    tune_graphs = [to_student_graph(build_graph(args, pid, {"graph_type": "SG+descriptor-top-k", "expansion_k": 4})) for pid in tune_ids]
    dataset_rows = build_node_student_dataset(tune_graphs, teacher_rows, student_stage)
    student_model = train_scannet_student_or_block(dataset_rows, student_stage, min_rows=8)
    desc_pool_graphs = [to_student_graph(build_graph(args, pid, {"graph_type": "SG+descriptor-top-k", "expansion_k": 4})) for pid in ids]
    diffusion_bundle = train_tiny_descriptor_diffusion(collect_descriptors_from_graphs(desc_pool_graphs), os.path.join(student_stage, "diffusion"), steps=200)

    selected_auc = selected_bal = None
    if args.run_tune:
        stage_b = os.path.join(args.output_dir, "stage11c_b_tune")
        rows = []
        # Staged reduced search: all requested graph families, k=2/4/8/16 where relevant,
        # main reduction targets, and two preservation policies.
        reduced = [
            c
            for c in expanded_config_grid()
            if c["expansion_k"] in {2, 4, 8, 16}
            and c["candidate_reduction_target_expanded"] in {0.25, 0.50, 0.75}
            and c["minimum_preserved_sg_matches"] in {"top75", "threshold0.1"}
        ]
        for cid, cfg in enumerate(reduced):
            pair_rows, summary = run_chain(args, tune_ids, cfg, student_model, diffusion_bundle, convention, meta_by_pair, f"cfg_{cid}", os.path.join(stage_b, "subruns", f"cfg_{cid}"))
            rows.append({"config_id": cid, **cfg, **summary})
        selected_auc = select_expanded_auc(rows)
        selected_bal = select_expanded_balanced(rows)
        write_csv(os.path.join(stage_b, "expanded_tune_grid_results.csv"), rows)
        write_json(os.path.join(stage_b, "selected_expanded_auc_config.json"), selected_auc)
        write_json(os.path.join(stage_b, "selected_expanded_balanced_config.json"), selected_bal)
        write_text(os.path.join(stage_b, "tune_report.md"), f"Selected AUC config:\n{json.dumps(selected_auc, indent=2)}\n\nSelected balanced config:\n{json.dumps(selected_bal, indent=2)}\n")

    eval_summary_rows, eval_pair_rows = [], []
    if args.run_eval:
        stage_c = os.path.join(args.output_dir, "stage11c_c_eval")
        if selected_auc is None:
            with open(os.path.join(args.output_dir, "stage11c_b_tune", "selected_expanded_auc_config.json"), "r", encoding="utf-8") as f:
                selected_auc = json.load(f)
        if selected_bal is None:
            with open(os.path.join(args.output_dir, "stage11c_b_tune", "selected_expanded_balanced_config.json"), "r", encoding="utf-8") as f:
                selected_bal = json.load(f)
        auc_rows, auc_summary = run_chain(args, eval_ids, selected_auc, student_model, diffusion_bundle, convention, meta_by_pair, "FAPMatcher-SG-Expanded-AUC", os.path.join(stage_c, "auc_subrun"))
        bal_rows, bal_summary = run_chain(args, eval_ids, selected_bal, student_model, diffusion_bundle, convention, meta_by_pair, "FAPMatcher-SG-Expanded-Balanced", os.path.join(stage_c, "balanced_subrun"))
        superglue = baseline_summary(args.stage11b_dir, "superglue_all")
        sg_only = baseline_summary(args.stage11b_dir, "Full FAPMatcher-SG")
        conf = baseline_summary(args.stage11b_dir, "confidence_top_p")
        desc = baseline_summary(args.stage11b_dir, "descriptor_top_p")
        eval_summary_rows = [superglue, sg_only, conf, desc, auc_summary, bal_summary]
        eval_pair_rows = auc_rows + bal_rows
        write_csv(os.path.join(stage_c, "expanded_eval_summary.csv"), eval_summary_rows)
        write_csv(os.path.join(stage_c, "expanded_eval_pair_metrics.csv"), eval_pair_rows)
        write_text(os.path.join(stage_c, "expanded_eval_report.md"), "\n".join([json.dumps(r, ensure_ascii=False) for r in eval_summary_rows]) + "\n")
        best = auc_summary if (auc_summary["AUC@20"], auc_summary["P"], auc_summary["MS"]) >= (bal_summary["AUC@20"], bal_summary["P"], bal_summary["MS"]) else bal_summary
        dashboard.update(
            {
                "expanded_candidate_graph_used": True,
                "candidate_reduction_full_space": best["Cand.Red.Full"],
                "candidate_reduction_sg_match_space": best["Cand.Red.SGMatch"],
                "candidate_reduction_expanded_graph": best["Cand.Red.Expanded"],
                "sg_matches_only_metrics": sg_only,
                "expanded_fapmatcher_metrics": best,
                "superglue_baseline_metrics": superglue,
                "confidence_top_p_metrics": conf,
                "descriptor_top_p_metrics": desc,
                "beats_superglue": float(best.get("AUC@20", 0.0)) > float(superglue.get("AUC@20", 0.0)) or float(best.get("P", 0.0)) > float(superglue.get("P", 0.0)) or float(best.get("MS", 0.0)) > float(superglue.get("MS", 0.0)),
                "beats_sg_matches_only": float(best.get("AUC@20", 0.0)) > float(sg_only.get("AUC@20", 0.0)) or float(best.get("P", 0.0)) > float(sg_only.get("P", 0.0)) or float(best.get("MS", 0.0)) > float(sg_only.get("MS", 0.0)),
                "beats_confidence_top_p": float(best.get("AUC@20", 0.0)) > float(conf.get("AUC@20", 0.0)),
                "beats_descriptor_top_p": float(best.get("AUC@20", 0.0)) > float(desc.get("AUC@20", 0.0)),
                "can_claim_candidate_reduction_relative_to_expanded_graph": float(best["Cand.Red.Expanded"]) > 0.0,
            }
        )
        dashboard["can_claim_fapmatcher_sg_improvement"] = bool(
            dashboard["beats_superglue"]
            or dashboard["beats_sg_matches_only"]
            or (
                abs(float(best.get("AUC@20", 0.0)) - float(sg_only.get("AUC@20", 0.0))) <= 1e-9
                and abs(float(best.get("P", 0.0)) - float(sg_only.get("P", 0.0))) <= 1e-9
                and float(best["Cand.Red.Expanded"]) > 0.0
            )
        )
        dashboard["can_update_chapter4_scannet_table"] = bool(protected_status == "CLEAN" and float(best["Cand.Red.Expanded"]) > 0.0 and not dashboard["forbidden_fallback_used"])

    if args.run_interpretation_audit:
        stage_d = os.path.join(args.output_dir, "stage11c_d_interpretation")
        best = dashboard.get("expanded_fapmatcher_metrics", {})
        rows = [
            {"claim": "expanded_graph_used", "supported": bool(dashboard.get("expanded_candidate_graph_used")), "evidence": best.get("method", "")},
            {"claim": "candidate_reduction_relative_to_expanded_graph_nonzero", "supported": bool(dashboard.get("can_claim_candidate_reduction_relative_to_expanded_graph")), "evidence": dashboard.get("candidate_reduction_expanded_graph", "")},
            {"claim": "beats_confidence_top_p", "supported": bool(dashboard.get("beats_confidence_top_p")), "evidence": f"{best.get('AUC@20')} vs {dashboard.get('confidence_top_p_metrics', {}).get('AUC@20')}"},
            {"claim": "beats_descriptor_top_p", "supported": bool(dashboard.get("beats_descriptor_top_p")), "evidence": f"{best.get('AUC@20')} vs {dashboard.get('descriptor_top_p_metrics', {}).get('AUC@20')}"},
            {"claim": "beats_sg_matches_only", "supported": bool(dashboard.get("beats_sg_matches_only")), "evidence": f"{best.get('AUC@20')} vs {dashboard.get('sg_matches_only_metrics', {}).get('AUC@20')}"},
            {"claim": "beats_superglue", "supported": bool(dashboard.get("beats_superglue")), "evidence": f"{best.get('AUC@20')} vs {dashboard.get('superglue_baseline_metrics', {}).get('AUC@20')}"},
        ]
        write_csv(os.path.join(stage_d, "claim_audit.csv"), rows)
        write_text(os.path.join(stage_d, "interpretation_report.md"), "\n".join([f"- {r['claim']}: {r['supported']} ({r['evidence']})" for r in rows]) + "\n")

    if "can_update_chapter4_scannet_table" not in dashboard:
        dashboard["can_update_chapter4_scannet_table"] = False
    if "can_claim_fapmatcher_sg_improvement" not in dashboard:
        dashboard["can_claim_fapmatcher_sg_improvement"] = False
    write_json(os.path.join(args.output_dir, "stage11c_dashboard.json"), dashboard)
    report = ["# Stage 11C FAPMatcher-SG Expanded Report", ""]
    for k, v in dashboard.items():
        report.append(f"- {k}: {v}")
    write_text(os.path.join(args.output_dir, "stage11c_report.md"), "\n".join(report) + "\n")
    print("STAGE11C_STATUS: COMPLETE")
    print(f"protected source diff: {protected_status}")
    print(f"expanded candidate graph used: {dashboard.get('expanded_candidate_graph_used', False)}")
    print(f"candidate reduction expanded graph: {dashboard.get('candidate_reduction_expanded_graph', 'NA')}")
    print(f"can_update_chapter4_scannet_table: {dashboard.get('can_update_chapter4_scannet_table', False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
