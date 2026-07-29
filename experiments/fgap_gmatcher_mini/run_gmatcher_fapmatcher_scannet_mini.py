import argparse
import csv
import os
import subprocess
import sys
import time
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import GMatcherMiniAdapter, StrictMethodBlocker
from experiments.fgap_gmatcher_mini.scannet_pose_metrics import load_pair_metadata, pair_id_from_names
from experiments.fgap_gmatcher_mini.teacher_student_importance import audit_teacher_student_availability


PAIR_COLUMNS = [
    "pair_id", "image0", "image1", "method", "method_variant", "valid_for_main_result", "invalid_reason",
    "feature_source", "keypoint_source", "descriptor_source", "graph_builder", "solver_name", "solver_file_path",
    "original_solver_used", "fallback_solver_used", "strict_method", "strict_mask_used", "assignment_subset_of_candidates",
    "teacher_labels_available", "student_model_available", "active_importance_prior", "active_node_forgetting",
    "active_diffusion_node_forgetting", "active_edge_forgetting", "active_sensitivity_estimation",
    "active_sensitivity_partition", "active_local_subgraph_matching", "active_patch_overlap",
    "active_protected_matches", "active_adaptive_expansion", "num_kpts0", "num_kpts1", "num_candidates",
    "candidate_reduction", "num_subgraphs", "max_subgraph_size", "high_sensitivity_edges_cut_rate",
    "low_sensitivity_edges_cut_rate", "num_matches", "num_inliers", "precision", "matching_score",
    "error_R", "error_t", "pose_error", "nan_or_inf", "runtime_sec",
]

SUMMARY_COLUMNS = [
    "method", "method_variant", "valid_for_main_result", "invalid_reason", "num_pairs", "AUC@5", "AUC@10",
    "AUC@20", "P", "MS", "Cand.Red.", "original_solver_used_rate", "fallback_solver_used_rate",
    "strict_mask_pass_rate", "teacher_student_active_rate", "diffusion_node_forgetting_active_rate",
    "edge_forgetting_active_rate", "sensitivity_partition_active_rate", "local_subgraph_matching_active_rate",
    "nan_or_inf_count",
]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, columns, rows) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def protected_diff() -> str:
    result = subprocess.run(
        ["git", "diff", "--", "GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def invalid_row(meta, method, variant, invalid_reason, adapter, ts_audit, strict_method, runtime_sec):
    teacher_available = ts_audit["teacher_status"] == "ACTIVE"
    student_available = ts_audit["student_status"] == "ACTIVE"
    return {
        "pair_id": pair_id_from_names(meta.image0, meta.image1),
        "image0": meta.image0,
        "image1": meta.image1,
        "method": method,
        "method_variant": variant,
        "valid_for_main_result": False,
        "invalid_reason": invalid_reason,
        "feature_source": "SuperPoint descriptors available; not used for valid full result",
        "keypoint_source": "SuperPoint",
        "descriptor_source": "SuperPoint",
        "graph_builder": "scannet_descriptor_pair_graph",
        "solver_name": adapter.metadata.solver_name,
        "solver_file_path": adapter.metadata.solver_file_path,
        "original_solver_used": False,
        "fallback_solver_used": False,
        "strict_method": bool(strict_method),
        "strict_mask_used": False,
        "assignment_subset_of_candidates": False,
        "teacher_labels_available": teacher_available,
        "student_model_available": student_available,
        "active_importance_prior": teacher_available and student_available,
        "active_node_forgetting": False,
        "active_diffusion_node_forgetting": False,
        "active_edge_forgetting": method in {"Full FAPMatcher", "FAPMatcher-pruning-ablation"},
        "active_sensitivity_estimation": False,
        "active_sensitivity_partition": False,
        "active_local_subgraph_matching": False,
        "active_patch_overlap": method in {"Full FAPMatcher", "FAPMatcher-pruning-ablation"},
        "active_protected_matches": False,
        "active_adaptive_expansion": False,
        "num_kpts0": "",
        "num_kpts1": "",
        "num_candidates": "",
        "candidate_reduction": "",
        "num_subgraphs": 0,
        "max_subgraph_size": "",
        "high_sensitivity_edges_cut_rate": "",
        "low_sensitivity_edges_cut_rate": "",
        "num_matches": "",
        "num_inliers": "",
        "precision": "",
        "matching_score": "",
        "error_R": "",
        "error_t": "",
        "pose_error": "",
        "nan_or_inf": False,
        "runtime_sec": runtime_sec,
    }


def summarize(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups = {}
    for row in rows:
        groups.setdefault((row["method"], row["method_variant"]), []).append(row)
    out = []
    for (method, variant), group in sorted(groups.items()):
        out.append(
            {
                "method": method,
                "method_variant": variant,
                "valid_for_main_result": False,
                "invalid_reason": sorted(set(str(r["invalid_reason"]) for r in group))[0],
                "num_pairs": len(group),
                "AUC@5": "",
                "AUC@10": "",
                "AUC@20": "",
                "P": "",
                "MS": "",
                "Cand.Red.": "",
                "original_solver_used_rate": 0.0,
                "fallback_solver_used_rate": 0.0,
                "strict_mask_pass_rate": 0.0,
                "teacher_student_active_rate": float(np.mean([bool(r["active_importance_prior"]) for r in group])),
                "diffusion_node_forgetting_active_rate": 0.0,
                "edge_forgetting_active_rate": float(np.mean([bool(r["active_edge_forgetting"]) for r in group])),
                "sensitivity_partition_active_rate": 0.0,
                "local_subgraph_matching_active_rate": 0.0,
                "nan_or_inf_count": 0,
            }
        )
    return out


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    parser.add_argument("--max_pairs", type=int, default=10)
    parser.add_argument("--max_keypoints", type=int, default=256)
    parser.add_argument("--strict_method", default="true")
    parser.add_argument("--allow_fallback", default="false")
    parser.add_argument("--teacher_dir", default="outputs/fgap_stage7a_llm_guided_fgap_api_budget")
    parser.add_argument("--student_dir", default="outputs/fgap_stage7b_llm_distillation/models")
    parser.add_argument("--output_dir", default="outputs/fgap_gmatcher_mini")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    strict_method = str(args.strict_method).lower() == "true"
    allow_fallback = str(args.allow_fallback).lower() == "true"
    diff = protected_diff()
    if diff:
        write_text(os.path.join(args.output_dir, "verification_blocked.md"), "Protected source diff detected.\n")
        return 2
    metas = load_pair_metadata(args.pair_list, max_pairs=args.max_pairs)
    adapter = GMatcherMiniAdapter(strict_method=strict_method, allow_fallback=allow_fallback)
    ts_audit = audit_teacher_student_availability(args.teacher_dir, args.student_dir)
    rows = []
    methods = [
        ("GMatcher-mini baseline", "strict_original_solver"),
        ("Full FAPMatcher", "strict_full_method"),
        ("FAPMatcher-pruning-ablation", "strict_pruning_ablation"),
        ("Random Top-k", "ablation_only_invalid_main"),
        ("Affinity Top-k", "ablation_only_invalid_main"),
    ]
    for meta in metas:
        for method, variant in methods:
            start = time.perf_counter()
            reason = ""
            try:
                if method in {"GMatcher-mini baseline", "Full FAPMatcher", "FAPMatcher-pruning-ablation"}:
                    adapter._block_if_no_valid_solver()
                reason = "ABLATION_ONLY_INVALID_FOR_MAIN_RESULT"
            except StrictMethodBlocker as exc:
                reason = str(exc)
            if method == "Full FAPMatcher":
                reason = "FULL_FAPMATCHER_BLOCKED: original local GMatcher adapter and diffusion node forgetting are missing."
            elif method == "FAPMatcher-pruning-ablation" and "FULL" not in reason:
                reason = "PRUNING_ABLATION_ONLY: sensitivity partition/local GMatcher not active."
            rows.append(invalid_row(meta, method, variant, reason, adapter, ts_audit, strict_method, time.perf_counter() - start))
    summary = summarize(rows)
    write_csv(os.path.join(args.output_dir, "scannet_pair_metrics.csv"), PAIR_COLUMNS, rows)
    write_csv(os.path.join(args.output_dir, "scannet_method_summary.csv"), SUMMARY_COLUMNS, summary)
    write_text(
        os.path.join(args.output_dir, "strict_verification_report.md"),
        "METHOD FIDELITY STATUS: PARTIAL\n\n"
        "Current implementation cannot yet produce a valid full FAPMatcher result. The blocker is: "
        "frozen GMTracker/GMatcher local-subgraph ScanNet adapter and diffusion node forgetting are missing.\n",
    )
    print("METHOD FIDELITY STATUS: PARTIAL")
    print("protected source diff status: CLEAN")
    print(f"original GMatcher usage status: available={adapter.metadata.original_solver_available}, used=False")
    print("fallback status: blocked; ablation rows invalid for main result")
    print(f"teacher/student status: {ts_audit['teacher_status']} / {ts_audit['student_status']}")
    print("importance-vs-sensitivity separation status: ENFORCED_BY_SCHEMA")
    print("diffusion node forgetting status: DIFFUSION_NODE_FORGETTING_MISSING")
    print("edge forgetting status: IMPLEMENTED_NOT_WIRED")
    print("sensitivity estimation status: NOT_ACTIVE_WITH_ORIGINAL_SOLVER")
    print("sensitivity-weighted partitioning status: NOT_ACTIVE")
    print("local subgraph matching status: MISSING")
    print("metric validity status: no full-method metrics emitted")
    print("valid methods for main result: none")
    print("invalid methods and reasons: see scannet_method_summary.csv")
    print("whether metric tuning can start: NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

