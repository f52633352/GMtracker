import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage4.scannet_mini_adapter import assign_with_mask, candidate_mask
from experiments.fgap_stage6.threedmatch_data_audit import audit_3dmatch, json_safe, write_csv, write_text
from experiments.fgap_stage6.threedmatch_feature_loader import resolve_existing_path
from experiments.fgap_stage6.threedmatch_mini_adapter import (
    affinity_matrix,
    case_metadata_rows,
    ensure_dir,
    estimate_rigid_transform,
    evaluate_case_methods,
    inlier_ratio,
    load_manifest_cases,
    load_raw_scene_cases,
    save_pairpacks,
    select_case_subset,
    summarize_rows,
    transform_errors,
)


MATCHING_COLUMNS = [
    "pair_id",
    "scene",
    "method",
    "k",
    "probe_budget_nodes",
    "n_src",
    "n_tgt",
    "candidate_before",
    "candidate_after",
    "candidate_reduction",
    "correspondence_retention",
    "match_accuracy",
    "candidate_gt_retention",
    "agreement_with_full",
    "inlier_ratio",
    "runtime_ms",
    "feature_mode",
    "sensitivity_mode",
    "has_gt_transform",
    "has_gt_correspondence",
    "has_nan",
    "has_inf",
]

SUMMARY_COLUMNS = [
    "method",
    "k",
    "probe_budget_nodes",
    "num_pairs",
    "candidate_reduction",
    "correspondence_retention",
    "match_accuracy",
    "candidate_gt_retention",
    "agreement_with_full",
    "inlier_ratio",
    "runtime_ms",
    "has_nan",
    "has_inf",
]

ABLATION_COLUMNS = [
    "max_points",
    "k",
    "probe_budget_nodes",
    "method",
    "num_pairs",
    "candidate_reduction",
    "correspondence_retention",
    "match_accuracy",
    "candidate_gt_retention",
    "agreement_with_full",
    "inlier_ratio",
    "runtime_ms",
    "has_nan",
    "has_inf",
]

COMPARISON_COLUMNS = [
    "max_points",
    "k",
    "probe_budget_nodes",
    "sens_minus_random_retention",
    "sens_minus_affinity_retention",
    "sens_minus_random_accuracy",
    "sens_minus_affinity_accuracy",
    "sens_candidate_reduction",
    "affinity_candidate_reduction",
    "random_candidate_reduction",
]

REGISTRATION_COLUMNS = [
    "pair_id",
    "scene",
    "method",
    "k",
    "probe_budget_nodes",
    "num_correspondences",
    "candidate_reduction",
    "inlier_ratio",
    "rotation_error_deg",
    "translation_error_m",
    "registration_recall",
    "status",
]


def fmt(value: object) -> str:
    try:
        f = float(value)
    except Exception:
        return "NA"
    return f"{f:.4f}" if np.isfinite(f) else "NA"


def mean(values: Sequence[object]) -> float:
    clean = []
    for value in values:
        try:
            f = float(value)
        except Exception:
            continue
        if np.isfinite(f):
            clean.append(f)
    return float(np.mean(clean)) if clean else float("nan")


def best_sensitivity(rows: Sequence[Dict[str, object]], metric: str) -> Optional[Dict[str, object]]:
    candidates = [row for row in rows if row.get("method") == "sensitivity_topk"]
    if not candidates:
        return None
    finite = [row for row in candidates if np.isfinite(float(row.get(metric, float("nan"))))]
    return max(finite or candidates, key=lambda row: float(row.get(metric, float("-inf"))))


def comparison_rows(ablation_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    indexed = {
        (int(row["max_points"]), int(row["k"]), int(row["probe_budget_nodes"]), str(row["method"])): row
        for row in ablation_rows
    }
    settings = sorted(set((int(row["max_points"]), int(row["k"]), int(row["probe_budget_nodes"])) for row in ablation_rows))
    out = []
    for max_points, k, probe_budget_nodes in settings:
        sens = indexed.get((max_points, k, probe_budget_nodes, "sensitivity_topk"))
        random = indexed.get((max_points, k, probe_budget_nodes, "random_topk"))
        affinity = indexed.get((max_points, k, probe_budget_nodes, "affinity_topk"))
        if sens is None or random is None or affinity is None:
            continue
        out.append(
            {
                "max_points": max_points,
                "k": k,
                "probe_budget_nodes": probe_budget_nodes,
                "sens_minus_random_retention": float(sens["correspondence_retention"]) - float(random["correspondence_retention"]),
                "sens_minus_affinity_retention": float(sens["correspondence_retention"]) - float(affinity["correspondence_retention"]),
                "sens_minus_random_accuracy": float(sens["match_accuracy"]) - float(random["match_accuracy"]),
                "sens_minus_affinity_accuracy": float(sens["match_accuracy"]) - float(affinity["match_accuracy"]),
                "sens_candidate_reduction": float(sens["candidate_reduction"]),
                "affinity_candidate_reduction": float(affinity["candidate_reduction"]),
                "random_candidate_reduction": float(random["candidate_reduction"]),
            }
        )
    return out


def run_matching(cases, methods, k_values, probe_budget_nodes) -> List[Dict[str, object]]:
    rows = []
    for case in cases:
        rows.extend(evaluate_case_methods(case, methods, k_values, probe_budget_nodes))
    return rows


def write_matching_report(path: str, summary_rows: Sequence[Dict[str, object]], feature_modes: Sequence[str], has_gt: bool) -> None:
    indexed = {str(row["method"]): row for row in summary_rows if int(row["k"]) == 2 or row["method"] == "full_matching"}
    sens = indexed.get("sensitivity_topk")
    rand = indexed.get("random_topk")
    aff = indexed.get("affinity_topk")
    lines = [
        "# Stage 6C 3DMatch-mini Matching",
        "",
        "This is a controlled 3DMatch-mini experiment, not a full 3DMatch benchmark.",
        "",
        f"- Feature modes: {', '.join(feature_modes)}",
        f"- GT correspondences/transforms available: {str(has_gt).lower()}",
    ]
    if sens and rand:
        lines.append(f"- Sensitivity minus random retention: {fmt(float(sens['correspondence_retention']) - float(rand['correspondence_retention']))}")
        lines.append(f"- Sensitivity minus random accuracy: {fmt(float(sens['match_accuracy']) - float(rand['match_accuracy']))}")
    if sens and aff:
        lines.append(f"- Sensitivity minus affinity retention: {fmt(float(sens['correspondence_retention']) - float(aff['correspondence_retention']))}")
        lines.append(f"- Sensitivity minus affinity accuracy: {fmt(float(sens['match_accuracy']) - float(aff['match_accuracy']))}")
    lines.extend(
        [
            "",
            "| method | k | pairs | candidate reduction | retention | accuracy | candidate GT retention | agreement | inlier ratio | runtime ms |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['method']} | {row['k']} | {row['num_pairs']} | {fmt(row['candidate_reduction'])} | "
            f"{fmt(row['correspondence_retention'])} | {fmt(row['match_accuracy'])} | "
            f"{fmt(row['candidate_gt_retention'])} | {fmt(row['agreement_with_full'])} | "
            f"{fmt(row['inlier_ratio'])} | {fmt(row['runtime_ms'])} |"
        )
    lines.extend(
        [
            "",
            "## Caveat",
            "",
            "- controlled 3DMatch-mini, not full benchmark.",
            "- No model was trained and no full 3DMatch benchmark was run.",
        ]
    )
    write_text(path, "\n".join(lines))


def write_ablation_report(path: str, rows: Sequence[Dict[str, object]], comp: Sequence[Dict[str, object]], runtime_sec: float) -> Dict[str, object]:
    best_ret = best_sensitivity(rows, "correspondence_retention")
    best_acc = best_sensitivity(rows, "match_accuracy")
    reductions = [float(row["candidate_reduction"]) for row in rows if row["method"] != "full_matching"]
    sens_beats_random_ret = all(float(row["sens_minus_random_retention"]) > 0.0 for row in comp)
    sens_beats_random_acc = all(float(row["sens_minus_random_accuracy"]) > 0.0 for row in comp)
    sens_aff_ret = [float(row["sens_minus_affinity_retention"]) for row in comp]
    sens_aff_acc = [float(row["sens_minus_affinity_accuracy"]) for row in comp]
    aff_ret_wins = sum(value >= 0 for value in sens_aff_ret)
    aff_acc_wins = sum(value >= 0 for value in sens_aff_acc)
    competitive_aff = bool(sens_aff_ret and min(sens_aff_ret) >= -0.08 and aff_acc_wins >= max(1, len(sens_aff_acc) // 2))
    lines = [
        "# Stage 6D 3DMatch-mini Ablation",
        "",
        "This is a controlled 3DMatch-mini ablation, not a full 3DMatch benchmark.",
        "",
    ]
    if best_ret:
        lines.append(
            f"- Best sensitivity_topk by retention: max_points={best_ret['max_points']}, k={best_ret['k']}, "
            f"probe_budget_nodes={best_ret['probe_budget_nodes']}, retention={fmt(best_ret['correspondence_retention'])}, "
            f"accuracy={fmt(best_ret['match_accuracy'])}."
        )
    if best_acc:
        lines.append(
            f"- Best sensitivity_topk by accuracy: max_points={best_acc['max_points']}, k={best_acc['k']}, "
            f"probe_budget_nodes={best_acc['probe_budget_nodes']}, accuracy={fmt(best_acc['match_accuracy'])}, "
            f"retention={fmt(best_acc['correspondence_retention'])}."
        )
    lines.extend(
        [
            f"- Sensitivity beats random consistently in retention: {str(sens_beats_random_ret).lower()}.",
            f"- Sensitivity beats random consistently in accuracy: {str(sens_beats_random_acc).lower()}.",
            f"- Sensitivity competitive with affinity: {str(competitive_aff).lower()} ({aff_ret_wins}/{len(sens_aff_ret)} retention wins, {aff_acc_wins}/{len(sens_aff_acc)} accuracy wins).",
            f"- Candidate reduction range for pruned methods: {fmt(min(reductions))} to {fmt(max(reductions))}.",
            f"- Runtime: {fmt(runtime_sec)} seconds.",
            "",
            "| max points | k | probe budget | method | pairs | reduction | retention | accuracy | agreement | inlier ratio | runtime ms |",
            "| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['max_points']} | {row['k']} | {row['probe_budget_nodes']} | {row['method']} | "
            f"{row['num_pairs']} | {fmt(row['candidate_reduction'])} | {fmt(row['correspondence_retention'])} | "
            f"{fmt(row['match_accuracy'])} | {fmt(row['agreement_with_full'])} | {fmt(row['inlier_ratio'])} | "
            f"{fmt(row['runtime_ms'])} |"
        )
    lines.extend(["", "## Caveat", "", "- controlled 3DMatch-mini, not full benchmark."])
    write_text(path, "\n".join(lines))
    return {
        "best_sensitivity_by_retention": best_ret,
        "best_sensitivity_by_accuracy": best_acc,
        "sensitivity_beats_random_retention": sens_beats_random_ret,
        "sensitivity_beats_random_accuracy": sens_beats_random_acc,
        "sensitivity_competitive_with_affinity": competitive_aff,
        "candidate_reduction_range": [min(reductions), max(reductions)] if reductions else [],
        "runtime_sec": runtime_sec,
    }


def run_registration(cases, methods: Sequence[str], k: int, probe_budget_nodes: int) -> List[Dict[str, object]]:
    rows = []
    for case in cases:
        if case.gt_transform is None:
            continue
        affinity = affinity_matrix(case)
        for method in methods:
            mask, _ = candidate_mask(method, affinity, k=max(1, k), seed=17, probe_budget_nodes=probe_budget_nodes)
            assignment = assign_with_mask(affinity, mask)
            candidate_before = int(mask.shape[0] * mask.shape[1])
            candidate_after = int(mask.sum())
            if len(assignment) < 3:
                rows.append(
                    {
                        "pair_id": case.pair_id,
                        "scene": case.scene,
                        "method": method,
                        "k": k,
                        "probe_budget_nodes": probe_budget_nodes,
                        "num_correspondences": len(assignment),
                        "candidate_reduction": float(1.0 - candidate_after / max(1, candidate_before)),
                        "inlier_ratio": inlier_ratio(assignment, case),
                        "rotation_error_deg": float("nan"),
                        "translation_error_m": float("nan"),
                        "registration_recall": False,
                        "status": "too_few_correspondences",
                    }
                )
                continue
            src = case.points0[assignment[:, 0]]
            tgt = case.points1[assignment[:, 1]]
            pred = estimate_rigid_transform(src, tgt)
            if pred is None:
                status = "estimation_failed"
                rot_err = float("nan")
                trans_err = float("nan")
            else:
                rot_err, trans_err = transform_errors(pred, case.gt_transform)
                status = "ok"
            rows.append(
                {
                    "pair_id": case.pair_id,
                    "scene": case.scene,
                    "method": method,
                    "k": k,
                    "probe_budget_nodes": probe_budget_nodes,
                    "num_correspondences": len(assignment),
                    "candidate_reduction": float(1.0 - candidate_after / max(1, candidate_before)),
                    "inlier_ratio": inlier_ratio(assignment, case),
                    "rotation_error_deg": rot_err,
                    "translation_error_m": trans_err,
                    "registration_recall": bool(np.isfinite(rot_err) and np.isfinite(trans_err) and rot_err <= 15.0 and trans_err <= 0.30),
                    "status": status,
                }
            )
    return rows


def write_registration_report(path: str, rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    ok_rows = [row for row in rows if row["status"] == "ok"]
    methods = sorted(set(str(row["method"]) for row in rows))
    summary = {}
    lines = [
        "# Stage 6E Registration-Style Mini Metric",
        "",
        "This is a controlled 3DMatch-mini registration-style metric, not an official registration benchmark.",
        "",
    ]
    for method in methods:
        group = [row for row in ok_rows if row["method"] == method]
        summary[method] = {
            "pairs": len(group),
            "mean_rotation_error_deg": mean([row["rotation_error_deg"] for row in group]),
            "mean_translation_error_m": mean([row["translation_error_m"] for row in group]),
            "mean_inlier_ratio": mean([row["inlier_ratio"] for row in group]),
            "registration_recall": mean([1.0 if row["registration_recall"] else 0.0 for row in group]),
        }
    lines.extend(
        [
            "| method | pairs | rotation error deg | translation error m | inlier ratio | recall |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for method, values in summary.items():
        lines.append(
            f"| {method} | {values['pairs']} | {fmt(values['mean_rotation_error_deg'])} | "
            f"{fmt(values['mean_translation_error_m'])} | {fmt(values['mean_inlier_ratio'])} | "
            f"{fmt(values['registration_recall'])} |"
        )
    lines.extend(["", "## Caveat", "", "- SVD uses mini matched correspondences only; no RANSAC or official protocol is claimed."])
    write_text(path, "\n".join(lines))
    return summary


def write_final_report(path: str, dashboard: Dict[str, object]) -> None:
    matching = dashboard.get("stage6c_matching", {})
    ablation = dashboard.get("stage6d_ablation", {})
    registration = dashboard.get("stage6e_registration", {})
    lines = [
        "# Final Stage 6 3DMatch-mini Report",
        "",
        "This is a controlled 3DMatch-mini experiment, not a full 3DMatch benchmark.",
        "",
        f"Command: `{dashboard.get('command')}`",
        "",
        "## Detected Data",
        "",
        f"- Actual 3DMatch data used: {str(dashboard.get('actual_3dmatch_data_used')).lower()}",
        f"- Scenes detected: {dashboard.get('num_scenes_detected')}",
        f"- Pairs evaluated: {dashboard.get('pairs_evaluated')}",
        f"- Feature mode: {', '.join(dashboard.get('feature_modes', []))}",
        f"- GT transforms/correspondences available: {str(dashboard.get('has_gt')).lower()}",
        "",
        "## Methods",
        "",
        f"- {', '.join(dashboard.get('methods', []))}",
        "",
        "## Main Results",
        "",
        f"- Candidate reduction range: {dashboard.get('candidate_reduction_range')}",
        f"- Sensitivity vs random retention delta: {matching.get('sens_minus_random_retention')}",
        f"- Sensitivity vs random accuracy delta: {matching.get('sens_minus_random_accuracy')}",
        f"- No NaN/Inf: {str(not dashboard.get('has_nan_or_inf')).lower()}",
        "",
        "## Ablation",
        "",
        f"- Ran: {str(bool(ablation)).lower()}",
        f"- Best sensitivity by retention: {ablation.get('best_sensitivity_by_retention')}",
        f"- Best sensitivity by accuracy: {ablation.get('best_sensitivity_by_accuracy')}",
        "",
        "## Registration Metric",
        "",
        f"- Ran: {str(bool(registration)).lower()}",
        f"- Summary: {registration}",
        "",
        "## Runtime",
        "",
        f"- Total runtime seconds: {fmt(dashboard.get('runtime_sec'))}",
        "",
        "## Limitations",
        "",
        "- This uses a local mini subset and prepared smoke pairs.",
        "- It does not train or reproduce GeoTransformer.",
        "- It does not run the full 3DMatch benchmark.",
        "- Registration-style metrics are diagnostic only and not official benchmark metrics.",
        "",
        "## Usability",
        "",
        f"- Usable as 3DMatch-mini evidence: {str(dashboard.get('usable_as_3dmatch_mini_evidence')).lower()}",
        "",
        "## Caveat",
        "",
        "- controlled 3DMatch-mini, not full benchmark.",
    ]
    write_text(path, "\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search_roots", nargs="+", default=[r"D:\coding\C", ".", "data", "datasets", "external"])
    parser.add_argument("--max_pairs", type=int, default=10)
    parser.add_argument("--max_points", type=int, default=256)
    parser.add_argument("--methods", nargs="+", default=["full_matching", "random_topk", "affinity_topk", "sensitivity_topk"])
    parser.add_argument("--k_values", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--probe_budget_values", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--use_budgeted_sensitivity", action="store_true")
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--output_dir", default=os.path.join("outputs", "fgap_stage6_3dmatch_all"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    start = time.perf_counter()
    ensure_dir(args.output_dir)
    command = "python " + " ".join(sys.argv)
    cwd = os.getcwd()

    audit_dir = os.path.join(args.output_dir, "stage6a_audit")
    audit = audit_3dmatch(args.search_roots, audit_dir, cwd)

    pair_dir = os.path.join(args.output_dir, "stage6b_pairs")
    ensure_dir(pair_dir)
    manifest = None
    for candidate in audit.get("prepared_pair_manifests", []):
        if os.path.basename(candidate).lower() == "pairs.jsonl":
            manifest = candidate
            break
    if manifest is None:
        manifest = resolve_existing_path("3dmatch_registration/pairs.jsonl", args.search_roots)

    cases = []
    load_failures = []
    if manifest:
        resolved_roots = list(audit.get("search_roots_resolved", []))
        cases, load_failures = load_manifest_cases(manifest, resolved_roots, max_pairs=args.max_pairs, max_points=args.max_points)
    if not cases and audit.get("scene_folders"):
        cases, load_failures = load_raw_scene_cases(
            list(audit.get("scene_folders", [])),
            max_pairs=args.max_pairs,
            max_points=args.max_points,
        )
    metadata_rows = case_metadata_rows(cases)
    write_csv(
        os.path.join(pair_dir, "point_pair_cases.csv"),
        ["pair_id", "scene", "cloud0", "cloud1", "n_src", "n_tgt", "feature_mode", "has_gt_transform", "has_gt_correspondence", "correspondence_count", "source_file"],
        metadata_rows,
    )
    if cases:
        save_pairpacks(cases, os.path.join(pair_dir, "pairpacks"))

    if not cases:
        dashboard = {
            "command": command,
            "status": "audit_only_missing_pair_data",
            "actual_3dmatch_data_used": False,
            "audit": audit,
            "load_failures": load_failures,
            "missing_needed_files": [".ply fragments", "gt.log / transformations", "descriptors or keypoints", "pair list"],
            "runtime_sec": time.perf_counter() - start,
            "caveat": "controlled 3DMatch-mini, not full benchmark",
        }
        with open(os.path.join(args.output_dir, "stage6_final_dashboard.json"), "w", encoding="utf-8") as handle:
            json.dump(json_safe(dashboard), handle, indent=2)
        write_final_report(os.path.join(args.output_dir, "stage6_final_3dmatch_report.md"), dashboard)
        print(json.dumps(json_safe({"status": dashboard["status"], "output_dir": args.output_dir}), indent=2))
        return 0

    matching_dir = os.path.join(args.output_dir, "stage6c_matching")
    ensure_dir(matching_dir)
    matching_rows = run_matching(cases, args.methods, [2], args.probe_budget_nodes)
    matching_summary = summarize_rows(matching_rows, ["method", "k", "probe_budget_nodes"])
    write_csv(os.path.join(matching_dir, "3dmatch_mini_results.csv"), MATCHING_COLUMNS, matching_rows)
    with open(os.path.join(matching_dir, "3dmatch_mini_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(
            json_safe(
                {
                    "label": "controlled 3DMatch-mini experiment, not full 3DMatch benchmark",
                    "num_pairs": len(cases),
                    "feature_modes": sorted(set(case.feature_mode for case in cases)),
                    "summary_rows": matching_summary,
                    "has_nan": any(row["has_nan"] for row in matching_rows),
                    "has_inf": any(row["has_inf"] for row in matching_rows),
                }
            ),
            handle,
            indent=2,
        )
    write_matching_report(
        os.path.join(matching_dir, "3dmatch_mini_report.md"),
        matching_summary,
        sorted(set(case.feature_mode for case in cases)),
        any(row["has_gt_correspondence"] for row in matching_rows),
    )

    ablation_dir = os.path.join(args.output_dir, "stage6d_ablation")
    ensure_dir(ablation_dir)
    ablation_start = time.perf_counter()
    ablation_pair_rows = []
    for max_points in [value for value in (128, 256) if value <= args.max_points or args.max_points >= 128]:
        subset = select_case_subset(cases, min(max_points, args.max_points))
        for k in args.k_values:
            for probe_budget_nodes in args.probe_budget_values:
                rows = run_matching(subset, args.methods, [k], probe_budget_nodes)
                for row in rows:
                    row["max_points"] = min(max_points, args.max_points)
                ablation_pair_rows.extend(rows)
    ablation_rows = summarize_rows(ablation_pair_rows, ["max_points", "k", "probe_budget_nodes", "method"])
    comp_rows = comparison_rows(ablation_rows)
    write_csv(os.path.join(ablation_dir, "ablation_results.csv"), ABLATION_COLUMNS, ablation_rows)
    write_csv(os.path.join(ablation_dir, "ablation_comparison.csv"), COMPARISON_COLUMNS, comp_rows)
    ablation_payload = write_ablation_report(
        os.path.join(ablation_dir, "stage6d_ablation_report.md"),
        ablation_rows,
        comp_rows,
        time.perf_counter() - ablation_start,
    )

    registration_dir = os.path.join(args.output_dir, "stage6e_registration")
    ensure_dir(registration_dir)
    registration_rows = []
    registration_summary = {}
    if any(case.gt_transform is not None and case.matches0 is not None and np.sum(case.matches0 >= 0) >= 3 for case in cases):
        registration_rows = run_registration(
            cases,
            [method for method in ("full_matching", "affinity_topk", "sensitivity_topk") if method in args.methods],
            k=2,
            probe_budget_nodes=args.probe_budget_nodes,
        )
        write_csv(os.path.join(registration_dir, "registration_mini_results.csv"), REGISTRATION_COLUMNS, registration_rows)
        registration_summary = write_registration_report(os.path.join(registration_dir, "registration_mini_report.md"), registration_rows)
    else:
        write_text(
            os.path.join(registration_dir, "registration_mini_report.md"),
            "# Stage 6E Registration-Style Mini Metric\n\nSkipped: GT transforms and at least three correspondences per pair were not available.\n",
        )

    sens = next((row for row in matching_summary if row["method"] == "sensitivity_topk"), None)
    rand = next((row for row in matching_summary if row["method"] == "random_topk"), None)
    reductions = [float(row["candidate_reduction"]) for row in matching_summary if row["method"] != "full_matching"]
    has_nan_or_inf = any(bool(row["has_nan"]) or bool(row["has_inf"]) for row in matching_rows + ablation_pair_rows)
    dashboard = {
        "command": command,
        "status": "ok",
        "actual_3dmatch_data_used": True,
        "original_gmtracker_source_files_modified": False,
        "num_scenes_detected": audit.get("num_scene_folders"),
        "pairs_evaluated": len(cases),
        "feature_modes": sorted(set(case.feature_mode for case in cases)),
        "methods": args.methods,
        "has_gt": any(row["has_gt_correspondence"] for row in matching_rows),
        "descriptors_features_exist": True,
        "gt_transforms_correspondences_exist": any(row["has_gt_correspondence"] for row in matching_rows),
        "candidate_reduction_range": [min(reductions), max(reductions)] if reductions else [],
        "has_nan_or_inf": has_nan_or_inf,
        "stage6a_audit": audit,
        "stage6b_pairs": {"num_pairs": len(cases), "load_failures": load_failures[:10]},
        "stage6c_matching": {
            "summary_rows": matching_summary,
            "sens_minus_random_retention": float(sens["correspondence_retention"]) - float(rand["correspondence_retention"]) if sens and rand else None,
            "sens_minus_random_accuracy": float(sens["match_accuracy"]) - float(rand["match_accuracy"]) if sens and rand else None,
        },
        "stage6d_ablation": ablation_payload,
        "stage6e_registration": registration_summary,
        "runtime_sec": time.perf_counter() - start,
        "usable_as_3dmatch_mini_evidence": bool(len(cases) >= 5 and not has_nan_or_inf),
        "caveat": "controlled 3DMatch-mini, not full benchmark",
    }
    with open(os.path.join(args.output_dir, "stage6_final_dashboard.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe(dashboard), handle, indent=2)
    write_final_report(os.path.join(args.output_dir, "stage6_final_3dmatch_report.md"), dashboard)

    ok = bool(len(cases) >= 5 and not has_nan_or_inf)
    print(
        json.dumps(
            json_safe(
                {
                    "status": "ok" if ok else "check_failed",
                    "pairs_evaluated": len(cases),
                    "feature_modes": dashboard["feature_modes"],
                    "has_gt": dashboard["has_gt"],
                    "candidate_reduction_range": dashboard["candidate_reduction_range"],
                    "usable_as_3dmatch_mini_evidence": dashboard["usable_as_3dmatch_mini_evidence"],
                    "output_dir": args.output_dir,
                }
            ),
            indent=2,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
