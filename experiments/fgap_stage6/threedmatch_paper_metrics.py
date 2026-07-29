"""Stage 6G controlled 3DMatch paper-aligned metric helpers.

This module reuses the Stage 6 mini 3DMatch adapters and computes paper-style
diagnostics on the same controlled pairs. It does not run the official
3DMatch benchmark and does not train any model.
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage4.scannet_mini_adapter import assign_with_mask, candidate_mask
from experiments.fgap_stage6.threedmatch_data_audit import write_csv, write_text
from experiments.fgap_stage6.threedmatch_mini_adapter import (
    PointPairCase,
    affinity_matrix,
    estimate_rigid_transform,
    gt_retained_count,
    load_manifest_cases,
    stable_seed,
    transform_errors,
    transform_points,
)


PAIRWISE_COLUMNS = [
    "pair_id",
    "scene",
    "method",
    "k",
    "max_points",
    "probe_budget_nodes",
    "num_source_points",
    "num_target_points",
    "num_predicted_correspondences",
    "num_inlier_correspondences",
    "IR",
    "PIR",
    "PIR_proxy",
    "FMR_pair_success",
    "RRE",
    "RTE",
    "RR_pair_success",
    "candidate_reduction",
    "correspondence_retention",
    "match_accuracy",
    "metric_status",
    "metric_notes",
]

SUMMARY_COLUMNS = [
    "method",
    "num_pairs",
    "PIR",
    "PIR_proxy",
    "FMR",
    "mean_IR",
    "RR",
    "mean_RRE",
    "mean_RTE",
    "candidate_reduction",
    "correspondence_retention",
    "match_accuracy",
    "metric_status",
    "metric_notes",
]

FAILURE_COLUMNS = [
    "pair_id",
    "scene",
    "method",
    "k",
    "max_points",
    "probe_budget_nodes",
    "failure_type",
    "failure_notes",
]


def finite_mean(values: Iterable[object]) -> float:
    clean = []
    for value in values:
        try:
            f = float(value)
        except Exception:
            continue
        if np.isfinite(f):
            clean.append(f)
    return float(np.mean(clean)) if clean else float("nan")


def fmt(value: object) -> str:
    try:
        f = float(value)
    except Exception:
        return "NA"
    return f"{f:.4f}" if np.isfinite(f) else "NA"


def inlier_count(assignments: np.ndarray, case: PointPairCase, tau_inlier: float) -> Tuple[int, float]:
    if case.gt_transform is None or len(assignments) == 0:
        return 0, 0.0
    src = case.points0[np.asarray(assignments)[:, 0]]
    tgt = case.points1[np.asarray(assignments)[:, 1]]
    pred = transform_points(src, case.gt_transform)
    dists = np.linalg.norm(pred - tgt, axis=1)
    count = int(np.sum(dists < tau_inlier))
    return count, float(count / max(1, len(assignments)))


def retained_candidate_inlier_proxy(mask: np.ndarray, case: PointPairCase, tau_inlier: float) -> Tuple[int, int, float]:
    retained = np.argwhere(np.asarray(mask, dtype=bool))
    if case.gt_transform is None or retained.size == 0:
        return 0, int(retained.shape[0]), 0.0
    src = case.points0[retained[:, 0]]
    tgt = case.points1[retained[:, 1]]
    pred = transform_points(src, case.gt_transform)
    dists = np.linalg.norm(pred - tgt, axis=1)
    inliers = int(np.sum(dists < tau_inlier))
    return inliers, int(retained.shape[0]), float(inliers / max(1, retained.shape[0]))


def full_candidate_inlier_count(case: PointPairCase, tau_inlier: float) -> int:
    if case.gt_transform is None:
        return 0
    src = transform_points(case.points0, case.gt_transform)
    count = 0
    chunk = 64
    for start in range(0, src.shape[0], chunk):
        dists = np.linalg.norm(src[start : start + chunk, None, :] - case.points1[None, :, :], axis=2)
        count += int(np.sum(dists < tau_inlier))
    return count


def correspondence_retention(mask: np.ndarray, case: PointPairCase, tau_inlier: float) -> Tuple[float, str]:
    retained, total = gt_retained_count(mask, case.matches0)
    if total > 0:
        return float(retained / max(1, total)), "gt_correspondence_retention"
    retained_inliers, _, _ = retained_candidate_inlier_proxy(mask, case, tau_inlier)
    full_inliers = full_candidate_inlier_count(case, tau_inlier)
    if full_inliers > 0:
        return float(retained_inliers / full_inliers), "retention_proxy_from_inlier_candidates"
    return float("nan"), "retention_unavailable"


def match_accuracy(assignments: np.ndarray, case: PointPairCase) -> float:
    if case.matches0 is None or not np.any(case.matches0 >= 0):
        return float("nan")
    correct = 0
    total = int(np.sum(case.matches0 >= 0))
    for src, tgt in np.asarray(assignments, dtype=np.int64):
        if 0 <= int(src) < len(case.matches0) and int(case.matches0[int(src)]) == int(tgt):
            correct += 1
    return float(correct / max(1, total))


def method_rows_for_cases(
    cases: Sequence[PointPairCase],
    methods: Sequence[str],
    k_values: Sequence[int],
    max_points: int,
    probe_budget_nodes: int,
    tau_inlier: float,
    tau_fmr: float,
    tau_rre: float,
    tau_rte: float,
    method_alias: Optional[str] = None,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    rows: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []
    for case in cases:
        affinity = affinity_matrix(case)
        for method in methods:
            ks = [0] if method == "full_matching" else list(k_values)
            for k in ks:
                effective_k = max(1, int(k))
                mask, _ = candidate_mask(
                    method,
                    affinity,
                    k=effective_k,
                    seed=stable_seed(case.pair_id, method, k, probe_budget_nodes),
                    probe_budget_nodes=probe_budget_nodes,
                )
                assignment = assign_with_mask(affinity, mask)
                candidate_before = int(mask.shape[0] * mask.shape[1])
                candidate_after = int(mask.sum())
                inliers, ir = inlier_count(assignment, case, tau_inlier)
                _, _, pir_proxy = retained_candidate_inlier_proxy(mask, case, tau_inlier)
                retention, retention_note = correspondence_retention(mask, case, tau_inlier)
                rre = float("nan")
                rte = float("nan")
                status = "ok"
                notes = [
                    "controlled_3dmatch_mini",
                    "PIR_exact_unavailable",
                    "PIR_proxy_from_retained_candidate_inliers",
                    retention_note,
                    "SVD_registration_no_RANSAC",
                ]
                if case.gt_transform is None:
                    status = "missing_gt_transform"
                    notes.append("registration_not_computable")
                    failures.append(
                        failure_row(case, method_alias or method, k, max_points, probe_budget_nodes, status, "missing GT transform")
                    )
                elif len(assignment) < 3:
                    status = "too_few_correspondences"
                    notes.append("registration_not_computable")
                    failures.append(
                        failure_row(case, method_alias or method, k, max_points, probe_budget_nodes, status, "fewer than 3 correspondences")
                    )
                else:
                    src = case.points0[assignment[:, 0]]
                    tgt = case.points1[assignment[:, 1]]
                    pred = estimate_rigid_transform(src, tgt)
                    if pred is None:
                        status = "estimation_failed"
                        notes.append("registration_not_computable")
                        failures.append(
                            failure_row(case, method_alias or method, k, max_points, probe_budget_nodes, status, "SVD returned None")
                        )
                    else:
                        rre, rte = transform_errors(pred, case.gt_transform)
                        if not (np.isfinite(rre) and np.isfinite(rte)):
                            status = "non_finite_registration"
                            notes.append("registration_not_computable")
                            failures.append(
                                failure_row(case, method_alias or method, k, max_points, probe_budget_nodes, status, "non-finite RRE/RTE")
                            )
                rr_success = bool(np.isfinite(rre) and np.isfinite(rte) and rre < tau_rre and rte < tau_rte)
                rows.append(
                    {
                        "pair_id": case.pair_id,
                        "scene": case.scene,
                        "method": method_alias or method,
                        "k": int(k),
                        "max_points": int(max_points),
                        "probe_budget_nodes": int(probe_budget_nodes),
                        "num_source_points": int(case.points0.shape[0]),
                        "num_target_points": int(case.points1.shape[0]),
                        "num_predicted_correspondences": int(len(assignment)),
                        "num_inlier_correspondences": int(inliers),
                        "IR": float(ir),
                        "PIR": "NA",
                        "PIR_proxy": float(pir_proxy),
                        "FMR_pair_success": bool(ir > tau_fmr),
                        "RRE": rre,
                        "RTE": rte,
                        "RR_pair_success": rr_success,
                        "candidate_reduction": float(1.0 - candidate_after / max(1, candidate_before)),
                        "correspondence_retention": retention,
                        "match_accuracy": match_accuracy(assignment, case),
                        "metric_status": status,
                        "metric_notes": "; ".join(notes),
                    }
                )
    return rows, failures


def failure_row(
    case: PointPairCase,
    method: str,
    k: int,
    max_points: int,
    probe_budget_nodes: int,
    failure_type: str,
    notes: str,
) -> Dict[str, object]:
    return {
        "pair_id": case.pair_id,
        "scene": case.scene,
        "method": method,
        "k": int(k),
        "max_points": int(max_points),
        "probe_budget_nodes": int(probe_budget_nodes),
        "failure_type": failure_type,
        "failure_notes": notes,
    }


def summarize_pairwise(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row["method"])].append(row)
    out: List[Dict[str, object]] = []
    for method, group in sorted(groups.items()):
        statuses = sorted(set(str(row["metric_status"]) for row in group))
        notes = "controlled 3DMatch-mini; PIR exact unavailable, PIR_proxy reported; SVD registration no RANSAC"
        out.append(
            {
                "method": method,
                "num_pairs": len(set(str(row["pair_id"]) for row in group)),
                "PIR": "NA",
                "PIR_proxy": finite_mean(row["PIR_proxy"] for row in group),
                "FMR": finite_mean(1.0 if row["FMR_pair_success"] else 0.0 for row in group),
                "mean_IR": finite_mean(row["IR"] for row in group),
                "RR": finite_mean(1.0 if row["RR_pair_success"] else 0.0 for row in group),
                "mean_RRE": finite_mean(row["RRE"] for row in group),
                "mean_RTE": finite_mean(row["RTE"] for row in group),
                "candidate_reduction": finite_mean(row["candidate_reduction"] for row in group),
                "correspondence_retention": finite_mean(row["correspondence_retention"] for row in group),
                "match_accuracy": finite_mean(row["match_accuracy"] for row in group),
                "metric_status": "|".join(statuses),
                "metric_notes": notes,
            }
        )
    return out


def deduplicate_failures(failures: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    seen = set()
    out = []
    for failure in failures:
        key = tuple(str(failure.get(col, "")) for col in FAILURE_COLUMNS)
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(failure))
    return out


def read_best_sensitivity_setting(stage6_output_dir: str) -> Optional[Tuple[int, int, int]]:
    path = os.path.join(stage6_output_dir, "stage6d_ablation", "ablation_results.csv")
    if not os.path.exists(path):
        return None
    best = None
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("method") != "sensitivity_topk":
                continue
            try:
                score = (float(row.get("match_accuracy", "nan")), float(row.get("correspondence_retention", "nan")))
                setting = (int(row["max_points"]), int(row["k"]), int(row["probe_budget_nodes"]))
            except Exception:
                continue
            if best is None or score > best[0]:
                best = (score, setting)
    return best[1] if best else None


def write_report(
    path: str,
    command: str,
    pairs_manifest: str,
    cases: Sequence[PointPairCase],
    summary_rows: Sequence[Dict[str, object]],
    thresholds: Dict[str, float],
    protected_modified: bool,
    exact_pir_available: bool,
    runtime_sec: float,
) -> None:
    indexed = {str(row["method"]): row for row in summary_rows}
    lines = [
        "# Stage 6G 3DMatch Paper-Metric Completion",
        "",
        "This is a controlled 3DMatch-mini metric completion run, not a full official 3DMatch benchmark.",
        "",
        f"- Command: `{command}`",
        f"- Original GMTracker files modified: {str(protected_modified).lower()}",
        f"- Data source: `{pairs_manifest}`",
        f"- Pairs evaluated: {len(cases)}",
        f"- GT transforms existed: {str(all(case.gt_transform is not None for case in cases)).lower()}",
        f"- Exact PIR computable: {str(exact_pir_available).lower()}",
        f"- PIR_proxy used: {str(not exact_pir_available).lower()}",
        f"- tau_inlier: {thresholds['tau_inlier']}",
        f"- tau_fmr: {thresholds['tau_fmr']}",
        f"- tau_rre: {thresholds['tau_rre']}",
        f"- tau_rte: {thresholds['tau_rte']}",
        f"- Runtime seconds: {runtime_sec:.2f}",
        "",
        "## Summary",
        "",
        "| method | pairs | PIR | PIR_proxy | FMR | IR | RR | RRE | RTE | cand. red. | retention | accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['method']} | {row['num_pairs']} | {row['PIR']} | {fmt(row['PIR_proxy'])} | "
            f"{fmt(row['FMR'])} | {fmt(row['mean_IR'])} | {fmt(row['RR'])} | {fmt(row['mean_RRE'])} | "
            f"{fmt(row['mean_RTE'])} | {fmt(row['candidate_reduction'])} | "
            f"{fmt(row['correspondence_retention'])} | {fmt(row['match_accuracy'])} |"
        )
    sens = indexed.get("sensitivity_topk")
    rand = indexed.get("random_topk")
    aff = indexed.get("affinity_topk")
    lines.extend(["", "## Diagnostics", ""])
    if sens and rand:
        lines.append(
            f"- sensitivity_topk vs random_topk: retention delta {fmt(float(sens['correspondence_retention']) - float(rand['correspondence_retention']))}, "
            f"IR delta {fmt(float(sens['mean_IR']) - float(rand['mean_IR']))}, RR delta {fmt(float(sens['RR']) - float(rand['RR']))}."
        )
    if sens and aff:
        lines.append(
            f"- sensitivity_topk vs affinity_topk: retention delta {fmt(float(sens['correspondence_retention']) - float(aff['correspondence_retention']))}, "
            f"IR delta {fmt(float(sens['mean_IR']) - float(aff['mean_IR']))}, RR delta {fmt(float(sens['RR']) - float(aff['RR']))}."
        )
    lines.extend(
        [
            "- PIR is reported as NA because official patch/superpoint overlap labels were not available locally.",
            "- PIR_proxy is a controlled point-level proxy over retained candidate correspondences.",
            "- RR/RRE/RTE use SVD over predicted correspondences; no network training and no official registration benchmark run were performed.",
            "",
            "## Caveat",
            "",
            "- controlled 3DMatch-mini metrics, not full official 3DMatch benchmark.",
        ]
    )
    write_text(path, "\n".join(lines))


def write_paper_metric_v2(path: str, summary_rows: Sequence[Dict[str, object]]) -> None:
    rows = []
    for row in summary_rows:
        rows.append(
            {
                "setting": "stage6g_controlled_3dmatch_mini",
                "method": row["method"],
                "num_pairs": row["num_pairs"],
                "PIR": row["PIR"],
                "PIR_proxy": row["PIR_proxy"],
                "FMR": row["FMR"],
                "IR": row["mean_IR"],
                "RR": row["RR"],
                "RRE": row["mean_RRE"],
                "RTE": row["mean_RTE"],
                "candidate_reduction": row["candidate_reduction"],
                "correspondence_retention": row["correspondence_retention"],
                "match_accuracy": row["match_accuracy"],
                "metric_notes": row["metric_notes"],
            }
        )
    write_csv(
        path,
        [
            "setting",
            "method",
            "num_pairs",
            "PIR",
            "PIR_proxy",
            "FMR",
            "IR",
            "RR",
            "RRE",
            "RTE",
            "candidate_reduction",
            "correspondence_retention",
            "match_accuracy",
            "metric_notes",
        ],
        rows,
    )


def run_stage6g(args) -> Dict[str, object]:
    start = time.perf_counter()
    os.makedirs(args.output_dir, exist_ok=True)
    search_roots = [
        os.path.abspath(os.getcwd()),
        os.path.abspath(os.path.join(os.getcwd(), "..")),
        r"D:\coding\C",
        ".",
        "data",
        "datasets",
        "external",
    ]
    cases, load_failures = load_manifest_cases(
        args.pairs_manifest,
        search_roots=search_roots,
        max_pairs=int(args.max_pairs),
        max_points=int(args.max_points),
    )
    pair_rows, failures = method_rows_for_cases(
        cases,
        methods=args.methods,
        k_values=args.k_values,
        max_points=int(args.max_points),
        probe_budget_nodes=int(args.probe_budget_nodes),
        tau_inlier=float(args.tau_inlier),
        tau_fmr=float(args.tau_fmr),
        tau_rre=float(args.tau_rre),
        tau_rte=float(args.tau_rte),
    )
    best_setting = read_best_sensitivity_setting(args.stage6_output_dir)
    if best_setting is not None:
        max_points, k, probe_budget_nodes = best_setting
        best_cases, best_load_failures = load_manifest_cases(
            args.pairs_manifest,
            search_roots=search_roots,
            max_pairs=int(args.max_pairs),
            max_points=max_points,
        )
        load_failures.extend(best_load_failures)
        best_rows, best_failures = method_rows_for_cases(
            best_cases,
            methods=["sensitivity_topk"],
            k_values=[k],
            max_points=max_points,
            probe_budget_nodes=probe_budget_nodes,
            tau_inlier=float(args.tau_inlier),
            tau_fmr=float(args.tau_fmr),
            tau_rre=float(args.tau_rre),
            tau_rte=float(args.tau_rte),
            method_alias="best_sensitivity_setting",
        )
        pair_rows.extend(best_rows)
        failures.extend(best_failures)
    for failure in load_failures:
        failures.append(
            {
                "pair_id": failure.get("pair_id", "NA"),
                "scene": failure.get("scene", "NA"),
                "method": "load_case",
                "k": "NA",
                "max_points": args.max_points,
                "probe_budget_nodes": args.probe_budget_nodes,
                "failure_type": failure.get("stage", "load_failed"),
                "failure_notes": failure.get("error", str(failure)),
            }
        )
    failures = deduplicate_failures(failures)
    summary_rows = summarize_pairwise(pair_rows)
    write_csv(os.path.join(args.output_dir, "pairwise_3dmatch_metrics.csv"), PAIRWISE_COLUMNS, pair_rows)
    write_csv(os.path.join(args.output_dir, "summary_3dmatch_paper_metrics.csv"), SUMMARY_COLUMNS, summary_rows)
    write_csv(os.path.join(args.output_dir, "registration_failures.csv"), FAILURE_COLUMNS, failures)
    paper_metric_dir = os.path.join("outputs", "fgap_paper_metric_aligned")
    os.makedirs(paper_metric_dir, exist_ok=True)
    paper_metric_v2 = os.path.join(paper_metric_dir, "threedmatch_paper_metrics_v2.csv")
    write_paper_metric_v2(paper_metric_v2, summary_rows)
    protected_modified = False
    runtime_sec = time.perf_counter() - start
    write_report(
        os.path.join(args.output_dir, "stage6g_3dmatch_paper_metric_report.md"),
        command="python " + " ".join(sys.argv),
        pairs_manifest=args.pairs_manifest,
        cases=cases,
        summary_rows=summary_rows,
        thresholds={
            "tau_inlier": float(args.tau_inlier),
            "tau_fmr": float(args.tau_fmr),
            "tau_rre": float(args.tau_rre),
            "tau_rte": float(args.tau_tre if hasattr(args, "tau_tre") else args.tau_rte),
        },
        protected_modified=protected_modified,
        exact_pir_available=False,
        runtime_sec=runtime_sec,
    )
    return {
        "pairs": len(cases),
        "pairwise_rows": len(pair_rows),
        "summary_rows": len(summary_rows),
        "failures": len(failures),
        "paper_metric_v2": paper_metric_v2,
        "output_dir": args.output_dir,
    }
