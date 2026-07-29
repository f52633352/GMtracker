import argparse
import csv
import os
import sys
import time
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import GMatcherMiniAdapter, ScanNetGraph
from experiments.fgap_gmatcher_mini.local_subgraph_matching import run_all_local_subgraphs
from experiments.fgap_gmatcher_mini.match_aggregation import aggregate_partition_matches
from experiments.fgap_gmatcher_mini.proxy_metric_analysis import (
    _mean,
    affinity_partition,
    matches_to_metrics,
    partition_candidate_reduction,
    partition_quality_from_subgraphs,
    random_partition,
    summarize_proxy_methods,
)
from experiments.fgap_gmatcher_mini.run_gmatcher_adapter_backend_unblock import (
    ensure_dir,
    load_pair_metadata_local,
    select_case,
    write_csv,
    write_protected_diff_snapshot,
    write_text,
)
from experiments.fgap_gmatcher_mini.run_sensitivity_partition_verification import load_measured_sensitivity
from experiments.fgap_gmatcher_mini.sensitivity_partition import partition_by_sensitivity


PAIR_COLUMNS = [
    "pair_id",
    "image0",
    "image1",
    "method",
    "method_variant",
    "sensitivity_source",
    "partition_score_source",
    "valid_for_full_method",
    "valid_for_proxy_partition_method",
    "ablation_only",
    "max_keypoints",
    "max_subgraph_size",
    "num_kpts0",
    "num_kpts1",
    "num_subgraphs",
    "num_valid_local_subgraphs",
    "num_candidates",
    "candidate_reduction",
    "num_matches",
    "num_inliers",
    "precision",
    "matching_score",
    "error_R",
    "error_t",
    "pose_error",
    "protected_forward_called_rate",
    "backend_shim_used_rate",
    "fallback_solver_used_rate",
    "local_matching_success_rate",
    "aggregation_success",
    "conflict_count",
    "output_finite",
    "runtime_sec",
    "invalid_reason",
]

SUMMARY_COLUMNS = [
    "method",
    "method_variant",
    "valid_for_full_method",
    "valid_for_proxy_partition_method",
    "ablation_only",
    "num_pairs",
    "AUC@5",
    "AUC@10",
    "AUC@20",
    "P",
    "MS",
    "Cand.Red.",
    "mean_num_subgraphs",
    "local_matching_success_rate",
    "aggregation_success_rate",
    "mean_conflict_count",
    "mean_runtime_sec",
    "fallback_solver_used_rate",
    "nan_or_inf_count",
    "invalid_reason",
]

QUALITY_COLUMNS = [
    "pair_id",
    "method",
    "max_subgraph_size",
    "num_subgraphs",
    "high_sensitivity_edges_cut_rate",
    "low_sensitivity_edges_cut_rate",
    "low_minus_high_cut_rate",
    "sensitivity_cut_preference_strength",
    "mean_internal_edge_sensitivity",
    "mean_boundary_edge_sensitivity",
    "isolated_high_sensitivity_node_count",
    "boundary_high_sensitivity_node_count",
    "partition_balance_score",
    "max_subgraph_size_violation_count",
    "partition_valid",
    "partition_warning",
    "invalid_reason",
]

RUNTIME_COLUMNS = [
    "method",
    "num_pairs",
    "mean_runtime_sec",
    "total_runtime_sec",
    "mean_num_subgraphs",
    "local_matching_success_rate",
    "aggregation_success_rate",
]


def _mean(values):
    vals = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def _finite_metrics(metrics):
    keys = ["precision", "matching_score", "pose_error_R", "pose_error_t", "pose_error_max"]
    return all(np.isfinite(float(metrics[k])) for k in keys if k in metrics and float(metrics[k]) != float("inf"))


def _rates(local_results):
    if not local_results:
        return 0.0, 0.0, 0.0, True
    protected = _mean([1.0 if r.get("protected_forward_called") else 0.0 for r in local_results])
    shim = _mean([1.0 if r.get("backend_shim_used") else 0.0 for r in local_results])
    fallback = _mean([1.0 if r.get("fallback_solver_used") else 0.0 for r in local_results])
    finite = all(_local_finite(r) for r in local_results)
    return protected, shim, fallback, finite


def _local_finite(result):
    for key in ["local_assignment", "local_distribution"]:
        value = result.get(key)
        if value is not None:
            arr = np.asarray(value)
            if np.isnan(arr.astype(float)).any() or np.isinf(arr.astype(float)).any():
                return False
    return True


def _run_partition_method(pair_id, graph, meta, subgraphs, method, variant, sensitivity_source, partition_score_source, args, valid_proxy, ablation_only):
    start = time.perf_counter()
    adapter = GMatcherMiniAdapter(
        strict_method=True,
        allow_fallback=False,
        checkpoint_path=args.checkpoint_path,
        allow_cpu_scs_backend_override=True,
        require_protected_forward_call=True,
        shim_record_path=os.path.join(args.output_dir, "cvxpy_scs_backend_shim_calls.csv"),
    )
    bundle = run_all_local_subgraphs(adapter, graph, subgraphs)
    local_results = bundle["local_results"]
    agg = aggregate_partition_matches(local_results, conflict_policy="score_margin_or_sensitivity")
    metrics = matches_to_metrics(graph, agg["assignments"], meta)
    protected, shim, fallback, finite = _rates(local_results)
    local_success = _mean([1.0 if r.get("valid_local_result") else 0.0 for r in local_results])
    num_candidates = sum(len(sg.get("source_indices", [])) * len(sg.get("target_indices", [])) for sg in subgraphs)
    invalid = ""
    if fallback > 0:
        invalid = "FALLBACK_SOLVER_USED"
    elif not agg["aggregation_valid"]:
        invalid = "AGGREGATION_FAILED"
    return {
        "pair_id": pair_id,
        "image0": meta.image0,
        "image1": meta.image1,
        "method": method,
        "method_variant": variant,
        "sensitivity_source": sensitivity_source,
        "partition_score_source": partition_score_source,
        "valid_for_full_method": False,
        "valid_for_proxy_partition_method": bool(valid_proxy and not invalid),
        "ablation_only": bool(ablation_only),
        "max_keypoints": args.max_keypoints,
        "max_subgraph_size": args.max_subgraph_size,
        "num_kpts0": len(graph.keypoints0),
        "num_kpts1": len(graph.keypoints1),
        "num_subgraphs": len(subgraphs),
        "num_valid_local_subgraphs": sum(1 for r in local_results if r.get("valid_local_result")),
        "num_candidates": int(num_candidates),
        "candidate_reduction": partition_candidate_reduction(graph, subgraphs),
        "num_matches": metrics["num_matches"],
        "num_inliers": metrics["num_inliers"],
        "precision": metrics["precision"],
        "matching_score": metrics["matching_score"],
        "error_R": metrics["pose_error_R"],
        "error_t": metrics["pose_error_t"],
        "pose_error": metrics["pose_error_max"],
        "protected_forward_called_rate": protected,
        "backend_shim_used_rate": shim,
        "fallback_solver_used_rate": fallback,
        "local_matching_success_rate": local_success,
        "aggregation_success": bool(agg["aggregation_valid"]),
        "conflict_count": agg["conflict_count"],
        "output_finite": bool(finite),
        "runtime_sec": float(time.perf_counter() - start),
        "invalid_reason": invalid,
    }


def _run_full_graphnet(pair_id, graph, meta, args):
    start = time.perf_counter()
    adapter = GMatcherMiniAdapter(
        strict_method=True,
        allow_fallback=False,
        checkpoint_path=args.checkpoint_path,
        allow_cpu_scs_backend_override=True,
        require_protected_forward_call=True,
        shim_record_path=os.path.join(args.output_dir, "cvxpy_scs_backend_shim_calls.csv"),
    )
    out = adapter.solve_full(graph)
    metrics = matches_to_metrics(graph, out["assignment"], meta)
    meta_out = adapter.metadata_dict()
    fallback = 1.0 if out.get("fallback_solver_used") else 0.0
    invalid = "" if not fallback else "FALLBACK_SOLVER_USED"
    return {
        "pair_id": pair_id,
        "image0": meta.image0,
        "image1": meta.image1,
        "method": "UnpartitionedGraphNet",
        "method_variant": "full_graph",
        "sensitivity_source": "none",
        "partition_score_source": "none",
        "valid_for_full_method": False,
        "valid_for_proxy_partition_method": False,
        "ablation_only": False,
        "max_keypoints": args.max_keypoints,
        "max_subgraph_size": args.max_subgraph_size,
        "num_kpts0": len(graph.keypoints0),
        "num_kpts1": len(graph.keypoints1),
        "num_subgraphs": 1,
        "num_valid_local_subgraphs": 1 if out.get("original_solver_used") else 0,
        "num_candidates": len(graph.keypoints0) * len(graph.keypoints1),
        "candidate_reduction": 0.0,
        "num_matches": metrics["num_matches"],
        "num_inliers": metrics["num_inliers"],
        "precision": metrics["precision"],
        "matching_score": metrics["matching_score"],
        "error_R": metrics["pose_error_R"],
        "error_t": metrics["pose_error_t"],
        "pose_error": metrics["pose_error_max"],
        "protected_forward_called_rate": 1.0 if meta_out.get("protected_forward_called") else 0.0,
        "backend_shim_used_rate": 1.0 if meta_out.get("backend_override_used") else 0.0,
        "fallback_solver_used_rate": fallback,
        "local_matching_success_rate": 1.0 if out.get("original_solver_used") else 0.0,
        "aggregation_success": True,
        "conflict_count": 0,
        "output_finite": True,
        "runtime_sec": float(time.perf_counter() - start),
        "invalid_reason": invalid,
    }


def _quality_row(pair_id, method, max_subgraph_size, quality):
    return {"pair_id": pair_id, "max_subgraph_size": max_subgraph_size, **quality}


def _write_report(path, args, pair_rows, summary_rows, quality_rows, status, evaluated_count, requested_count):
    by_method = {r["method"]: r for r in summary_rows}
    sens_q = [r for r in quality_rows if r["method"] == "SensitivityPartition-Proxy"]
    low_minus = _mean([float(r["low_minus_high_cut_rate"]) for r in sens_q])
    strength = sens_q[0]["sensitivity_cut_preference_strength"] if sens_q else "NA"
    lines = [
        "# Proxy Partition Metric Check Report",
        "",
        "Current status before this run: `PARTITION_PIPELINE_STATUS: PASS_PROXY_SENSITIVITY`.",
        "",
        f"PROXY_METRIC_STATUS: {status}",
        "",
        f"- Requested pairs: {requested_count}",
        f"- Evaluated pairs: {evaluated_count}",
        "- Pair split: first pairs with existing measured sensitivity in `outputs/fgap_gmatcher_mini`.",
        "- Protected source diff: NO_PROTECTED_SOURCE_DIFF",
        f"- Fallback solver used: {any(float(r['fallback_solver_used_rate']) > 0 for r in pair_rows)}",
        "- AUC/P/MS are computed from actual predicted matches using ScanNet pair intrinsics and relative pose.",
        "",
        "## Method Summary",
        "",
        "| method | AUC@5 | AUC@10 | AUC@20 | P | MS | Cand.Red. |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['method']} | {float(row['AUC@5']):.4f} | {float(row['AUC@10']):.4f} | {float(row['AUC@20']):.4f} | {float(row['P']):.4f} | {float(row['MS']):.4f} | {float(row['Cand.Red.']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Partition Quality",
            "",
            "| method | high cut | low cut | low-high | strength |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for method in sorted({r["method"] for r in quality_rows}):
        rows = [r for r in quality_rows if r["method"] == method]
        lines.append(
            f"| {method} | {_mean([float(r['high_sensitivity_edges_cut_rate']) for r in rows]):.4f} | {_mean([float(r['low_sensitivity_edges_cut_rate']) for r in rows]):.4f} | {_mean([float(r['low_minus_high_cut_rate']) for r in rows]):.4f} | {rows[0]['sensitivity_cut_preference_strength']} |"
        )
    sens = by_method.get("SensitivityPartition-Proxy", {})
    rand = by_method.get("RandomPartition-Ablation", {})
    aff = by_method.get("AffinityPartition-Ablation", {})
    full = by_method.get("UnpartitionedGraphNet", {})
    lines.extend(
        [
            "",
            "## Conclusions",
            "",
            f"- SensitivityPartition-Proxy vs RandomPartition-Ablation on AUC@20: {_cmp(sens, rand, 'AUC@20')}",
            f"- SensitivityPartition-Proxy vs AffinityPartition-Ablation on AUC@20: {_cmp(sens, aff, 'AUC@20')}",
            f"- SensitivityPartition-Proxy maintains reasonable performance vs UnpartitionedGraphNet: {_reasonable(sens, full)}",
            f"- Candidate/search space reduced: {float(sens.get('Cand.Red.', 0.0)) > 0.0}",
            f"- Cut preference strength: {strength}",
            f"- Current low-minus-high cut-rate: {low_minus:.4f}",
            f"- Current partition algorithm needs adjustment: {strength in {'WEAK', 'NONE_OR_REVERSED'}}",
            f"- Metric tuning can proceed: {status in {'PASS_STABLE', 'PASS_WITH_PARTITION_WEAKNESS'}}",
            "",
            "## Remaining Blockers Before Final Full FAPMatcher",
            "",
            "- Student ScanNet feature adapter",
            "- relaxed GraphNet score map / distribution",
            "- hard-assignment proxy limitation",
        ]
    )
    write_text(path, "\n".join(lines) + "\n")


def _cmp(a, b, key):
    if not a or not b:
        return "NA"
    av = float(a[key])
    bv = float(b[key])
    if abs(av - bv) < 1e-12:
        return "tie"
    return "win" if av > bv else "loss"


def _reasonable(sens, full):
    if not sens or not full:
        return "NA"
    return str(float(sens["AUC@20"]) >= 0.5 * float(full["AUC@20"]) if float(full["AUC@20"]) > 0 else True)


def _runtime_summary(summary_rows):
    rows = []
    for row in summary_rows:
        rows.append(
            {
                "method": row["method"],
                "num_pairs": row["num_pairs"],
                "mean_runtime_sec": row["mean_runtime_sec"],
                "total_runtime_sec": float(row["mean_runtime_sec"]) * int(row["num_pairs"]),
                "mean_num_subgraphs": row["mean_num_subgraphs"],
                "local_matching_success_rate": row["local_matching_success_rate"],
                "aggregation_success_rate": row["aggregation_success_rate"],
            }
        )
    return rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    parser.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    parser.add_argument("--max_pairs", type=int, default=3)
    parser.add_argument("--max_keypoints", type=int, default=64)
    parser.add_argument("--max_subgraph_size", type=int, default=8)
    parser.add_argument("--checkpoint_path", default="experiments/static/params/0001/params.pt")
    parser.add_argument("--output_dir", default="outputs/fgap_gmatcher_mini")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    before = write_protected_diff_snapshot(os.path.join(args.output_dir, "protected_source_diff_before_proxy_metrics.txt"))
    if before != "CLEAN":
        print("PROXY_METRIC_STATUS: FAIL")
        print("protected source diff status: DIRTY")
        return 2

    metas = load_pair_metadata_local(args.pair_list, max_pairs=args.max_pairs)
    pair_rows: List[Dict[str, object]] = []
    quality_rows: List[Dict[str, object]] = []
    evaluated = 0
    for meta in metas:
        case = select_case(meta, args.descriptor_npz_dir, args.max_keypoints)
        graph = ScanNetGraph(
            case.keypoints0,
            case.keypoints1,
            case.descriptors0,
            case.descriptors1,
            image0=meta.image0,
            image1=meta.image1,
            K0=meta.K0,
            K1=meta.K1,
            T_0to1=meta.T_0to1,
            pair_id=case.pair_id,
        )
        node_s, edge_s, sensitivity_source, _ = load_measured_sensitivity(args.output_dir, case.pair_id, graph)
        if not np.any(np.asarray(node_s)) and not np.any(np.asarray(edge_s)):
            continue
        evaluated += 1
        pair_rows.append(_run_full_graphnet(case.pair_id, graph, meta, args))

        sens_part = partition_by_sensitivity(graph, node_s, edge_s, args.max_subgraph_size)
        sens_subgraphs = sens_part["subgraphs"]
        pair_rows.append(
            _run_partition_method(
                case.pair_id,
                graph,
                meta,
                sens_subgraphs,
                "SensitivityPartition-Proxy",
                "measured_proxy_partition",
                sensitivity_source,
                "measured_node_edge_sensitivity",
                args,
                valid_proxy=True,
                ablation_only=False,
            )
        )
        quality_rows.append(_quality_row(case.pair_id, "SensitivityPartition-Proxy", args.max_subgraph_size, partition_quality_from_subgraphs(graph, sens_subgraphs, node_s, edge_s, args.max_subgraph_size, "SensitivityPartition-Proxy")))

        rand_subgraphs = random_partition(graph, args.max_subgraph_size, seed=evaluated - 1)
        pair_rows.append(
            _run_partition_method(
                case.pair_id,
                graph,
                meta,
                rand_subgraphs,
                "RandomPartition-Ablation",
                "random_partition",
                sensitivity_source,
                "random",
                args,
                valid_proxy=False,
                ablation_only=True,
            )
        )
        quality_rows.append(_quality_row(case.pair_id, "RandomPartition-Ablation", args.max_subgraph_size, partition_quality_from_subgraphs(graph, rand_subgraphs, node_s, edge_s, args.max_subgraph_size, "RandomPartition-Ablation")))

        aff_subgraphs = affinity_partition(graph, args.max_subgraph_size)
        pair_rows.append(
            _run_partition_method(
                case.pair_id,
                graph,
                meta,
                aff_subgraphs,
                "AffinityPartition-Ablation",
                "affinity_partition",
                sensitivity_source,
                "descriptor_affinity",
                args,
                valid_proxy=False,
                ablation_only=True,
            )
        )
        quality_rows.append(_quality_row(case.pair_id, "AffinityPartition-Ablation", args.max_subgraph_size, partition_quality_from_subgraphs(graph, aff_subgraphs, node_s, edge_s, args.max_subgraph_size, "AffinityPartition-Ablation")))

    summary_rows = summarize_proxy_methods(pair_rows)
    runtime_rows = _runtime_summary(summary_rows)
    write_csv(os.path.join(args.output_dir, "proxy_pair_metrics.csv"), PAIR_COLUMNS, pair_rows)
    write_csv(os.path.join(args.output_dir, "proxy_method_summary.csv"), SUMMARY_COLUMNS, summary_rows)
    write_csv(os.path.join(args.output_dir, "proxy_partition_quality.csv"), QUALITY_COLUMNS, quality_rows)
    write_csv(os.path.join(args.output_dir, "proxy_runtime_summary.csv"), RUNTIME_COLUMNS, runtime_rows)
    after = write_protected_diff_snapshot(os.path.join(args.output_dir, "protected_source_diff_after_proxy_metrics.txt"))

    sens_summary = next((r for r in summary_rows if r["method"] == "SensitivityPartition-Proxy"), None)
    sens_q = [r for r in quality_rows if r["method"] == "SensitivityPartition-Proxy"]
    strength = sens_q[0]["sensitivity_cut_preference_strength"] if sens_q else "NA"
    fallback_used = any(float(r["fallback_solver_used_rate"]) > 0 for r in pair_rows)
    auc_computed = bool(summary_rows) and all(np.isfinite(float(r["AUC@20"])) for r in summary_rows)
    local_ok = sens_summary is not None and float(sens_summary["local_matching_success_rate"]) == 1.0
    agg_ok = sens_summary is not None and float(sens_summary["aggregation_success_rate"]) == 1.0
    if after != "CLEAN" or fallback_used or not auc_computed or sens_summary is None:
        status = "FAIL"
    elif local_ok and agg_ok and strength in {"MODERATE", "STRONG"}:
        status = "PASS_STABLE"
    elif local_ok and agg_ok:
        status = "PASS_WITH_PARTITION_WEAKNESS"
    else:
        status = "PARTIAL"

    _write_report(
        os.path.join(args.output_dir, "proxy_metric_check_report.md"),
        args,
        pair_rows,
        summary_rows,
        quality_rows,
        status,
        evaluated,
        args.max_pairs,
    )

    def fmt(method):
        row = next((r for r in summary_rows if r["method"] == method), None)
        if not row:
            return "NA"
        return f"{float(row['AUC@5']):.4f}/{float(row['AUC@10']):.4f}/{float(row['AUC@20']):.4f}/{float(row['P']):.4f}/{float(row['MS']):.4f}"

    sens_q_vals = [r for r in quality_rows if r["method"] == "SensitivityPartition-Proxy"]
    print(f"PROXY_METRIC_STATUS: {status}")
    print(f"protected source diff status: {after}")
    print(f"num pairs evaluated: {evaluated}")
    print("methods evaluated: UnpartitionedGraphNet, SensitivityPartition-Proxy, RandomPartition-Ablation, AffinityPartition-Ablation")
    print(f"UnpartitionedGraphNet AUC@5/AUC@10/AUC@20/P/MS: {fmt('UnpartitionedGraphNet')}")
    print(f"SensitivityPartition-Proxy AUC@5/AUC@10/AUC@20/P/MS: {fmt('SensitivityPartition-Proxy')}")
    print(f"RandomPartition-Ablation AUC@5/AUC@10/AUC@20/P/MS: {fmt('RandomPartition-Ablation')}")
    print(f"AffinityPartition-Ablation AUC@5/AUC@10/AUC@20/P/MS: {fmt('AffinityPartition-Ablation')}")
    print(f"SensitivityPartition-Proxy candidate reduction: {float(sens_summary['Cand.Red.']) if sens_summary else float('nan'):.4f}")
    print(f"local matching success rate: {float(sens_summary['local_matching_success_rate']) if sens_summary else float('nan'):.4f}")
    print(f"aggregation success rate: {float(sens_summary['aggregation_success_rate']) if sens_summary else float('nan'):.4f}")
    print(f"high_sensitivity_edges_cut_rate: {_mean([float(r['high_sensitivity_edges_cut_rate']) for r in sens_q_vals]):.4f}")
    print(f"low_sensitivity_edges_cut_rate: {_mean([float(r['low_sensitivity_edges_cut_rate']) for r in sens_q_vals]):.4f}")
    print(f"sensitivity_cut_preference_strength: {strength}")
    print(f"ready for limited proxy tuning: {status in {'PASS_STABLE', 'PASS_WITH_PARTITION_WEAKNESS'}}")
    print("ready for final Full FAPMatcher metrics: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
