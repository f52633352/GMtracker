import argparse
import csv
import os
import sys
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import GMatcherMiniAdapter, ScanNetGraph
from experiments.fgap_gmatcher_mini.local_subgraph_matching import run_all_local_subgraphs
from experiments.fgap_gmatcher_mini.match_aggregation import aggregate_partition_matches
from experiments.fgap_gmatcher_mini.run_gmatcher_adapter_backend_unblock import (
    ensure_dir,
    load_pair_metadata_local,
    select_case,
    write_csv,
    write_protected_diff_snapshot,
    write_text,
)
from experiments.fgap_gmatcher_mini.sensitivity_partition import partition_by_sensitivity, verify_partition


PARTITION_COLUMNS = [
    "pair_id",
    "subgraph_id",
    "side",
    "node_indices",
    "num_nodes",
    "internal_edge_indices",
    "boundary_edge_indices",
    "mean_node_sensitivity",
    "max_node_sensitivity",
    "mean_internal_edge_sensitivity",
    "mean_boundary_edge_sensitivity",
    "created_from_seed_node",
    "partition_algorithm",
    "valid_subgraph",
    "invalid_reason",
]

META_COLUMNS = [
    "pair_id",
    "num_nodes0",
    "num_nodes1",
    "num_edges0",
    "num_edges1",
    "num_subgraphs",
    "max_subgraph_size",
    "min_subgraph_size",
    "mean_subgraph_size0",
    "mean_subgraph_size1",
    "max_actual_subgraph_size0",
    "max_actual_subgraph_size1",
    "num_cut_edges0",
    "num_cut_edges1",
    "high_sensitivity_edges_cut_rate",
    "low_sensitivity_edges_cut_rate",
    "mean_internal_edge_sensitivity",
    "mean_boundary_edge_sensitivity",
    "partition_score_source",
    "sensitivity_source",
    "student_status",
    "partition_valid",
    "partition_warning",
    "invalid_reason",
]

LOCAL_COLUMNS = [
    "pair_id",
    "subgraph_id",
    "num_nodes0",
    "num_nodes1",
    "num_edges0",
    "num_edges1",
    "protected_forward_called",
    "backend_shim_used",
    "original_solver_used",
    "fallback_solver_used",
    "local_solve_success",
    "local_assignment_available",
    "local_distribution_source",
    "local_num_matches",
    "local_output_finite",
    "runtime_sec",
    "valid_local_match",
    "invalid_reason",
]

AGG_COLUMNS = [
    "pair_id",
    "num_local_subgraphs",
    "num_valid_local_subgraphs",
    "num_local_matches_total",
    "num_global_matches_after_aggregation",
    "conflict_count",
    "conflict_policy",
    "aggregation_valid",
    "invalid_reason",
]

PAIR_COLUMNS = [
    "pair_id",
    "method",
    "sensitivity_source",
    "partition_score_source",
    "num_subgraphs",
    "num_valid_local_subgraphs",
    "global_assignment_available",
    "num_global_matches",
    "protected_forward_called_rate",
    "backend_shim_used_rate",
    "fallback_solver_used_rate",
    "partition_valid",
    "local_matching_valid",
    "aggregation_valid",
    "output_finite",
    "valid_for_full_method",
    "valid_for_proxy_partition_method",
    "invalid_reason",
]


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _finite_local(result):
    for key in ["local_assignment", "local_distribution", "local_score_map"]:
        value = result.get(key)
        if value is not None:
            arr = np.asarray(value)
            if np.isnan(arr.astype(float)).any() or np.isinf(arr.astype(float)).any():
                return False
    return True


def _mean(vals):
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    return float(np.mean(arr)) if arr.size else float("nan")


def _max(vals):
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    return float(np.max(arr)) if arr.size else float("nan")


def _semi(items):
    return ";".join(str(int(x)) for x in items)


def load_measured_sensitivity(output_dir, pair_id, graph):
    node_rows = [r for r in _read_csv(os.path.join(output_dir, "node_sensitivity.csv")) if r.get("pair_id") == pair_id and r.get("valid_sensitivity") == "True"]
    edge_rows = [r for r in _read_csv(os.path.join(output_dir, "edge_sensitivity.csv")) if r.get("pair_id") == pair_id and r.get("valid_sensitivity") == "True"]
    n0, n1 = len(graph.keypoints0), len(graph.keypoints1)
    e0, e1 = len(graph.edges0), len(graph.edges1)
    node_s = np.zeros((n0 + n1,), dtype=np.float64)
    edge_s = np.zeros((e0 + e1,), dtype=np.float64)
    for row in node_rows:
        idx = int(row["node_id"])
        if row["graph_side"] == "tgt":
            idx += n0
        if 0 <= idx < len(node_s):
            node_s[idx] = float(row["node_sensitivity"])
    for row in edge_rows:
        idx = int(row["edge_id"])
        if row["graph_side"] == "tgt":
            idx += e0
        if 0 <= idx < len(edge_s):
            edge_s[idx] = float(row["edge_sensitivity"])
    source = "hard_assignment_one_hot_proxy"
    student_status = "STUDENT_SCHEMA_MISMATCH"
    summaries = [r for r in _read_csv(os.path.join(output_dir, "sensitivity_summary.csv")) if r.get("pair_id") == pair_id]
    if summaries:
        source = summaries[0].get("distribution_source", source)
        student_status = summaries[0].get("student_status", student_status)
    return node_s, edge_s, source, student_status


def partition_rows(pair_id, graph, partition):
    rows = []
    pg = partition["partition_graph"]
    for sg in partition["subgraphs"]:
        for side, node_key, int_key, bnd_key, ns, es, seed in [
            ("src", "source_indices", "internal_edge_indices0", "boundary_edge_indices0", pg["node_sensitivity0"], pg["edge_sensitivity0"], sg.get("seed0", -1)),
            ("tgt", "target_indices", "internal_edge_indices1", "boundary_edge_indices1", pg["node_sensitivity1"], pg["edge_sensitivity1"], sg.get("seed1", -1)),
        ]:
            nodes = list(map(int, sg.get(node_key, [])))
            ints = list(map(int, sg.get(int_key, [])))
            bnds = list(map(int, sg.get(bnd_key, [])))
            rows.append(
                {
                    "pair_id": pair_id,
                    "subgraph_id": int(sg["subgraph_id"]),
                    "side": side,
                    "node_indices": _semi(nodes),
                    "num_nodes": len(nodes),
                    "internal_edge_indices": _semi(ints),
                    "boundary_edge_indices": _semi(bnds),
                    "mean_node_sensitivity": _mean([ns[i] for i in nodes if i < len(ns)]),
                    "max_node_sensitivity": _max([ns[i] for i in nodes if i < len(ns)]),
                    "mean_internal_edge_sensitivity": _mean([es[i] for i in ints if i < len(es)]),
                    "mean_boundary_edge_sensitivity": _mean([es[i] for i in bnds if i < len(es)]),
                    "created_from_seed_node": int(seed),
                    "partition_algorithm": sg.get("partition_algorithm", ""),
                    "valid_subgraph": len(nodes) > 0,
                    "invalid_reason": "" if len(nodes) > 0 else "EMPTY_SIDE_SUBGRAPH",
                }
            )
    return rows


def local_row(pair_id, graph, sg, result):
    source = list(map(int, sg.get("source_indices", [])))
    target = list(map(int, sg.get("target_indices", [])))
    raw = result.get("raw_output", {})
    dist_source = "hard_assignment_one_hot_proxy" if raw.get("distribution_proxy_used") else "graphnet_score_map"
    finite = _finite_local(result)
    assignment = result.get("local_assignment")
    local_num_matches = 0 if assignment is None else len(assignment)
    return {
        "pair_id": pair_id,
        "subgraph_id": int(sg["subgraph_id"]),
        "num_nodes0": len(source),
        "num_nodes1": len(target),
        "num_edges0": len(sg.get("internal_edge_indices0", [])),
        "num_edges1": len(sg.get("internal_edge_indices1", [])),
        "protected_forward_called": bool(result.get("protected_forward_called")),
        "backend_shim_used": bool(result.get("backend_shim_used")),
        "original_solver_used": bool(result.get("original_solver_used")),
        "fallback_solver_used": bool(result.get("fallback_solver_used")),
        "local_solve_success": bool(result.get("valid_local_result")),
        "local_assignment_available": result.get("local_assignment") is not None,
        "local_distribution_source": dist_source,
        "local_num_matches": local_num_matches,
        "local_output_finite": finite,
        "runtime_sec": float(result.get("runtime_sec", 0.0)),
        "valid_local_match": bool(result.get("valid_local_result")) and finite,
        "invalid_reason": result.get("invalid_reason", ""),
    }


def update_method_fidelity_report(output_dir: str, status: str) -> None:
    path = os.path.join(output_dir, "gmatcher_fapmatcher_method_fidelity_report.md")
    if not os.path.exists(path):
        return
    text = open(path, "r", encoding="utf-8").read()
    if "METHOD FIDELITY STATUS:" in text and status == "PASS_PROXY_SENSITIVITY":
        text = text.replace("METHOD FIDELITY STATUS: PARTIAL", "METHOD FIDELITY STATUS: PARTIAL_WITH_PROXY_PARTITION")
    if "## Sensitivity Partition Update" not in text:
        text += "\n## Sensitivity Partition Update\n\n"
    text += f"- PARTITION_PIPELINE_STATUS: {status}\n"
    text += "- Remaining blockers: Student ScanNet feature adapter not resolved; relaxed GraphNet score map / distribution not available; sensitivity currently uses hard_assignment_one_hot_proxy; full ScanNet metrics not tuned or reported.\n"
    write_text(path, text)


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
    before = write_protected_diff_snapshot(os.path.join(args.output_dir, "protected_source_diff_before_partition.txt"))
    if before != "CLEAN":
        print("PARTITION_PIPELINE_STATUS: FAIL")
        print("protected source diff status: DIRTY")
        return 2

    partition_all = []
    metadata_rows = []
    local_rows = []
    agg_rows = []
    pair_rows = []
    metas = load_pair_metadata_local(args.pair_list, max_pairs=args.max_pairs)
    shim_path = os.path.join(args.output_dir, "cvxpy_scs_backend_shim_calls.csv")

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
        node_s, edge_s, sensitivity_source, student_status = load_measured_sensitivity(args.output_dir, case.pair_id, graph)
        partition = partition_by_sensitivity(graph, node_s, edge_s, max_subgraph_size=args.max_subgraph_size)
        verify = verify_partition(graph, partition["subgraphs"], partition["cut_edges"], node_s, edge_s)
        pmeta = partition["partition_metadata"]
        partition_all.extend(partition_rows(case.pair_id, graph, partition))

        metadata_rows.append(
            {
                "pair_id": case.pair_id,
                "num_nodes0": len(graph.keypoints0),
                "num_nodes1": len(graph.keypoints1),
                "num_edges0": len(graph.edges0),
                "num_edges1": len(graph.edges1),
                "num_subgraphs": pmeta["num_subgraphs"],
                "max_subgraph_size": pmeta["max_subgraph_size"],
                "min_subgraph_size": pmeta["min_subgraph_size"],
                "mean_subgraph_size0": _mean(pmeta["subgraph_sizes0"]),
                "mean_subgraph_size1": _mean(pmeta["subgraph_sizes1"]),
                "max_actual_subgraph_size0": max(pmeta["subgraph_sizes0"] or [0]),
                "max_actual_subgraph_size1": max(pmeta["subgraph_sizes1"] or [0]),
                "num_cut_edges0": pmeta["num_cut_edges0"],
                "num_cut_edges1": pmeta["num_cut_edges1"],
                "high_sensitivity_edges_cut_rate": pmeta["high_sensitivity_edges_cut_rate"],
                "low_sensitivity_edges_cut_rate": pmeta["low_sensitivity_edges_cut_rate"],
                "mean_internal_edge_sensitivity": pmeta["mean_internal_edge_sensitivity"],
                "mean_boundary_edge_sensitivity": pmeta["mean_boundary_edge_sensitivity"],
                "partition_score_source": pmeta["partition_score_source"],
                "sensitivity_source": sensitivity_source,
                "student_status": student_status,
                "partition_valid": bool(pmeta["partition_valid"] and verify["partition_valid"]),
                "partition_warning": pmeta["partition_warning"],
                "invalid_reason": "" if bool(pmeta["partition_valid"] and verify["partition_valid"]) else "PARTITION_COVERAGE_OR_SIZE_INVALID",
            }
        )

        adapter = GMatcherMiniAdapter(
            strict_method=True,
            allow_fallback=False,
            checkpoint_path=args.checkpoint_path,
            allow_cpu_scs_backend_override=True,
            require_protected_forward_call=True,
            shim_record_path=shim_path,
        )
        local_bundle = run_all_local_subgraphs(adapter, graph, partition["subgraphs"])
        local_results = []
        for sg, result in zip(partition["subgraphs"], local_bundle["local_results"]):
            # Attach sensitivity summaries for deterministic conflict resolution.
            pg = partition["partition_graph"]
            result["mean_internal_edge_sensitivity"] = _mean(
                [pg["edge_sensitivity0"][i] for i in sg.get("internal_edge_indices0", []) if i < len(pg["edge_sensitivity0"])]
                + [pg["edge_sensitivity1"][i] for i in sg.get("internal_edge_indices1", []) if i < len(pg["edge_sensitivity1"])]
            )
            result["mean_boundary_edge_sensitivity"] = _mean(
                [pg["edge_sensitivity0"][i] for i in sg.get("boundary_edge_indices0", []) if i < len(pg["edge_sensitivity0"])]
                + [pg["edge_sensitivity1"][i] for i in sg.get("boundary_edge_indices1", []) if i < len(pg["edge_sensitivity1"])]
            )
            local_results.append(result)
            local_rows.append(local_row(case.pair_id, graph, sg, result))

        agg = aggregate_partition_matches(local_results, conflict_policy="score_margin_or_sensitivity")
        agg_rows.append(
            {
                "pair_id": case.pair_id,
                "num_local_subgraphs": agg["num_local_results"],
                "num_valid_local_subgraphs": agg["num_valid_local_results"],
                "num_local_matches_total": agg["num_local_matches_total"],
                "num_global_matches_after_aggregation": agg["num_global_matches_after_aggregation"],
                "conflict_count": agg["conflict_count"],
                "conflict_policy": agg["conflict_resolution_method"],
                "aggregation_valid": agg["aggregation_valid"],
                "invalid_reason": "" if agg["aggregation_valid"] else "NO_VALID_LOCAL_SUBGRAPHS",
            }
        )
        valid_locals = [r for r in local_rows if r["pair_id"] == case.pair_id and r["valid_local_match"]]
        all_locals = [r for r in local_rows if r["pair_id"] == case.pair_id]
        fallback_rate = _mean([1.0 if r["fallback_solver_used"] else 0.0 for r in all_locals])
        protected_rate = _mean([1.0 if r["protected_forward_called"] else 0.0 for r in all_locals])
        shim_rate = _mean([1.0 if r["backend_shim_used"] else 0.0 for r in all_locals])
        partition_valid = bool(metadata_rows[-1]["partition_valid"])
        local_valid = bool(valid_locals)
        aggregation_valid = bool(agg["aggregation_valid"])
        proxy_valid = bool(partition_valid and local_valid and aggregation_valid and fallback_rate == 0.0)
        pair_rows.append(
            {
                "pair_id": case.pair_id,
                "method": "SensitivityPartition-Proxy",
                "sensitivity_source": sensitivity_source,
                "partition_score_source": "measured_node_edge_sensitivity",
                "num_subgraphs": pmeta["num_subgraphs"],
                "num_valid_local_subgraphs": len(valid_locals),
                "global_assignment_available": bool(agg["assignments"]),
                "num_global_matches": len(agg["assignments"]),
                "protected_forward_called_rate": protected_rate,
                "backend_shim_used_rate": shim_rate,
                "fallback_solver_used_rate": fallback_rate,
                "partition_valid": partition_valid,
                "local_matching_valid": local_valid,
                "aggregation_valid": aggregation_valid,
                "output_finite": all(r["local_output_finite"] for r in all_locals),
                "valid_for_full_method": False,
                "valid_for_proxy_partition_method": proxy_valid,
                "invalid_reason": "" if proxy_valid else "PROXY_PARTITION_VALIDATION_FAILED",
            }
        )

    write_csv(os.path.join(args.output_dir, "sensitivity_partition.csv"), PARTITION_COLUMNS, partition_all)
    write_csv(os.path.join(args.output_dir, "partition_metadata.csv"), META_COLUMNS, metadata_rows)
    write_csv(os.path.join(args.output_dir, "local_partition_matching.csv"), LOCAL_COLUMNS, local_rows)
    write_csv(os.path.join(args.output_dir, "aggregation_results.csv"), AGG_COLUMNS, agg_rows)
    write_csv(os.path.join(args.output_dir, "partition_pair_outputs.csv"), PAIR_COLUMNS, pair_rows)
    after = write_protected_diff_snapshot(os.path.join(args.output_dir, "protected_source_diff_after_partition.txt"))

    fallback_used = any(float(r["fallback_solver_used_rate"]) > 0 for r in pair_rows)
    partition_ok = all(str(r["partition_valid"]) == "True" or r["partition_valid"] is True for r in pair_rows)
    local_ok = all(str(r["local_matching_valid"]) == "True" or r["local_matching_valid"] is True for r in pair_rows)
    agg_ok = all(str(r["aggregation_valid"]) == "True" or r["aggregation_valid"] is True for r in pair_rows)
    proxy_ok = all(str(r["valid_for_proxy_partition_method"]) == "True" or r["valid_for_proxy_partition_method"] is True for r in pair_rows)
    preference_ok = all(float(r["high_sensitivity_edges_cut_rate"]) < float(r["low_sensitivity_edges_cut_rate"]) for r in metadata_rows)
    sensitivity_source = "hard_assignment_one_hot_proxy"
    if proxy_ok and preference_ok and after == "CLEAN" and not fallback_used and sensitivity_source != "hard_assignment_one_hot_proxy":
        status = "PASS_RELAXED_SENSITIVITY"
    elif proxy_ok and preference_ok and after == "CLEAN" and not fallback_used:
        status = "PASS_PROXY_SENSITIVITY"
    elif partition_ok and local_ok and after == "CLEAN" and not fallback_used:
        status = "PARTIAL"
    else:
        status = "FAIL"

    report = [
        "# Sensitivity Partition Verification Report",
        "",
        "Current status before this step: `SENSITIVITY_PIPELINE_STATUS: PARTIAL`.",
        "",
        f"PARTITION_PIPELINE_STATUS: {status}",
        "",
        "## Inputs",
        "",
        "- Loaded `node_sensitivity.csv`, `edge_sensitivity.csv`, and `sensitivity_summary.csv`.",
        "- Sensitivity is measured from clean-vs-forgotten GraphNet output shift, not copied from importance.",
        f"- Sensitivity source: {sensitivity_source}",
        "- Partition score source: measured_node_edge_sensitivity",
        "",
        "## Partition",
        "",
        "- Algorithm: sensitivity_seed_grow_high_edge_preserve",
        f"- High-sensitivity edges cut rate mean: {_mean([float(r['high_sensitivity_edges_cut_rate']) for r in metadata_rows])}",
        f"- Low-sensitivity edges cut rate mean: {_mean([float(r['low_sensitivity_edges_cut_rate']) for r in metadata_rows])}",
        f"- High-sensitivity edges preserved preferentially: {preference_ok}",
        f"- Total subgraphs: {sum(int(r['num_subgraphs']) for r in metadata_rows)}",
        "",
        "## Local GraphNet Matching",
        "",
        f"- Local GraphNet matching succeeds: {local_ok}",
        f"- Protected GraphNet.forward used rate mean: {_mean([float(r['protected_forward_called_rate']) for r in pair_rows])}",
        f"- Backend shim used rate mean: {_mean([float(r['backend_shim_used_rate']) for r in pair_rows])}",
        f"- Fallback solver used: {fallback_used}",
        "",
        "## Aggregation",
        "",
        f"- Aggregation succeeds: {agg_ok}",
        f"- Conflict count total: {sum(int(r['conflict_count']) for r in agg_rows)}",
        "",
        "## Validity",
        "",
        "- Valid for full method: False",
        f"- Valid for proxy partition verification: {proxy_ok}",
        "- Remaining blockers before Full FAPMatcher: Student ScanNet feature adapter not resolved; relaxed GraphNet score map / distribution not available; full ScanNet metrics not tuned or reported.",
        f"- Metric tuning can start: {status in {'PASS_PROXY_SENSITIVITY', 'PASS_RELAXED_SENSITIVITY'}}",
    ]
    write_text(os.path.join(args.output_dir, "sensitivity_partition_verification_report.md"), "\n".join(report) + "\n")
    update_method_fidelity_report(args.output_dir, status)

    print(f"PARTITION_PIPELINE_STATUS: {status}")
    print(f"protected source diff status: {after}")
    print(f"sensitivity source: {sensitivity_source}")
    print("partition score source: measured_node_edge_sensitivity")
    print(f"Student status: {metadata_rows[0]['student_status'] if metadata_rows else 'unknown'}")
    print(f"num pairs: {len(pair_rows)}")
    print(f"num subgraphs: {sum(int(r['num_subgraphs']) for r in metadata_rows)}")
    print(f"high_sensitivity_edges_cut_rate: {_mean([float(r['high_sensitivity_edges_cut_rate']) for r in metadata_rows])}")
    print(f"low_sensitivity_edges_cut_rate: {_mean([float(r['low_sensitivity_edges_cut_rate']) for r in metadata_rows])}")
    print(f"local GraphNet matching success rate: {_mean([1.0 if r['valid_local_match'] else 0.0 for r in local_rows])}")
    print(f"aggregation success rate: {_mean([1.0 if r['aggregation_valid'] else 0.0 for r in agg_rows])}")
    print(f"fallback solver used: {fallback_used}")
    print("valid_for_full_method: False")
    print(f"valid_for_proxy_partition_method: {proxy_ok}")
    print(f"ready for metric tuning: {status in {'PASS_PROXY_SENSITIVITY', 'PASS_RELAXED_SENSITIVITY'}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
