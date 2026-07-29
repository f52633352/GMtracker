import math
from collections import defaultdict
from typing import Dict, Iterable, List

import numpy as np

from experiments.fgap_gmatcher_mini.sensitivity_partition import build_partition_graph, partition_by_sensitivity
from experiments.fgap_stage4.scannet_pose_metrics import evaluate_correspondences, pose_auc


def matches_to_metrics(graph, assignments, meta):
    pairs = [(int(i), int(j)) for i, j in assignments if 0 <= int(i) < len(graph.keypoints0) and 0 <= int(j) < len(graph.keypoints1)]
    if pairs:
        idx0 = np.asarray([i for i, _ in pairs], dtype=np.int64)
        idx1 = np.asarray([j for _, j in pairs], dtype=np.int64)
        k0 = graph.keypoints0[idx0]
        k1 = graph.keypoints1[idx1]
    else:
        k0 = np.zeros((0, 2), dtype=np.float32)
        k1 = np.zeros((0, 2), dtype=np.float32)
    return evaluate_correspondences(k0, k1, meta.K0, meta.K1, meta.T_0to1, total_keypoints0=len(graph.keypoints0))


def summarize_proxy_methods(pair_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped = defaultdict(list)
    for row in pair_rows:
        grouped[(row["method"], row["method_variant"])].append(row)
    out = []
    for (method, variant), rows in sorted(grouped.items()):
        errors = [float(r["pose_error"]) for r in rows]
        auc5, auc10, auc20 = pose_auc(errors, [5, 10, 20])
        out.append(
            {
                "method": method,
                "method_variant": variant,
                "valid_for_full_method": all(str(r["valid_for_full_method"]) == "True" for r in rows),
                "valid_for_proxy_partition_method": all(str(r["valid_for_proxy_partition_method"]) == "True" for r in rows),
                "ablation_only": any(str(r["ablation_only"]) == "True" for r in rows),
                "num_pairs": len(rows),
                "AUC@5": auc5,
                "AUC@10": auc10,
                "AUC@20": auc20,
                "P": _mean([float(r["precision"]) for r in rows]),
                "MS": _mean([float(r["matching_score"]) for r in rows]),
                "Cand.Red.": _mean([float(r["candidate_reduction"]) for r in rows]),
                "mean_num_subgraphs": _mean([float(r["num_subgraphs"]) for r in rows]),
                "local_matching_success_rate": _mean([float(r["local_matching_success_rate"]) for r in rows]),
                "aggregation_success_rate": _mean([1.0 if str(r["aggregation_success"]) == "True" else 0.0 for r in rows]),
                "mean_conflict_count": _mean([float(r["conflict_count"]) for r in rows]),
                "mean_runtime_sec": _mean([float(r["runtime_sec"]) for r in rows]),
                "fallback_solver_used_rate": _mean([float(r["fallback_solver_used_rate"]) for r in rows]),
                "nan_or_inf_count": sum(_bad_float(r.get(k)) for r in rows for k in ["precision", "matching_score", "pose_error"]),
                "invalid_reason": "; ".join(sorted({str(r["invalid_reason"]) for r in rows if str(r["invalid_reason"])})),
            }
        )
    return out


def _mean(vals: Iterable[float]) -> float:
    finite = [float(v) for v in vals if np.isfinite(float(v))]
    return float(np.mean(finite)) if finite else float("nan")


def _bad_float(value) -> int:
    try:
        return 0 if np.isfinite(float(value)) else 1
    except Exception:
        return 1


def cut_preference_strength(low_minus_high: float) -> str:
    if low_minus_high >= 0.10:
        return "STRONG"
    if low_minus_high >= 0.03:
        return "MODERATE"
    if low_minus_high > 0:
        return "WEAK"
    return "NONE_OR_REVERSED"


def partition_candidate_reduction(graph, subgraphs) -> float:
    full = max(1, len(graph.keypoints0) * len(graph.keypoints1))
    local = sum(len(sg.get("source_indices", [])) * len(sg.get("target_indices", [])) for sg in subgraphs)
    return float(1.0 - local / full)


def random_partition(graph, max_subgraph_size: int, seed: int = 0):
    rng = np.random.RandomState(seed)
    idx0 = np.arange(len(graph.keypoints0), dtype=np.int64)
    idx1 = np.arange(len(graph.keypoints1), dtype=np.int64)
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    chunks0 = [sorted(map(int, idx0[i : i + max_subgraph_size])) for i in range(0, len(idx0), max_subgraph_size)]
    chunks1 = [sorted(map(int, idx1[i : i + max_subgraph_size])) for i in range(0, len(idx1), max_subgraph_size)]
    return _chunks_to_subgraphs(chunks0, chunks1, "random_partition")


def affinity_partition(graph, max_subgraph_size: int):
    aff = np.asarray(graph.node_affinity, dtype=np.float64)
    src_order = np.argsort(-np.max(aff, axis=1), kind="mergesort")
    tgt_order = np.argsort(-np.max(aff, axis=0), kind="mergesort")
    chunks0 = [sorted(map(int, src_order[i : i + max_subgraph_size])) for i in range(0, len(src_order), max_subgraph_size)]
    chunks1 = [sorted(map(int, tgt_order[i : i + max_subgraph_size])) for i in range(0, len(tgt_order), max_subgraph_size)]
    return _chunks_to_subgraphs(chunks0, chunks1, "affinity_partition")


def _chunks_to_subgraphs(chunks0, chunks1, algorithm):
    num = max(len(chunks0), len(chunks1))
    subgraphs = []
    for sid in range(num):
        subgraphs.append(
            {
                "subgraph_id": sid,
                "source_indices": chunks0[sid] if sid < len(chunks0) else [],
                "target_indices": chunks1[sid] if sid < len(chunks1) else [],
                "internal_edge_indices0": [],
                "internal_edge_indices1": [],
                "boundary_edge_indices0": [],
                "boundary_edge_indices1": [],
                "partition_algorithm": algorithm,
            }
        )
    return subgraphs


def partition_quality_from_subgraphs(graph, subgraphs, node_sensitivity, edge_sensitivity, max_subgraph_size, method):
    pg = build_partition_graph(graph, node_sensitivity, edge_sensitivity, normalize=True)
    node_to_sub0 = {int(n): int(sg["subgraph_id"]) for sg in subgraphs for n in sg.get("source_indices", [])}
    node_to_sub1 = {int(n): int(sg["subgraph_id"]) for sg in subgraphs for n in sg.get("target_indices", [])}
    cut0 = _cut_edges(pg["edges0"], node_to_sub0)
    cut1 = _cut_edges(pg["edges1"], node_to_sub1)
    high = _mean([_cut_rate(cut0, pg["edge_sensitivity0"], True), _cut_rate(cut1, pg["edge_sensitivity1"], True)])
    low = _mean([_cut_rate(cut0, pg["edge_sensitivity0"], False), _cut_rate(cut1, pg["edge_sensitivity1"], False)])
    internal = []
    boundary = []
    for cut, scores in [(cut0, pg["edge_sensitivity0"]), (cut1, pg["edge_sensitivity1"])]:
        cut_set = set(cut)
        boundary.extend([scores[i] for i in cut if i < len(scores)])
        internal.extend([scores[i] for i in range(len(scores)) if i not in cut_set])
    sizes = [len(sg.get("source_indices", [])) + len(sg.get("target_indices", [])) for sg in subgraphs]
    side_violations = sum(1 for sg in subgraphs if len(sg.get("source_indices", [])) > max_subgraph_size or len(sg.get("target_indices", [])) > max_subgraph_size)
    low_minus_high = float(low - high)
    high_nodes = _high_nodes(pg["node_sensitivity0"]) | {("tgt", i) for i in _high_node_ids(pg["node_sensitivity1"])}
    isolated = 0
    boundary_high = 0
    for side, scores, node_to_sub, edges in [("src", pg["node_sensitivity0"], node_to_sub0, pg["edges0"]), ("tgt", pg["node_sensitivity1"], node_to_sub1, pg["edges1"])]:
        high_ids = _high_node_ids(scores)
        for node in high_ids:
            same_neighbors = 0
            boundary_touch = False
            for u, v in edges:
                if int(u) == node or int(v) == node:
                    other = int(v) if int(u) == node else int(u)
                    if node_to_sub.get(node) == node_to_sub.get(other):
                        same_neighbors += 1
                    else:
                        boundary_touch = True
            isolated += int(same_neighbors == 0)
            boundary_high += int(boundary_touch)
    return {
        "method": method,
        "num_subgraphs": len(subgraphs),
        "high_sensitivity_edges_cut_rate": high,
        "low_sensitivity_edges_cut_rate": low,
        "low_minus_high_cut_rate": low_minus_high,
        "sensitivity_cut_preference_strength": cut_preference_strength(low_minus_high),
        "mean_internal_edge_sensitivity": _mean(internal),
        "mean_boundary_edge_sensitivity": _mean(boundary),
        "isolated_high_sensitivity_node_count": isolated,
        "boundary_high_sensitivity_node_count": boundary_high,
        "partition_balance_score": float(np.std(sizes) / max(1.0, np.mean(sizes))) if sizes else float("nan"),
        "max_subgraph_size_violation_count": side_violations,
        "partition_valid": bool(side_violations == 0 and all(len(sg.get("source_indices", [])) > 0 and len(sg.get("target_indices", [])) > 0 for sg in subgraphs)),
        "partition_warning": "" if low_minus_high > 0 else "sensitivity_cut_preference_not_observed",
        "invalid_reason": "",
    }


def _cut_edges(edges, node_to_sub):
    cuts = []
    for idx, (u, v) in enumerate(np.asarray(edges, dtype=np.int64)):
        if node_to_sub.get(int(u)) != node_to_sub.get(int(v)):
            cuts.append(int(idx))
    return cuts


def _cut_rate(cut_edges, scores, high):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 0.0
    threshold = float(np.quantile(scores, 0.75 if high else 0.25))
    ids = {i for i, v in enumerate(scores) if (v >= threshold if high else v <= threshold)}
    return float(len(ids & set(cut_edges)) / max(1, len(ids)))


def _high_node_ids(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return set()
    threshold = float(np.quantile(scores, 0.75))
    return {int(i) for i, v in enumerate(scores) if v >= threshold}


def _high_nodes(scores):
    return {("src", i) for i in _high_node_ids(scores)}
