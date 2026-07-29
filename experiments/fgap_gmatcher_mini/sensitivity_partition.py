from typing import Dict, List, Tuple

import numpy as np


def _normalize01(x):
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if abs(hi - lo) < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _edge_scores_for_side(edge_sensitivity, offset, count):
    arr = np.asarray(edge_sensitivity, dtype=np.float64).reshape(-1)
    out = np.zeros((count,), dtype=np.float64)
    available = arr[offset : offset + count]
    out[: len(available)] = available
    return out


def build_partition_graph(graph, node_sensitivity, edge_sensitivity, normalize=True):
    n0 = len(graph.keypoints0)
    n1 = len(graph.keypoints1)
    node_s = np.asarray(node_sensitivity, dtype=np.float64).reshape(-1)
    edge_s = np.asarray(edge_sensitivity, dtype=np.float64).reshape(-1)
    if len(node_s) < n0 + n1:
        padded = np.zeros((n0 + n1,), dtype=np.float64)
        padded[: len(node_s)] = node_s
        node_s = padded
    edge_total = len(graph.edges0) + len(graph.edges1)
    if len(edge_s) < edge_total:
        padded = np.zeros((edge_total,), dtype=np.float64)
        padded[: len(edge_s)] = edge_s
        edge_s = padded
    if normalize:
        node_s = _normalize01(node_s)
        edge_s = _normalize01(edge_s)
    return {
        "node_sensitivity": node_s,
        "edge_sensitivity": edge_s,
        "node_sensitivity0": node_s[:n0],
        "node_sensitivity1": node_s[n0 : n0 + n1],
        "edge_sensitivity0": _edge_scores_for_side(edge_s, 0, len(graph.edges0)),
        "edge_sensitivity1": _edge_scores_for_side(edge_s, len(graph.edges0), len(graph.edges1)),
        "edges0": np.asarray(graph.edges0, dtype=np.int64),
        "edges1": np.asarray(graph.edges1, dtype=np.int64),
    }


def _neighbors(n, edges, edge_scores):
    adj = [[] for _ in range(n)]
    for idx, (u, v) in enumerate(np.asarray(edges, dtype=np.int64)):
        if 0 <= int(u) < n and 0 <= int(v) < n:
            score = float(edge_scores[idx]) if idx < len(edge_scores) else 0.0
            adj[int(u)].append((int(v), int(idx), score))
            adj[int(v)].append((int(u), int(idx), score))
    for items in adj:
        items.sort(key=lambda x: (-x[2], x[0], x[1]))
    return adj


def _partition_side(n, edges, node_scores, edge_scores, max_subgraph_size):
    if n == 0:
        return []
    max_size = max(1, int(max_subgraph_size))
    parent = list(range(n))
    size = [1 for _ in range(n)]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if size[ra] + size[rb] > max_size:
            return
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]

    # Preserve measured high-sensitivity edges first. Zero-sensitivity edges
    # are left available as cut candidates.
    for idx in np.argsort(-np.asarray(edge_scores, dtype=np.float64), kind="mergesort"):
        if idx >= len(edges) or float(edge_scores[idx]) <= 0.0:
            continue
        u, v = map(int, edges[idx])
        if 0 <= u < n and 0 <= v < n:
            union(u, v)

    comps: Dict[int, List[int]] = {}
    for node in range(n):
        comps.setdefault(find(node), []).append(node)
    components = list(comps.values())
    components.sort(key=lambda nodes: (-max(float(node_scores[i]) for i in nodes), -len(nodes), min(nodes)))

    target_count = int(np.ceil(n / max_size))
    bins: List[List[int]] = [[] for _ in range(target_count)]
    seeds = [-1 for _ in range(target_count)]

    def place_group(group):
        group = sorted(map(int, group))
        if len(group) > max_size:
            for start in range(0, len(group), max_size):
                place_group(group[start : start + max_size])
            return
        candidates = [i for i, b in enumerate(bins) if len(b) + len(group) <= max_size]
        if not candidates:
            # Should be rare when target_count=ceil(n/max_size); distribute
            # deterministically if previous large components filled bins.
            for node in group:
                candidates_one = [i for i, b in enumerate(bins) if len(b) < max_size]
                if not candidates_one:
                    bins.append([])
                    seeds.append(-1)
                    candidates_one = [len(bins) - 1]
                bid = min(candidates_one, key=lambda i: (len(bins[i]), i))
                bins[bid].append(int(node))
                if seeds[bid] == -1 or float(node_scores[node]) > float(node_scores[seeds[bid]]):
                    seeds[bid] = int(node)
            return
        bid = min(candidates, key=lambda i: (len(bins[i]), i))
        bins[bid].extend(group)
        best = max(group, key=lambda x: (float(node_scores[x]), -x))
        if seeds[bid] == -1 or float(node_scores[best]) > float(node_scores[seeds[bid]]):
            seeds[bid] = int(best)

    for comp in components:
        place_group(comp)

    # If any bin is empty, move the lowest-sensitivity node from the largest
    # bin so every local GraphNet call has both sides populated after pairing.
    for bid, b in enumerate(bins):
        if b:
            continue
        donor = max(range(len(bins)), key=lambda i: len(bins[i]))
        if len(bins[donor]) <= 1:
            continue
        node = min(bins[donor], key=lambda x: (float(node_scores[x]), x))
        bins[donor].remove(node)
        bins[bid].append(node)
        seeds[bid] = int(node)

    return [{"nodes": sorted(nodes), "seed": int(seeds[i] if seeds[i] != -1 else (nodes[0] if nodes else -1))} for i, nodes in enumerate(bins)]


def _edge_sets_for_clusters(edges, clusters):
    node_to_cluster = {}
    for cid, cluster in enumerate(clusters):
        for node in cluster["nodes"]:
            node_to_cluster[int(node)] = cid
    internal = {cid: [] for cid in range(len(clusters))}
    boundary = {cid: [] for cid in range(len(clusters))}
    cut_edges = []
    for idx, (u, v) in enumerate(np.asarray(edges, dtype=np.int64)):
        cu = node_to_cluster.get(int(u), -1)
        cv = node_to_cluster.get(int(v), -1)
        if cu != -1 and cu == cv:
            internal[cu].append(int(idx))
        else:
            cut_edges.append(int(idx))
            if cu != -1:
                boundary[cu].append(int(idx))
            if cv != -1:
                boundary[cv].append(int(idx))
    return internal, boundary, cut_edges


def _mean(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)) if arr.size else float("nan")


def _cut_rate(cut_edges, edge_scores, high=True):
    scores = np.asarray(edge_scores, dtype=np.float64)
    if scores.size == 0:
        return 0.0
    q = 0.75 if high else 0.25
    threshold = float(np.quantile(scores, q))
    ids = {int(i) for i, v in enumerate(scores) if (v >= threshold if high else v <= threshold)}
    return float(len(ids & set(map(int, cut_edges))) / max(1, len(ids)))


def partition_by_sensitivity(
    graph,
    node_sensitivity,
    edge_sensitivity,
    max_subgraph_size,
    min_subgraph_size=None,
    balance_weight=1.0,
    cut_penalty_weight=1.0,
    low_sensitivity_cut_bonus=1.0,
    high_sensitivity_preserve_weight=1.0,
):
    pg = build_partition_graph(graph, node_sensitivity, edge_sensitivity, normalize=True)
    clusters0 = _partition_side(len(graph.keypoints0), pg["edges0"], pg["node_sensitivity0"], pg["edge_sensitivity0"], max_subgraph_size)
    clusters1 = _partition_side(len(graph.keypoints1), pg["edges1"], pg["node_sensitivity1"], pg["edge_sensitivity1"], max_subgraph_size)
    int0, bnd0, cut0 = _edge_sets_for_clusters(pg["edges0"], clusters0)
    int1, bnd1, cut1 = _edge_sets_for_clusters(pg["edges1"], clusters1)
    num = max(len(clusters0), len(clusters1))
    subgraphs = []
    for sid in range(num):
        c0 = clusters0[sid] if sid < len(clusters0) else {"nodes": [], "seed": -1}
        c1 = clusters1[sid] if sid < len(clusters1) else {"nodes": [], "seed": -1}
        subgraphs.append(
            {
                "subgraph_id": int(sid),
                "source_indices": list(map(int, c0["nodes"])),
                "target_indices": list(map(int, c1["nodes"])),
                "seed0": int(c0["seed"]),
                "seed1": int(c1["seed"]),
                "internal_edge_indices0": int0.get(sid, []),
                "internal_edge_indices1": int1.get(sid, []),
                "boundary_edge_indices0": bnd0.get(sid, []),
                "boundary_edge_indices1": bnd1.get(sid, []),
                "partition_algorithm": "sensitivity_seed_grow_high_edge_preserve",
            }
        )
    high_cut = _mean([_cut_rate(cut0, pg["edge_sensitivity0"], high=True), _cut_rate(cut1, pg["edge_sensitivity1"], high=True)])
    low_cut = _mean([_cut_rate(cut0, pg["edge_sensitivity0"], high=False), _cut_rate(cut1, pg["edge_sensitivity1"], high=False)])
    internal_scores = []
    boundary_scores = []
    for ids, scores in [(set(range(len(pg["edges0"]))) - set(cut0), pg["edge_sensitivity0"]), (set(range(len(pg["edges1"]))) - set(cut1), pg["edge_sensitivity1"])]:
        internal_scores.extend([float(scores[i]) for i in ids if i < len(scores)])
    boundary_scores.extend([float(pg["edge_sensitivity0"][i]) for i in cut0 if i < len(pg["edge_sensitivity0"])])
    boundary_scores.extend([float(pg["edge_sensitivity1"][i]) for i in cut1 if i < len(pg["edge_sensitivity1"])])
    partition_warning = "" if high_cut < low_cut else "sensitivity_cut_preference_not_observed"
    valid = bool(subgraphs) and all(len(sg["source_indices"]) <= int(max_subgraph_size) for sg in subgraphs) and all(
        len(sg["target_indices"]) <= int(max_subgraph_size) for sg in subgraphs
    )
    metadata = {
        "num_subgraphs": int(len(subgraphs)),
        "subgraph_sizes0": [len(sg["source_indices"]) for sg in subgraphs],
        "subgraph_sizes1": [len(sg["target_indices"]) for sg in subgraphs],
        "num_cut_edges0": int(len(cut0)),
        "num_cut_edges1": int(len(cut1)),
        "cut_edges0": cut0,
        "cut_edges1": cut1,
        "boundary_nodes0": sorted(set(int(x) for i in cut0 for x in pg["edges0"][i])) if len(pg["edges0"]) else [],
        "boundary_nodes1": sorted(set(int(x) for i in cut1 for x in pg["edges1"][i])) if len(pg["edges1"]) else [],
        "high_sensitivity_edges_cut_rate": high_cut,
        "low_sensitivity_edges_cut_rate": low_cut,
        "mean_internal_edge_sensitivity": _mean(internal_scores),
        "mean_boundary_edge_sensitivity": _mean(boundary_scores),
        "max_subgraph_size": int(max_subgraph_size),
        "min_subgraph_size": 0 if min_subgraph_size is None else int(min_subgraph_size),
        "partition_valid": valid,
        "partition_warning": partition_warning,
        "partition_score_source": "measured_node_edge_sensitivity",
        "sensitivity_source": "hard_assignment_one_hot_proxy",
    }
    return {"subgraphs": subgraphs, "cut_edges": {"src": cut0, "tgt": cut1}, "boundary_nodes": {"src": metadata["boundary_nodes0"], "tgt": metadata["boundary_nodes1"]}, "partition_metadata": metadata, "partition_graph": pg}


def verify_partition(graph, subgraphs, cut_edges, node_sensitivity, edge_sensitivity):
    sizes_ok = all(len(sg.get("source_indices", [])) > 0 and len(sg.get("target_indices", [])) > 0 for sg in subgraphs)
    max_size = max([len(sg.get("source_indices", [])) for sg in subgraphs] + [len(sg.get("target_indices", [])) for sg in subgraphs] + [0])
    covered0 = sorted({int(i) for sg in subgraphs for i in sg.get("source_indices", [])})
    covered1 = sorted({int(i) for sg in subgraphs for i in sg.get("target_indices", [])})
    return {
        "partition_valid": bool(sizes_ok and covered0 == list(range(len(graph.keypoints0))) and covered1 == list(range(len(graph.keypoints1)))),
        "max_actual_subgraph_size": int(max_size),
        "covered_source_nodes": len(covered0),
        "covered_target_nodes": len(covered1),
    }
