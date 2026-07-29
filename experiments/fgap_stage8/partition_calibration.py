from typing import Dict, List

import numpy as np

from experiments.fgap_stage8.strict_sensitivity_partition import partition_by_relaxed_sensitivity


def _merge_preserved_edges(graph, subgraphs: List[Dict[str, object]], edge_sensitivity: np.ndarray, preserve_top: float, max_size: int):
    if preserve_top <= 0 or len(edge_sensitivity) == 0:
        return subgraphs
    total0 = len(graph.edges0)
    src_edge_s = np.asarray(edge_sensitivity[:total0], dtype=np.float64)
    threshold = np.quantile(edge_sensitivity, max(0.0, 1.0 - float(preserve_top)))

    def owner_maps(sgs):
        src_owner = {}
        tgt_owner = {}
        for sid, sg in enumerate(sgs):
            for n in sg["source_indices"]:
                src_owner[int(n)] = sid
            for n in sg["target_indices"]:
                tgt_owner[int(n)] = sid
        return src_owner, tgt_owner

    sgs = [dict(sg, source_indices=list(sg["source_indices"]), target_indices=list(sg["target_indices"])) for sg in subgraphs]
    src_owner, _ = owner_maps(sgs)
    for edge_id, (u, v) in enumerate(np.asarray(graph.edges0, dtype=np.int64)):
        score = src_edge_s[edge_id] if edge_id < len(src_edge_s) else 0.0
        if score < threshold:
            continue
        a, b = src_owner.get(int(u), -1), src_owner.get(int(v), -1)
        if a == -1 or b == -1 or a == b:
            continue
        merged_src = sorted(set(sgs[a]["source_indices"]) | set(sgs[b]["source_indices"]))
        merged_tgt = sorted(set(sgs[a]["target_indices"]) | set(sgs[b]["target_indices"]))
        if len(merged_src) <= int(max_size) and len(merged_tgt) <= int(max_size):
            sgs[a]["source_indices"] = merged_src
            sgs[a]["target_indices"] = merged_tgt
            sgs[b]["source_indices"] = []
            sgs[b]["target_indices"] = []
            src_owner, _ = owner_maps(sgs)
    cleaned = []
    for sid, sg in enumerate(sgs):
        if len(sg["source_indices"]) >= 2 and len(sg["target_indices"]) >= 2:
            sg["subgraph_id"] = len(cleaned)
            cleaned.append(sg)
    return cleaned or subgraphs


def build_calibrated_partition(
    graph,
    node_sensitivity,
    edge_sensitivity,
    candidate_reduction_target: float,
    max_subgraph_size: int,
    min_candidates_per_node: int,
    sensitivity_keep_weight: float,
    edge_sensitivity_keep_weight: float,
    patch_protect_weight: float,
    overlap_penalty_weight: float,
    preserve_top_sensitivity_edges: float,
):
    node_s = np.asarray(node_sensitivity, dtype=np.float64) * float(sensitivity_keep_weight)
    edge_s = np.asarray(edge_sensitivity, dtype=np.float64) * float(edge_sensitivity_keep_weight)
    # Candidate target adjusts the effective subgraph size while preserving the
    # measured-sensitivity partition rule. This is not a top-k mask.
    n = max(len(graph.keypoints0), len(graph.keypoints1))
    target_size = int(round(n * max(0.05, 1.0 - float(candidate_reduction_target))))
    effective_max = max(int(min_candidates_per_node), min(int(max_subgraph_size), max(2, target_size)))
    bundle = partition_by_relaxed_sensitivity(graph, node_s, edge_s, max_subgraph_size=effective_max)
    subgraphs = _merge_preserved_edges(graph, bundle["subgraphs"], edge_s, preserve_top_sensitivity_edges, effective_max)
    candidate_pairs = sum(len(sg["source_indices"]) * len(sg["target_indices"]) for sg in subgraphs)
    full_pairs = max(1, len(graph.keypoints0) * len(graph.keypoints1))
    cand_red = float(1.0 - candidate_pairs / full_pairs)
    bundle["subgraphs"] = subgraphs
    bundle["partition_metadata"]["candidate_reduction"] = cand_red
    bundle["partition_metadata"]["effective_max_subgraph_size"] = effective_max
    bundle["partition_metadata"]["candidate_reduction_target"] = float(candidate_reduction_target)
    bundle["partition_metadata"]["min_candidates_per_node"] = int(min_candidates_per_node)
    bundle["partition_metadata"]["sensitivity_keep_weight"] = float(sensitivity_keep_weight)
    bundle["partition_metadata"]["edge_sensitivity_keep_weight"] = float(edge_sensitivity_keep_weight)
    bundle["partition_metadata"]["patch_protect_weight"] = float(patch_protect_weight)
    bundle["partition_metadata"]["overlap_penalty_weight"] = float(overlap_penalty_weight)
    bundle["partition_metadata"]["preserve_top_sensitivity_edges"] = float(preserve_top_sensitivity_edges)
    return bundle
