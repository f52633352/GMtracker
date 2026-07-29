from typing import Dict, Iterable

import numpy as np


def apply_edge_forgetting(graph, edge_id, graph_side, mode: str = "drop_or_mask") -> Dict[str, object]:
    from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import ScanNetGraph

    edges0 = np.asarray(graph.edges0, dtype=np.int64).copy()
    edges1 = np.asarray(graph.edges1, dtype=np.int64).copy()
    edge_id = int(edge_id)
    side_edges = edges0 if graph_side == "src" else edges1
    if graph_side not in {"src", "tgt"}:
        raise ValueError(f"unknown graph_side: {graph_side}")
    edge_weight_before = 1.0
    edge_weight_after = 1.0
    removed = False
    masked = False
    invalid_reason = ""
    if 0 <= edge_id < len(side_edges):
        if mode in {"drop", "drop_or_mask"}:
            side_edges = np.delete(side_edges, edge_id, axis=0)
            removed = True
            edge_weight_after = 0.0
        elif mode in {"mask", "suppress"}:
            side_edges = np.delete(side_edges, edge_id, axis=0)
            masked = True
            edge_weight_after = 0.0
        else:
            raise ValueError(f"Unknown edge forgetting mode: {mode}")
    else:
        invalid_reason = "EDGE_ID_OUT_OF_RANGE"
    if graph_side == "src":
        edges0 = side_edges
    else:
        edges1 = side_edges
    forgotten_graph = ScanNetGraph(
        graph.keypoints0,
        graph.keypoints1,
        graph.descriptors0,
        graph.descriptors1,
        image0=graph.image0,
        image1=graph.image1,
        K0=graph.K0,
        K1=graph.K1,
        T_0to1=graph.T_0to1,
        pair_id=f"{graph.pair_id}_forget_edge_{graph_side}_{edge_id}",
        edge_k=graph.edge_k,
        edges0=edges0,
        edges1=edges1,
    )
    if hasattr(graph, "pairwise_iou_prior"):
        forgotten_graph.pairwise_iou_prior = np.asarray(graph.pairwise_iou_prior, dtype=np.float32).copy()
    if hasattr(graph, "kf_gate_prior"):
        forgotten_graph.kf_gate_prior = np.asarray(graph.kf_gate_prior, dtype=np.float32).copy()
    if hasattr(graph, "adapter_variant"):
        forgotten_graph.adapter_variant = graph.adapter_variant
    return {
        "forgotten_edge_graph": forgotten_graph,
        "metadata": {
            "edge_id": edge_id,
            "graph_side": graph_side,
            "edge_forgetting_mode": mode,
            "edge_removed": removed,
            "edge_masked": masked,
            "edge_weight_before": edge_weight_before,
            "edge_weight_after": edge_weight_after,
            "valid_edge_forgetting": invalid_reason == "",
            "invalid_reason": invalid_reason,
        },
    }


def forget_edges(graph: Dict[str, object], edge_probe_targets: Iterable[int], mode: str = "drop_or_mask") -> Dict[str, object]:
    edges = np.asarray(graph.get("edges", np.zeros((0, 2), dtype=np.int64)), dtype=np.int64)
    weights = np.asarray(graph.get("edge_weights", np.ones((len(edges),), dtype=np.float64)), dtype=np.float64).copy()
    targets = set(int(x) for x in edge_probe_targets)
    keep = np.ones((len(edges),), dtype=bool)
    for idx in targets:
        if 0 <= idx < len(edges):
            if mode in {"drop", "drop_or_mask"}:
                keep[idx] = False
            elif mode in {"mask", "suppress"}:
                weights[idx] = 0.0
            else:
                raise ValueError(f"Unknown edge forgetting mode: {mode}")
    forgotten = dict(graph)
    forgotten["edges"] = edges[keep]
    forgotten["edge_weights"] = weights[keep]
    return {
        "forgotten_edge_graph": forgotten,
        "edge_forgetting_metadata": {
            "mode": mode,
            "targets": sorted(targets),
            "num_edges_before": int(len(edges)),
            "num_edges_after": int(len(forgotten["edges"])),
            "active_edge_forgetting": True,
        },
    }
