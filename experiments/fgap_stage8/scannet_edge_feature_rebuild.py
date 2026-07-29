from typing import Dict, Iterable, List

import numpy as np

from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import ScanNetGraph
from experiments.fgap_stage8.scannet_affinity_recalibration import _nearest_indices, load_superglue_npz


def edge_configs() -> List[Dict[str, object]]:
    return [
        {"edge_id": "E1_coord_knn4", "mode": "coord_knn", "k": 4},
        {"edge_id": "E2_coord_knn8", "mode": "coord_knn", "k": 8},
        {"edge_id": "E3_radius_norm", "mode": "radius", "radius_frac": 0.18, "max_degree": 8},
        {"edge_id": "E4_descriptor_knn6", "mode": "descriptor_knn", "k": 6},
        {"edge_id": "E5_superglue_neighborhood", "mode": "superglue_neighborhood", "k": 6},
        {"edge_id": "E6_hybrid_coord_descriptor", "mode": "hybrid", "k": 6, "radius_frac": 0.22},
    ]


def _dedup(edges):
    out = []
    seen = set()
    for u, v in edges:
        u, v = int(u), int(v)
        if u == v or (u, v) in seen:
            continue
        seen.add((u, v))
        out.append((u, v))
    return np.asarray(out, dtype=np.int64) if out else np.zeros((0, 2), dtype=np.int64)


def _coord_knn(points: np.ndarray, k: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) <= 1:
        return np.zeros((0, 2), dtype=np.int64)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    edges = []
    for i in range(len(pts)):
        for j in np.argsort(d[i], kind="mergesort")[1 : min(len(pts), int(k) + 1)]:
            edges.append((i, int(j)))
    return _dedup(edges)


def _radius_edges(points: np.ndarray, radius_frac: float, max_degree: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) <= 1:
        return np.zeros((0, 2), dtype=np.int64)
    diag = max(1.0, float(np.linalg.norm(np.ptp(pts, axis=0))))
    radius = float(radius_frac) * diag
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    edges = []
    for i in range(len(pts)):
        cand = [int(j) for j in np.argsort(d[i], kind="mergesort") if j != i and d[i, j] <= radius]
        for j in cand[: int(max_degree)]:
            edges.append((i, j))
    return _dedup(edges)


def _descriptor_knn(desc: np.ndarray, k: int) -> np.ndarray:
    d = np.asarray(desc, dtype=np.float32)
    if len(d) <= 1:
        return np.zeros((0, 2), dtype=np.int64)
    sim = d @ d.T
    edges = []
    for i in range(len(d)):
        for j in np.argsort(-sim[i], kind="mergesort"):
            if int(j) != i:
                edges.append((i, int(j)))
            if len([e for e in edges if e[0] == i]) >= int(k):
                break
    return _dedup(edges)


def _superglue_neighborhood(points: np.ndarray, full_points: np.ndarray, conf: np.ndarray, k: int) -> np.ndarray:
    idx, _ = _nearest_indices(points, full_points)
    node_score = np.zeros((len(points),), dtype=np.float32)
    for i, full_i in enumerate(idx):
        if 0 <= int(full_i) < len(conf):
            node_score[i] = float(conf[int(full_i)])
    spatial = _coord_knn(points, max(2, int(k)))
    if len(spatial) == 0:
        return spatial
    weights = [node_score[u] + node_score[v] for u, v in spatial]
    order = np.argsort(-np.asarray(weights), kind="mergesort")
    keep = spatial[order[: max(len(points) * 2, int(k))]]
    return _dedup(keep)


def build_edges_for_graph(graph, cfg: Dict[str, object], superglue_npz_dir: str):
    mode = str(cfg.get("mode"))
    if mode == "coord_knn":
        return _coord_knn(graph.keypoints0, int(cfg.get("k", 4))), _coord_knn(graph.keypoints1, int(cfg.get("k", 4)))
    if mode == "radius":
        return (
            _radius_edges(graph.keypoints0, float(cfg.get("radius_frac", 0.2)), int(cfg.get("max_degree", 8))),
            _radius_edges(graph.keypoints1, float(cfg.get("radius_frac", 0.2)), int(cfg.get("max_degree", 8))),
        )
    if mode == "descriptor_knn":
        return _descriptor_knn(graph.descriptors0, int(cfg.get("k", 6))), _descriptor_knn(graph.descriptors1, int(cfg.get("k", 6)))
    if mode == "superglue_neighborhood":
        npz = load_superglue_npz(superglue_npz_dir, graph.pair_id)
        return (
            _superglue_neighborhood(graph.keypoints0, npz["keypoints0"], npz["match_confidence"], int(cfg.get("k", 6))),
            _superglue_neighborhood(graph.keypoints1, npz["keypoints1"], npz["match_confidence"], int(cfg.get("k", 6))),
        )
    if mode == "hybrid":
        e0 = np.vstack([
            _coord_knn(graph.keypoints0, int(cfg.get("k", 6))),
            _descriptor_knn(graph.descriptors0, int(cfg.get("k", 6))),
            _radius_edges(graph.keypoints0, float(cfg.get("radius_frac", 0.22)), int(cfg.get("k", 6))),
        ])
        e1 = np.vstack([
            _coord_knn(graph.keypoints1, int(cfg.get("k", 6))),
            _descriptor_knn(graph.descriptors1, int(cfg.get("k", 6))),
            _radius_edges(graph.keypoints1, float(cfg.get("radius_frac", 0.22)), int(cfg.get("k", 6))),
        ])
        return _dedup(e0), _dedup(e1)
    raise ValueError(f"Unknown edge mode: {mode}")


def apply_edge_config(graph, cfg: Dict[str, object], superglue_npz_dir: str):
    edges0, edges1 = build_edges_for_graph(graph, cfg, superglue_npz_dir)
    rebuilt = ScanNetGraph(
        graph.keypoints0,
        graph.keypoints1,
        graph.descriptors0,
        graph.descriptors1,
        image0=graph.image0,
        image1=graph.image1,
        K0=graph.K0,
        K1=graph.K1,
        T_0to1=graph.T_0to1,
        pair_id=graph.pair_id,
        edge_k=graph.edge_k,
        edges0=edges0,
        edges1=edges1,
    )
    if hasattr(graph, "pairwise_iou_prior"):
        rebuilt.pairwise_iou_prior = np.asarray(graph.pairwise_iou_prior, dtype=np.float32).copy()
    if hasattr(graph, "kf_gate_prior"):
        rebuilt.kf_gate_prior = np.asarray(graph.kf_gate_prior, dtype=np.float32).copy()
    rebuilt.adapter_variant = f"{getattr(graph, 'adapter_variant', 'affinity_unknown')}+{cfg.get('edge_id')}"
    return rebuilt


def apply_edge_config_to_graphs(graphs: Iterable[object], cfg: Dict[str, object], superglue_npz_dir: str) -> List[object]:
    return [apply_edge_config(g, cfg, superglue_npz_dir) for g in graphs]
