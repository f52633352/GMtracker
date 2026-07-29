from typing import Dict, Iterable, List, Tuple

import numpy as np

from experiments.fgap_stage8.scannet_superglue_eval_adapter import load_superglue_npz


def affinity_configs() -> List[Dict[str, object]]:
    return [
        {"affinity_id": "B1_desc_cosine", "desc_w": 1.0, "mutual_w": 0.0, "sg_w": 0.0, "coord_w": 0.0, "floor": 0.05, "scale": 1.0},
        {"affinity_id": "B2_desc_mutual_margin", "desc_w": 0.8, "mutual_w": 0.7, "sg_w": 0.0, "coord_w": 0.0, "floor": 0.05, "scale": 1.2},
        {"affinity_id": "B3_desc_superglue_prior", "desc_w": 0.7, "mutual_w": 0.0, "sg_w": 1.4, "coord_w": 0.0, "floor": 0.05, "scale": 1.3},
        {"affinity_id": "B4_desc_sg_coord_prior", "desc_w": 0.6, "mutual_w": 0.0, "sg_w": 1.2, "coord_w": 0.3, "floor": 0.05, "scale": 1.3},
        {"affinity_id": "B5_desc_geometry_spread", "desc_w": 0.8, "mutual_w": 0.2, "sg_w": 0.0, "coord_w": 0.5, "floor": 0.05, "scale": 1.2},
        {"affinity_id": "B6_tune_scalar_sg_calibrated", "desc_w": 0.5, "mutual_w": 0.2, "sg_w": 1.8, "coord_w": 0.2, "floor": 0.05, "scale": 1.5},
    ]


def _normalize01(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def _nearest_indices(query: np.ndarray, ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(query) == 0 or len(ref) == 0:
        return np.zeros((len(query),), dtype=np.int64), np.full((len(query),), np.inf, dtype=np.float32)
    d = np.linalg.norm(np.asarray(query)[:, None, :] - np.asarray(ref)[None, :, :], axis=2)
    idx = np.argmin(d, axis=1).astype(np.int64)
    dist = d[np.arange(len(query)), idx].astype(np.float32)
    return idx, dist


def superglue_prior_matrix(graph, superglue_npz_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    npz = load_superglue_npz(superglue_npz_dir, graph.pair_id)
    idx0, dist0 = _nearest_indices(graph.keypoints0, npz["keypoints0"])
    idx1, dist1 = _nearest_indices(graph.keypoints1, npz["keypoints1"])
    rev1 = {int(v): i for i, v in enumerate(idx1) if float(dist1[i]) < 1e-3}
    sg = np.zeros((len(graph.keypoints0), len(graph.keypoints1)), dtype=np.float32)
    matches = np.asarray(npz["matches"], dtype=np.int64)
    conf = np.asarray(npz["match_confidence"], dtype=np.float32)
    for local_i, full_i in enumerate(idx0):
        if float(dist0[local_i]) >= 1e-3 or int(full_i) < 0 or int(full_i) >= len(matches):
            continue
        full_j = int(matches[int(full_i)])
        if full_j in rev1:
            sg[local_i, rev1[full_j]] = float(conf[int(full_i)])
    return sg, npz["match_confidence"]


def descriptor_cosine_matrix(graph) -> np.ndarray:
    d0 = np.asarray(graph.descriptors0, dtype=np.float32)
    d1 = np.asarray(graph.descriptors1, dtype=np.float32)
    return np.asarray(d0 @ d1.T, dtype=np.float32)


def mutual_rank_margin(desc: np.ndarray) -> np.ndarray:
    if desc.size == 0:
        return desc.astype(np.float32)
    row_rank = np.argsort(np.argsort(-desc, axis=1), axis=1)
    col_rank = np.argsort(np.argsort(-desc, axis=0), axis=0)
    margin = 1.0 / (1.0 + row_rank + col_rank)
    return _normalize01(margin)


def coordinate_prior(graph) -> np.ndarray:
    k0 = np.asarray(graph.keypoints0, dtype=np.float32)
    k1 = np.asarray(graph.keypoints1, dtype=np.float32)
    if len(k0) == 0 or len(k1) == 0:
        return np.zeros((len(k0), len(k1)), dtype=np.float32)
    diag = float(np.linalg.norm(np.ptp(np.vstack([k0, k1]), axis=0)))
    diag = max(diag, 1.0)
    d = np.linalg.norm(k0[:, None, :] - k1[None, :, :], axis=2)
    return np.exp(-d / (0.35 * diag)).astype(np.float32)


def build_pairwise_iou_prior(graph, superglue_npz_dir: str, cfg: Dict[str, object]) -> Dict[str, object]:
    desc = _normalize01(descriptor_cosine_matrix(graph))
    mutual = mutual_rank_margin(desc)
    sg, _ = superglue_prior_matrix(graph, superglue_npz_dir)
    coord = coordinate_prior(graph)
    score = (
        float(cfg.get("desc_w", 1.0)) * desc
        + float(cfg.get("mutual_w", 0.0)) * mutual
        + float(cfg.get("sg_w", 0.0)) * sg
        + float(cfg.get("coord_w", 0.0)) * coord
    )
    score = _normalize01(score)
    prior = float(cfg.get("floor", 0.05)) + float(cfg.get("scale", 1.0)) * score
    prior = np.clip(prior, 0.01, 2.5).astype(np.float32)
    return {
        "pairwise_iou_prior": prior,
        "descriptor_score": desc,
        "superglue_prior": sg,
        "mutual_rank_score": mutual,
        "coordinate_prior": coord,
    }


def apply_affinity_config(graph, superglue_npz_dir: str, cfg: Dict[str, object]):
    built = build_pairwise_iou_prior(graph, superglue_npz_dir, cfg)
    graph.pairwise_iou_prior = built["pairwise_iou_prior"]
    graph.kf_gate_prior = np.zeros_like(graph.pairwise_iou_prior, dtype=np.float32)
    graph.adapter_variant = str(cfg.get("affinity_id", "unknown_affinity"))
    graph.stage8l_affinity_diagnostics = built
    return graph


def apply_affinity_config_to_graphs(graphs: Iterable[object], superglue_npz_dir: str, cfg: Dict[str, object]) -> List[object]:
    return [apply_affinity_config(g, superglue_npz_dir, cfg) for g in graphs]
