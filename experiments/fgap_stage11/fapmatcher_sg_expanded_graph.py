import json
import os
from typing import Dict, Iterable, List

import numpy as np

from experiments.fgap_stage11.superglue_candidate_graph import (
    CandidateGraph,
    _coord_prior,
    _knn_edges,
    _nearest_subset_indices,
    _normalize01,
    _safe_l2,
    load_descriptor_pair,
)
from experiments.fgap_stage8.scannet_superglue_eval_adapter import load_superglue_npz


def _sg_confidence_matrix(superglue_npz_dir: str, pair_id: str, k0: np.ndarray, k1: np.ndarray) -> np.ndarray:
    sg = load_superglue_npz(superglue_npz_dir, pair_id)
    idx0 = _nearest_subset_indices(k0, sg["keypoints0"])
    idx1 = _nearest_subset_indices(k1, sg["keypoints1"])
    reverse1 = {int(v): i for i, v in enumerate(idx1)}
    sg_conf = np.zeros((len(k0), len(k1)), dtype=np.float32)
    matches = np.asarray(sg["matches"], dtype=np.int64)
    conf = np.asarray(sg["match_confidence"], dtype=np.float32)
    for local_i, full_i in enumerate(idx0):
        if 0 <= int(full_i) < len(matches):
            full_j = int(matches[int(full_i)])
            if full_j in reverse1:
                sg_conf[local_i, reverse1[full_j]] = float(conf[int(full_i)])
    return sg_conf


def _topk_mask(scores: np.ndarray, k: int) -> np.ndarray:
    mask = np.zeros_like(scores, dtype=bool)
    if k <= 0:
        return mask
    for i in range(scores.shape[0]):
        order = np.argsort(-scores[i], kind="mergesort")[: min(k, scores.shape[1])]
        mask[i, order] = True
    return mask


def _mutual_neighbor_mask(scores: np.ndarray, k: int) -> np.ndarray:
    if scores.size == 0:
        return np.zeros_like(scores, dtype=bool)
    src_top = _topk_mask(scores, max(1, k))
    tgt_top = np.zeros_like(scores, dtype=bool)
    for j in range(scores.shape[1]):
        order = np.argsort(-scores[:, j], kind="mergesort")[: min(max(1, k), scores.shape[0])]
        tgt_top[order, j] = True
    return src_top & tgt_top


def _top_percent_mask(scores: np.ndarray, percent: float) -> np.ndarray:
    if scores.size == 0:
        return np.zeros_like(scores, dtype=bool)
    keep = max(1, int(round(scores.size * percent)))
    flat = np.argsort(-scores.reshape(-1), kind="mergesort")[:keep]
    mask = np.zeros_like(scores, dtype=bool)
    for idx in flat:
        i, j = divmod(int(idx), scores.shape[1])
        mask[i, j] = True
    return mask


def _spatial_neighborhood_mask(desc_sim: np.ndarray, k0: np.ndarray, k1: np.ndarray, k: int) -> np.ndarray:
    mask = np.zeros_like(desc_sim, dtype=bool)
    if len(k0) == 0 or len(k1) == 0 or k <= 0:
        return mask
    center = np.median(k1, axis=0)
    quadrants = [
        np.where((k1[:, 0] <= center[0]) & (k1[:, 1] <= center[1]))[0],
        np.where((k1[:, 0] > center[0]) & (k1[:, 1] <= center[1]))[0],
        np.where((k1[:, 0] <= center[0]) & (k1[:, 1] > center[1]))[0],
        np.where((k1[:, 0] > center[0]) & (k1[:, 1] > center[1]))[0],
    ]
    per_quad = max(1, int(np.ceil(k / 4)))
    for i in range(desc_sim.shape[0]):
        selected: List[int] = []
        for q in quadrants:
            if len(q) == 0:
                continue
            q_order = q[np.argsort(-desc_sim[i, q], kind="mergesort")[:per_quad]]
            selected.extend([int(x) for x in q_order])
        if len(selected) < k:
            for j in np.argsort(-desc_sim[i], kind="mergesort"):
                if int(j) not in selected:
                    selected.append(int(j))
                if len(selected) >= k:
                    break
        mask[i, selected[:k]] = True
    return mask


def build_expanded_candidate_graph(
    pair_id: str,
    descriptor_npz_dir: str,
    superglue_npz_dir: str,
    graph_type: str,
    expansion_k: int = 4,
    max_keypoints: int = 256,
    low_confidence_percent: float = 0.10,
) -> CandidateGraph:
    desc = load_descriptor_pair(descriptor_npz_dir, pair_id)
    k0, k1 = desc["keypoints0"][:max_keypoints], desc["keypoints1"][:max_keypoints]
    d0, d1 = desc["descriptors0"][:max_keypoints], desc["descriptors1"][:max_keypoints]
    d0, d1 = _safe_l2(d0), _safe_l2(d1)
    desc_sim = _normalize01(d0 @ d1.T)
    coord = _coord_prior(k0, k1)
    sg_conf = _sg_confidence_matrix(superglue_npz_dir, pair_id, k0, k1)
    sg_mask = sg_conf > 0

    if graph_type == "SG-matches-only":
        mask = sg_mask.copy()
    elif graph_type == "SG+descriptor-top-k":
        mask = sg_mask | _topk_mask(desc_sim, expansion_k)
    elif graph_type == "SG+mutual-neighbor alternatives":
        mask = sg_mask | _mutual_neighbor_mask(desc_sim, expansion_k)
    elif graph_type == "SG+low-confidence expansion":
        mask = sg_mask | _top_percent_mask(desc_sim, low_confidence_percent)
    elif graph_type == "SG+spatial-neighborhood expansion":
        mask = sg_mask | _spatial_neighborhood_mask(desc_sim, k0, k1, expansion_k)
    else:
        raise ValueError(f"Unknown expanded graph type: {graph_type}")

    score = 1.4 * sg_conf + 0.65 * desc_sim + 0.15 * coord
    score = np.where(mask, _normalize01(score), 0.0).astype(np.float32)
    cand = np.argwhere(mask)
    return CandidateGraph(
        pair_id=pair_id,
        keypoints0=k0,
        keypoints1=k1,
        descriptors0=d0,
        descriptors1=d1,
        candidates=cand.astype(np.int64),
        candidate_scores=score[mask].astype(np.float32) if cand.size else np.zeros((0,), dtype=np.float32),
        score_matrix=score,
        candidate_mask=mask,
        edges0=_knn_edges(k0, 4),
        edges1=_knn_edges(k1, 4),
        graph_type=graph_type,
        expansion_k=int(expansion_k),
    )


def expanded_graph_stats(cg: CandidateGraph) -> Dict[str, object]:
    full = max(1, int(len(cg.keypoints0) * len(cg.keypoints1)))
    sg_match_count = int(np.sum(np.asarray(cg.score_matrix) > 0.999))
    # The score normalization can blur exact SG confidence, so recover a robust SG lower bound
    # as one nonzero candidate per matched source for SG-matches-only graphs and via candidates
    # carrying high normalized score for expanded graphs.
    if cg.graph_type == "SG-matches-only":
        sg_match_count = int(np.sum(cg.candidate_mask))
    else:
        rows_with_sg_like = np.sum(np.max(cg.score_matrix, axis=1) > 0)
        sg_match_count = int(min(np.sum(cg.candidate_mask), rows_with_sg_like))
    expanded = int(np.sum(cg.candidate_mask))
    return {
        "pair_id": cg.pair_id,
        "graph_type": cg.graph_type,
        "expansion_k": cg.expansion_k,
        "num_keypoints0": int(len(cg.keypoints0)),
        "num_keypoints1": int(len(cg.keypoints1)),
        "full_keypoint_pair_count": full,
        "sg_match_count_estimate": sg_match_count,
        "expanded_candidate_count": expanded,
        "expansion_factor_vs_sg_matches": float(expanded / max(1, sg_match_count)),
        "candidate_density": float(expanded / full),
        "high_confidence_candidate_count": int(np.sum(cg.candidate_scores >= 0.75)) if len(cg.candidate_scores) else 0,
        "score_mean": float(np.mean(cg.candidate_scores)) if len(cg.candidate_scores) else 0.0,
        "score_max": float(np.max(cg.candidate_scores)) if len(cg.candidate_scores) else 0.0,
    }


def write_jsonl(path: str, rows: Iterable[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
