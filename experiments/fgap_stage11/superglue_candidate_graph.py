import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np

from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import ScanNetGraph
from experiments.fgap_stage8.scannet_superglue_eval_adapter import load_superglue_npz


def _safe_l2(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


def _normalize01(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def _coord_prior(k0: np.ndarray, k1: np.ndarray) -> np.ndarray:
    if len(k0) == 0 or len(k1) == 0:
        return np.zeros((len(k0), len(k1)), dtype=np.float32)
    diag = max(1.0, float(np.linalg.norm(np.ptp(np.vstack([k0, k1]), axis=0))))
    d = np.linalg.norm(k0[:, None, :] - k1[None, :, :], axis=2)
    return np.exp(-d / (0.35 * diag)).astype(np.float32)


def _knn_edges(points: np.ndarray, k: int = 4) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) <= 1:
        return np.zeros((0, 2), dtype=np.int64)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    edges = []
    for i in range(len(pts)):
        for j in np.argsort(d[i], kind="mergesort")[1 : min(len(pts), k + 1)]:
            edges.append((i, int(j)))
    return np.asarray(edges, dtype=np.int64)


@dataclass
class CandidateGraph:
    pair_id: str
    keypoints0: np.ndarray
    keypoints1: np.ndarray
    descriptors0: np.ndarray
    descriptors1: np.ndarray
    candidates: np.ndarray
    candidate_scores: np.ndarray
    score_matrix: np.ndarray
    candidate_mask: np.ndarray
    edges0: np.ndarray
    edges1: np.ndarray
    graph_type: str
    expansion_k: int
    image0: str = ""
    image1: str = ""

    @property
    def node_affinity(self):
        return self.score_matrix


def load_descriptor_pair(descriptor_npz_dir: str, pair_id: str) -> Dict[str, np.ndarray]:
    path = os.path.join(descriptor_npz_dir, f"{pair_id}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=False)
    d0 = np.asarray(data["descriptors0"], dtype=np.float32)
    d1 = np.asarray(data["descriptors1"], dtype=np.float32)
    k0 = np.asarray(data["keypoints0"], dtype=np.float32)
    k1 = np.asarray(data["keypoints1"], dtype=np.float32)
    if d0.shape[0] != k0.shape[0] and d0.shape[1] == k0.shape[0]:
        d0 = d0.T
    if d1.shape[0] != k1.shape[0] and d1.shape[1] == k1.shape[0]:
        d1 = d1.T
    return {"keypoints0": k0, "keypoints1": k1, "descriptors0": _safe_l2(d0), "descriptors1": _safe_l2(d1)}


def _nearest_subset_indices(src: np.ndarray, full: np.ndarray) -> np.ndarray:
    if len(src) == 0 or len(full) == 0:
        return np.zeros((len(src),), dtype=np.int64)
    d = np.linalg.norm(np.asarray(src)[:, None, :] - np.asarray(full)[None, :, :], axis=2)
    return np.argmin(d, axis=1).astype(np.int64)


def build_candidate_graph(
    pair_id: str,
    descriptor_npz_dir: str,
    superglue_npz_dir: str,
    graph_type: str = "SG-hybrid",
    expansion_k: int = 4,
    max_keypoints: int = 256,
) -> CandidateGraph:
    desc = load_descriptor_pair(descriptor_npz_dir, pair_id)
    # Keep the same high-score prefix behavior as Stage 8 where possible.
    k0, k1 = desc["keypoints0"][:max_keypoints], desc["keypoints1"][:max_keypoints]
    d0, d1 = desc["descriptors0"][:max_keypoints], desc["descriptors1"][:max_keypoints]
    sg = load_superglue_npz(superglue_npz_dir, pair_id)
    idx0 = _nearest_subset_indices(k0, sg["keypoints0"])
    idx1 = _nearest_subset_indices(k1, sg["keypoints1"])
    reverse1 = {int(v): i for i, v in enumerate(idx1)}
    desc_sim = _normalize01(d0 @ d1.T)
    coord = _coord_prior(k0, k1)
    sg_conf = np.zeros((len(k0), len(k1)), dtype=np.float32)
    matches = np.asarray(sg["matches"], dtype=np.int64)
    conf = np.asarray(sg["match_confidence"], dtype=np.float32)
    for local_i, full_i in enumerate(idx0):
        if 0 <= int(full_i) < len(matches):
            full_j = int(matches[int(full_i)])
            if full_j in reverse1:
                sg_conf[local_i, reverse1[full_j]] = float(conf[int(full_i)])

    mask = np.zeros_like(desc_sim, dtype=bool)
    if graph_type == "SG-matches-only":
        mask = sg_conf > 0
        score = np.where(mask, sg_conf, 0.0)
    else:
        if graph_type in {"SG-expanded", "SG-hybrid", "SG-confidence"}:
            mask |= sg_conf > 0
            if int(expansion_k) > 0:
                for i in range(len(k0)):
                    for j in np.argsort(-desc_sim[i], kind="mergesort")[: int(expansion_k)]:
                        mask[i, int(j)] = True
        if graph_type == "SG-confidence":
            score = 1.5 * sg_conf + 0.3 * desc_sim
        elif graph_type == "SG-expanded":
            score = 0.9 * desc_sim + 0.6 * sg_conf
        elif graph_type == "SG-hybrid":
            score = 1.3 * sg_conf + 0.7 * desc_sim + 0.2 * coord
        else:
            raise ValueError(f"Unknown candidate graph type: {graph_type}")
        score = np.where(mask, score, 0.0)
    score = _normalize01(score)
    cand = np.argwhere(mask)
    cand_scores = score[mask] if cand.size else np.zeros((0,), dtype=np.float32)
    return CandidateGraph(
        pair_id=pair_id,
        keypoints0=k0,
        keypoints1=k1,
        descriptors0=d0,
        descriptors1=d1,
        candidates=cand.astype(np.int64),
        candidate_scores=cand_scores.astype(np.float32),
        score_matrix=score.astype(np.float32),
        candidate_mask=mask,
        edges0=_knn_edges(k0, 4),
        edges1=_knn_edges(k1, 4),
        graph_type=graph_type,
        expansion_k=int(expansion_k),
    )


def to_student_graph(cg: CandidateGraph) -> ScanNetGraph:
    g = ScanNetGraph(
        cg.keypoints0,
        cg.keypoints1,
        cg.descriptors0,
        cg.descriptors1,
        pair_id=cg.pair_id,
        edges0=cg.edges0,
        edges1=cg.edges1,
    )
    g.node_affinity = np.asarray(cg.score_matrix, dtype=np.float32)
    return g


def graph_stats(cg: CandidateGraph) -> Dict[str, object]:
    full = max(1, len(cg.keypoints0) * len(cg.keypoints1))
    sg_matches = int(np.sum(cg.score_matrix > 0)) if cg.graph_type == "SG-matches-only" else int(np.sum(cg.candidate_mask & (cg.score_matrix > 0)))
    scores = cg.candidate_scores
    return {
        "pair_id": cg.pair_id,
        "graph_type": cg.graph_type,
        "expansion_k": cg.expansion_k,
        "num_source_keypoints": int(len(cg.keypoints0)),
        "num_target_keypoints": int(len(cg.keypoints1)),
        "num_candidates": int(len(cg.candidates)),
        "candidate_density": float(len(cg.candidates) / full),
        "nonzero_score_candidates": sg_matches,
        "score_mean": float(np.mean(scores)) if len(scores) else 0.0,
        "score_max": float(np.max(scores)) if len(scores) else 0.0,
        "descriptor_similarity_mean": float(np.mean((cg.descriptors0 @ cg.descriptors1.T)[cg.candidate_mask])) if len(cg.candidates) else 0.0,
    }


def write_jsonl(path: str, rows: Iterable[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
