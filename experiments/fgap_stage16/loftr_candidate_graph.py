import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np

from experiments.fgap_stage11.superglue_candidate_graph import CandidateGraph, _coord_prior, _knn_edges, _normalize01, _safe_l2, load_descriptor_pair, to_student_graph
from experiments.fgap_stage15.loftr_output_diagnostics import infer_loftr_pair, install_loguru_shim, load_gray_640, load_loftr_model, metric_for_points
from experiments.fgap_stage15.scannet_baseline_metric_adapter import metadata_map


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_jsonl(path: str, rows: Iterable[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def nearest_descriptors(points: np.ndarray, keypoints: np.ndarray, descriptors: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0, descriptors.shape[1]), dtype=np.float32)
    d = np.linalg.norm(np.asarray(points)[:, None, :] - np.asarray(keypoints)[None, :, :], axis=2)
    idx = np.argmin(d, axis=1)
    return _safe_l2(np.asarray(descriptors, dtype=np.float32)[idx])


def run_corrected_loftr(pair_ids: List[str], args, output_dir: str) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Dict[str, object]], Dict[str, object]]:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, audit = load_loftr_model(args.loftr_root, args.loftr_checkpoint, "indoor_ds_eval_new", 0.0, device)
    metas = metadata_map(args.pair_list)
    raw: Dict[str, Dict[str, np.ndarray]] = {}
    rows: List[Dict[str, object]] = []
    raw_dir = os.path.join(output_dir, "loftr_raw_outputs")
    ensure_dir(raw_dir)
    superglue_root = os.path.dirname(os.path.dirname(args.image_root))
    for pid in pair_ids:
        meta = metas[pid]
        img0 = load_gray_640(os.path.join(args.image_root, meta.image0))
        img1 = load_gray_640(os.path.join(args.image_root, meta.image1))
        out = infer_loftr_pair(model, img0, img1, device)
        mk0, mk1, conf = out["mkpts0"], out["mkpts1"], out["conf"]
        np.savez_compressed(os.path.join(raw_dir, f"{pid}.npz"), mkpts0=mk0, mkpts1=mk1, confidence=conf)
        metric = metric_for_points(mk0, mk1, pid, args.pair_list, args.image_root, superglue_root)
        rows.append(
            {
                "pair_id": pid,
                "method": "LoFTR corrected baseline",
                **metric,
                "num_loftr_matches": int(len(mk0)),
                "confidence_min": float(np.min(conf)) if len(conf) else 0.0,
                "confidence_mean": float(np.mean(conf)) if len(conf) else 0.0,
                "confidence_max": float(np.max(conf)) if len(conf) else 0.0,
                "device": device,
            }
        )
        raw[pid] = {"mkpts0": mk0, "mkpts1": mk1, "confidence": conf}
    return raw, rows, audit


def _descriptor_topk_mask(desc_sim: np.ndarray, k: int) -> np.ndarray:
    mask = np.zeros_like(desc_sim, dtype=bool)
    if k <= 0:
        return mask
    for i in range(desc_sim.shape[0]):
        order = np.argsort(-desc_sim[i], kind="mergesort")[: min(k, desc_sim.shape[1])]
        mask[i, order] = True
    return mask


def _spatial_mask(k0: np.ndarray, k1: np.ndarray, k: int) -> np.ndarray:
    mask = np.zeros((len(k0), len(k1)), dtype=bool)
    if len(k0) == 0 or len(k1) == 0 or k <= 0:
        return mask
    d = np.linalg.norm(k0[:, None, :] - k1[None, :, :], axis=2)
    for i in range(len(k0)):
        for j in np.argsort(d[i], kind="mergesort")[: min(k, len(k1))]:
            mask[i, int(j)] = True
    return mask


def build_loftr_candidate_graph(
    pair_id: str,
    raw: Dict[str, np.ndarray],
    descriptor_npz_dir: str,
    graph_type: str,
    expansion_k: int,
) -> CandidateGraph:
    k0 = np.asarray(raw["mkpts0"], dtype=np.float32)
    k1 = np.asarray(raw["mkpts1"], dtype=np.float32)
    conf = np.asarray(raw["confidence"], dtype=np.float32)
    desc_pair = load_descriptor_pair(descriptor_npz_dir, pair_id)
    d0 = nearest_descriptors(k0, desc_pair["keypoints0"], desc_pair["descriptors0"])
    d1 = nearest_descriptors(k1, desc_pair["keypoints1"], desc_pair["descriptors1"])
    desc_sim = _normalize01(d0 @ d1.T) if len(k0) and len(k1) else np.zeros((len(k0), len(k1)), dtype=np.float32)
    coord = _coord_prior(k0, k1)
    diag = np.zeros_like(desc_sim, dtype=bool)
    for i in range(min(len(k0), len(k1))):
        diag[i, i] = True
    conf_matrix = np.zeros_like(desc_sim, dtype=np.float32)
    for i in range(min(len(conf), len(k0), len(k1))):
        conf_matrix[i, i] = float(conf[i])

    if graph_type in {"LoFTR-matches-only", "LoFTR-confidence"}:
        mask = diag.copy()
    elif graph_type == "LoFTR-expanded":
        mask = diag | _spatial_mask(k0, k1, expansion_k)
    elif graph_type == "LoFTR+descriptor":
        mask = diag | _descriptor_topk_mask(desc_sim, expansion_k)
    else:
        raise ValueError(f"Unknown LoFTR graph type: {graph_type}")
    score = 1.6 * conf_matrix + 0.35 * desc_sim + 0.15 * coord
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


def graph_stats(cg: CandidateGraph, raw_match_count: int) -> Dict[str, object]:
    full = max(1, int(len(cg.keypoints0) * len(cg.keypoints1)))
    candidates = int(np.sum(cg.candidate_mask))
    scores = np.asarray(cg.candidate_scores)
    pts = np.asarray(cg.keypoints0)
    area = 0.0
    if len(pts):
        span = np.ptp(pts, axis=0)
        area = float(np.prod(span) / max(1.0, 640.0 * 480.0))
    return {
        "pair_id": cg.pair_id,
        "graph_type": cg.graph_type,
        "expansion_k": cg.expansion_k,
        "source_node_count": int(len(cg.keypoints0)),
        "target_node_count": int(len(cg.keypoints1)),
        "raw_loftr_match_count": int(raw_match_count),
        "candidate_count": candidates,
        "candidate_density": float(candidates / full),
        "confidence_score_mean": float(np.mean(scores)) if len(scores) else 0.0,
        "confidence_score_max": float(np.max(scores)) if len(scores) else 0.0,
        "spatial_coverage_area_ratio": area,
    }
