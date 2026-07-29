from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

import numpy as np

from experiments.fgap_stage1.sensitivity_metrics import minmax_normalize
from experiments.fgap_stage2.repair_diagnostics import FgapContext
from experiments.fgap_stage2.selective_fallback_risk import topk_mask, union_with_affinity_topk


def tlwh_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax, ay, aw, ah = [float(v) for v in a]
    bx, by, bw, bh = [float(v) for v in b]
    ax2, ay2 = ax + max(0.0, aw), ay + max(0.0, ah)
    bx2, by2 = bx + max(0.0, bw), by + max(0.0, bh)
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter
    return float(inter / union) if union > 1e-12 else 0.0


def raw_cosine(a: np.ndarray, b: np.ndarray) -> float:
    av = np.asarray(a, dtype=np.float64)
    bv = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    return float(np.dot(av, bv) / denom) if denom > 1e-12 else 0.0


def oriented_motion_matrices(context: FgapContext, tracks: Sequence[object], detections: Sequence[object]) -> Tuple[np.ndarray, np.ndarray]:
    track_boxes = [track.tlwh for track in tracks]
    det_boxes = [det.tlwh for det in detections]
    track_features = [track.feature for track in tracks]
    det_features = [det.feature for det in detections]
    if context.swapped:
        src_boxes, tgt_boxes = det_boxes, track_boxes
        src_features, tgt_features = det_features, track_features
    else:
        src_boxes, tgt_boxes = track_boxes, det_boxes
        src_features, tgt_features = track_features, det_features
    iou = np.zeros((len(src_boxes), len(tgt_boxes)), dtype=np.float64)
    cosine = np.zeros_like(iou)
    for src_idx, src_box in enumerate(src_boxes):
        for tgt_idx, tgt_box in enumerate(tgt_boxes):
            iou[src_idx, tgt_idx] = tlwh_iou(src_box, tgt_box)
            cosine[src_idx, tgt_idx] = raw_cosine(src_features[src_idx], tgt_features[tgt_idx])
    return iou, cosine


def with_iou_candidate_score(context: FgapContext, iou_matrix: np.ndarray, gamma_iou: float) -> FgapContext:
    iou_norm = minmax_normalize(np.asarray(iou_matrix, dtype=np.float64).reshape(-1)).reshape(iou_matrix.shape)
    return replace(context, candidate_score=np.asarray(context.candidate_score, dtype=np.float64) + float(gamma_iou) * iou_norm)


def selected_motion_stats(
    assignments: Sequence[Tuple[int, int]],
    iou_matrix: np.ndarray,
    cosine_matrix: np.ndarray,
    low_iou_threshold: float,
    low_raw_cosine_threshold: float,
) -> Dict[str, object]:
    if not assignments:
        return {
            "mean_selected_iou": 0.0,
            "min_selected_iou": 0.0,
            "low_iou_pair_count": 0,
            "mean_raw_cosine": 0.0,
            "min_raw_cosine": 0.0,
            "low_raw_cosine_pair_count": 0,
        }
    ious: List[float] = []
    cosines: List[float] = []
    for src_idx, tgt_idx in assignments:
        if 0 <= int(src_idx) < iou_matrix.shape[0] and 0 <= int(tgt_idx) < iou_matrix.shape[1]:
            ious.append(float(iou_matrix[int(src_idx), int(tgt_idx)]))
            cosines.append(float(cosine_matrix[int(src_idx), int(tgt_idx)]))
    if not ious:
        ious = [0.0]
        cosines = [0.0]
    return {
        "mean_selected_iou": float(np.mean(ious)),
        "min_selected_iou": float(np.min(ious)),
        "low_iou_pair_count": int(sum(value < low_iou_threshold for value in ious)),
        "mean_raw_cosine": float(np.mean(cosines)),
        "min_raw_cosine": float(np.min(cosines)),
        "low_raw_cosine_pair_count": int(sum(value < low_raw_cosine_threshold for value in cosines)),
    }


def motion_union_mask(context: FgapContext, base_mask: np.ndarray, iou_matrix: np.ndarray, k: int) -> np.ndarray:
    affinity_union = union_with_affinity_topk(context, base_mask, k)
    iou_union = topk_mask(iou_matrix, k)
    return np.asarray(affinity_union | iou_union, dtype=bool)
