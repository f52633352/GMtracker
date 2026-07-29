from typing import Dict, Tuple

import numpy as np

from experiments.fgap_stage1.sensitivity_metrics import minmax_normalize
from experiments.fgap_stage2.mot_pairwise_dataset import bbox_iou_matrix


def _square_iou(boxes: np.ndarray) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    return np.asarray(bbox_iou_matrix(arr, arr), dtype=np.float64)


def normalized_probability(score: np.ndarray) -> np.ndarray:
    arr = np.asarray(score, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    out = minmax_normalize(arr.reshape(-1)).reshape(arr.shape)
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)


def overlap_penalty_matrix(p_keep: np.ndarray, source_overlap: np.ndarray, target_overlap: np.ndarray) -> np.ndarray:
    p = np.asarray(p_keep, dtype=np.float64)
    osrc = np.asarray(source_overlap, dtype=np.float64)
    otgt = np.asarray(target_overlap, dtype=np.float64)
    if p.size == 0:
        return p.copy()
    src = osrc.copy()
    tgt = otgt.copy()
    if src.shape[0] == src.shape[1]:
        np.fill_diagonal(src, 0.0)
    if tgt.shape[0] == tgt.shape[1]:
        np.fill_diagonal(tgt, 0.0)
    row_redundancy = p @ tgt if tgt.shape[0] == p.shape[1] else np.zeros_like(p)
    col_redundancy = src @ p if src.shape[0] == p.shape[0] else np.zeros_like(p)
    penalty = row_redundancy + col_redundancy
    return normalized_probability(penalty)


def patch_correct_score(
    base,
    score: np.ndarray,
    src_bboxes: np.ndarray,
    tgt_bboxes: np.ndarray,
    rho_protect: float = 0.25,
    eta_overlap: float = 0.10,
) -> Tuple[np.ndarray, Dict[str, float]]:
    raw_score = np.asarray(score, dtype=np.float64)
    p_keep = normalized_probability(raw_score)
    protect = normalized_probability(base.score_map)
    src_overlap = _square_iou(src_bboxes)
    tgt_overlap = _square_iou(tgt_bboxes)
    penalty = overlap_penalty_matrix(p_keep, src_overlap, tgt_overlap)
    corrected = raw_score + float(rho_protect) * protect - float(eta_overlap) * penalty
    corrected = np.nan_to_num(corrected, nan=0.0, posinf=0.0, neginf=0.0)
    before = float(np.mean(p_keep * penalty)) if penalty.size else 0.0
    after_p = normalized_probability(corrected)
    after_penalty = overlap_penalty_matrix(after_p, src_overlap, tgt_overlap)
    after = float(np.mean(after_p * after_penalty)) if after_penalty.size else 0.0
    details = {
        "overlap_score_before": before,
        "overlap_score_after": after,
        "mean_protect": float(np.mean(protect)) if protect.size else 0.0,
        "mean_overlap_penalty": float(np.mean(penalty)) if penalty.size else 0.0,
        "rho_protect": float(rho_protect),
        "eta_overlap": float(eta_overlap),
    }
    return corrected, details
