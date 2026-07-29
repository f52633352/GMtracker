from typing import Dict, Tuple

import numpy as np

from experiments.fgap_stage11.fapmatcher_sg_sensitivity import assignment_from_score


def anchor_mask_from_policy(score: np.ndarray, mask: np.ndarray, policy: str) -> np.ndarray:
    anchors = np.zeros_like(mask, dtype=bool)
    diag_scores = np.asarray([score[i, i] for i in range(min(score.shape)) if mask[i, i]], dtype=np.float32)
    if diag_scores.size == 0:
        return anchors
    if policy == "top50":
        thr = np.quantile(diag_scores, 0.50)
    elif policy == "top75":
        thr = np.quantile(diag_scores, 0.25)
    elif policy == "top90":
        thr = np.quantile(diag_scores, 0.10)
    elif policy == "conf>0.1":
        thr = 0.1
    elif policy == "conf>0.2":
        thr = 0.2
    else:
        thr = 0.0
    for i in range(min(score.shape)):
        if mask[i, i] and score[i, i] >= thr:
            anchors[i, i] = True
    return anchors


def partition_and_match_loftr(cg, sens: Dict[str, object], cfg: Dict[str, object]) -> Dict[str, object]:
    mask = np.asarray(cg.candidate_mask, dtype=bool)
    score = np.asarray(sens["clean_score"], dtype=np.float32).copy()
    node_s = np.asarray(sens["node_sensitivity"], dtype=np.float32)
    if len(node_s):
        src_s = node_s[: len(cg.keypoints0)]
        tgt_s = node_s[len(cg.keypoints0) :]
        score += float(cfg.get("sensitivity_keep_weight", 1.0)) * (src_s[:, None] + tgt_s[None, :]) * 0.10
    score += float(cfg.get("patch_protect_weight", 0.25)) * np.asarray(cg.score_matrix, dtype=np.float32)
    if float(cfg.get("overlap_penalty", 0.0)):
        score -= float(cfg.get("overlap_penalty", 0.0)) * np.sum(mask, axis=0, keepdims=True) / max(1, mask.shape[0])
    score = np.where(mask, score, -1.0)
    anchors = anchor_mask_from_policy(np.asarray(cg.score_matrix), mask, str(cfg.get("anchor_policy", "top90")))

    expanded_total = max(1, int(np.sum(mask)))
    target = float(cfg.get("candidate_reduction_target", 0.25))
    keep_total = max(int(np.sum(anchors)), int(round(expanded_total * (1.0 - target))))
    keep_total = min(expanded_total, max(1, keep_total))
    keep = anchors.copy()
    remaining = keep_total - int(np.sum(keep))
    if remaining > 0:
        for idx in np.argsort(-score.reshape(-1), kind="mergesort"):
            i, j = divmod(int(idx), score.shape[1])
            if score[i, j] < 0:
                break
            if not keep[i, j]:
                keep[i, j] = True
                remaining -= 1
                if remaining <= 0:
                    break
    corrected = np.where(keep, score, 0.0)
    assignment = assignment_from_score(corrected, keep)
    full = max(1, len(cg.keypoints0) * len(cg.keypoints1))
    raw = max(1, min(len(cg.keypoints0), len(cg.keypoints1)))
    return {
        "assignment": assignment,
        "retained_mask": keep,
        "anchor_mask": anchors,
        "num_retained_candidates": int(np.sum(keep)),
        "num_anchors": int(np.sum(anchors)),
        "candidate_reduction_loftr_graph": float(1.0 - np.sum(keep) / expanded_total),
        "candidate_reduction_full_space": float(1.0 - np.sum(keep) / full),
        "candidate_reduction_raw_match_list": float(1.0 - np.sum(keep) / raw),
        "local_matching_success": True,
        "aggregation_success": True,
    }
