from typing import Dict

import numpy as np

from experiments.fgap_stage11.fapmatcher_sg_sensitivity import assignment_from_score


def _preserve_high_confidence_mask(score: np.ndarray, candidate_mask: np.ndarray, policy: str) -> np.ndarray:
    keep = np.zeros_like(candidate_mask, dtype=bool)
    if policy == "top50":
        frac = 0.50
    elif policy == "top75":
        frac = 0.75
    elif policy == "threshold0.2":
        keep = candidate_mask & (score >= 0.2)
        return keep
    elif policy == "threshold0.1":
        keep = candidate_mask & (score >= 0.1)
        return keep
    else:
        return keep
    vals = np.where(candidate_mask, score, -1.0).reshape(-1)
    total = int(np.sum(candidate_mask))
    n = max(1, int(round(total * frac)))
    for idx in np.argsort(-vals, kind="mergesort")[:n]:
        if vals[int(idx)] < 0:
            break
        i, j = divmod(int(idx), candidate_mask.shape[1])
        keep[i, j] = True
    return keep


def retained_mask_expanded(cg, sens, cfg: Dict[str, object]) -> np.ndarray:
    base_score = np.asarray(sens["clean_score"], dtype=np.float32)
    mask = np.asarray(cg.candidate_mask, dtype=bool)
    corrected = base_score.copy()
    node_s = np.asarray(sens["node_sensitivity"], dtype=np.float32)
    keep_weight = float(cfg.get("sensitivity_keep_weight", 1.0))
    patch_w = float(cfg.get("patch_protect_weight", 0.0))
    overlap_penalty = float(cfg.get("overlap_penalty", 0.0))
    if len(node_s):
        src_s = node_s[: len(cg.keypoints0)]
        tgt_s = node_s[len(cg.keypoints0) :]
        corrected += keep_weight * (src_s[:, None] + tgt_s[None, :]) * 0.12
    if patch_w:
        corrected += patch_w * np.asarray(cg.score_matrix, dtype=np.float32)
    if overlap_penalty:
        col_density = np.sum(mask, axis=0, keepdims=True)
        corrected -= overlap_penalty * col_density / max(1, mask.shape[0])
    corrected = np.where(mask, corrected, -1.0)

    expanded_total = int(np.sum(mask))
    target = float(cfg.get("candidate_reduction_target_expanded", cfg.get("candidate_reduction_target", 0.5)))
    min_per = int(cfg.get("min_candidates_per_source", 1))
    keep_total = max(len(cg.keypoints0) * min_per, int(round(expanded_total * (1.0 - target))))
    keep_total = min(expanded_total, max(1, keep_total))
    keep = _preserve_high_confidence_mask(
        np.asarray(cg.score_matrix, dtype=np.float32),
        mask,
        str(cfg.get("minimum_preserved_sg_matches", "threshold0.1")),
    )
    for i in range(mask.shape[0]):
        cand = np.where(mask[i])[0]
        if len(cand) == 0:
            continue
        order = cand[np.argsort(-corrected[i, cand], kind="mergesort")[: min(min_per, len(cand))]]
        keep[i, order] = True

    remaining = keep_total - int(np.sum(keep))
    if remaining > 0:
        flat_order = np.argsort(-corrected.reshape(-1), kind="mergesort")
        for idx in flat_order:
            i, j = divmod(int(idx), mask.shape[1])
            if corrected[i, j] < 0:
                break
            if not keep[i, j]:
                keep[i, j] = True
                remaining -= 1
                if remaining <= 0:
                    break
    return keep


def local_match_and_aggregate_expanded(cg, sens, cfg: Dict[str, object], sg_match_count: int):
    keep = retained_mask_expanded(cg, sens, cfg)
    score = np.where(keep, sens["clean_score"], 0.0)
    assignment = assignment_from_score(score, keep)
    full = max(1, len(cg.keypoints0) * len(cg.keypoints1))
    expanded = max(1, int(np.sum(cg.candidate_mask)))
    sg_match_count = max(1, int(sg_match_count))
    retained = int(np.sum(keep))
    return {
        "retained_mask": keep,
        "assignment": assignment,
        "num_retained_candidates": retained,
        "candidate_reduction_full_space": float(1.0 - retained / full),
        "candidate_reduction_expanded_graph": float(1.0 - retained / expanded),
        "candidate_reduction_sg_match_space": float(1.0 - retained / sg_match_count),
        "local_matching_success": True,
        "aggregation_success": True,
    }


def expanded_config_grid():
    graph_types = [
        "SG+descriptor-top-k",
        "SG+mutual-neighbor alternatives",
        "SG+low-confidence expansion",
        "SG+spatial-neighborhood expansion",
    ]
    configs = []
    for graph_type in graph_types:
        for k in [2, 4, 8, 16]:
            for target in [0.25, 0.40, 0.50, 0.65, 0.75]:
                for preserve in ["top50", "top75", "threshold0.2", "threshold0.1"]:
                    configs.append(
                        {
                            "graph_type": graph_type,
                            "expansion_k": k,
                            "candidate_reduction_target_expanded": target,
                            "min_candidates_per_source": 1,
                            "minimum_preserved_sg_matches": preserve,
                            "sensitivity_keep_weight": 1.0,
                            "edge_sensitivity_weight": 1.0,
                            "patch_protect_weight": 0.25,
                            "overlap_penalty": 0.1,
                            "aggregation": "highest_corrected_score",
                        }
                    )
    return configs


def select_expanded_auc(rows):
    valid = [r for r in rows if float(r.get("Cand.Red.Expanded", 0.0)) >= 0.25]
    if not valid:
        valid = rows
    return max(valid, key=lambda r: (float(r["AUC@20"]), float(r["AUC@10"]), float(r["P"]), float(r["MS"]), float(r.get("Cand.Red.Expanded", 0.0))))


def select_expanded_balanced(rows):
    valid = [r for r in rows if float(r.get("Cand.Red.Expanded", 0.0)) >= 0.25]
    if not valid:
        valid = rows
    return max(valid, key=lambda r: (float(r["AUC@20"]), float(r["P"]) + float(r["MS"]), float(r.get("Cand.Red.Expanded", 0.0))))
