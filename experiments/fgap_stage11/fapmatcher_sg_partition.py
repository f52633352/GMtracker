from typing import Dict

import numpy as np

from experiments.fgap_stage11.fapmatcher_sg_sensitivity import assignment_from_score


def retained_mask_from_sensitivity(cg, sens, cfg: Dict[str, object]) -> np.ndarray:
    score = np.asarray(sens["clean_score"], dtype=np.float32).copy()
    mask = np.asarray(cg.candidate_mask, dtype=bool).copy()
    node_s = np.asarray(sens["node_sensitivity"], dtype=np.float32)
    edge_s = np.asarray(sens["edge_sensitivity"], dtype=np.float32)
    keep_weight = float(cfg.get("sensitivity_keep_weight", 1.0))
    target = float(cfg.get("candidate_reduction_target", 0.5))
    min_per = int(cfg.get("min_candidates_per_source", 1))
    patch_w = float(cfg.get("patch_protect_weight", 0.0))
    overlap_penalty = float(cfg.get("overlap_penalty", 0.0))
    corrected = score.copy()
    if len(node_s):
        src_s = node_s[: len(cg.keypoints0)]
        tgt_s = node_s[len(cg.keypoints0) :]
        corrected += keep_weight * (src_s[:, None] + tgt_s[None, :]) * 0.1
    if patch_w:
        corrected += patch_w * np.asarray(cg.score_matrix, dtype=np.float32)
    if overlap_penalty:
        col_density = np.sum(mask, axis=0, keepdims=True)
        corrected -= overlap_penalty * col_density / max(1, mask.shape[0])
    corrected = np.where(mask, corrected, -1.0)
    total = int(np.sum(mask))
    keep_total = max(len(cg.keypoints0) * min_per, int(round(total * (1.0 - target))))
    keep_total = min(total, max(1, keep_total))
    keep = np.zeros_like(mask, dtype=bool)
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


def local_match_and_aggregate(cg, sens, cfg: Dict[str, object]):
    keep = retained_mask_from_sensitivity(cg, sens, cfg)
    score = np.where(keep, sens["clean_score"], 0.0)
    assignment = assignment_from_score(score, keep)
    full = max(1, len(cg.keypoints0) * len(cg.keypoints1))
    cand_red = float(1.0 - np.sum(keep) / full)
    return {
        "retained_mask": keep,
        "assignment": assignment,
        "candidate_reduction": cand_red,
        "num_retained_candidates": int(np.sum(keep)),
        "aggregation_success": True,
        "local_matching_success": True,
    }


def config_grid():
    configs = []
    for graph_type in ["SG-matches-only", "SG-expanded", "SG-confidence", "SG-hybrid"]:
        for k in ([0] if graph_type == "SG-matches-only" else [2, 4, 8]):
            for target in [0.25, 0.40, 0.50, 0.65, 0.75]:
                for min_per in [1, 2, 4]:
                    configs.append(
                        {
                            "graph_type": graph_type,
                            "expansion_k": k,
                            "candidate_reduction_target": target,
                            "min_candidates_per_source": min_per,
                            "sensitivity_keep_weight": 1.0,
                            "edge_sensitivity_weight": 1.0,
                            "patch_protect_weight": 0.25,
                            "overlap_penalty": 0.1,
                            "aggregation": "highest_corrected_score",
                        }
                    )
    return configs


def select_auc(rows):
    valid = [r for r in rows if float(r.get("Cand.Red.", 0.0)) >= 0.25]
    return max(valid, key=lambda r: (float(r["AUC@20"]), float(r["AUC@10"]), float(r["AUC@5"]), float(r["P"]), float(r["MS"]), float(r["Cand.Red."])))


def select_balanced(rows):
    valid = [r for r in rows if float(r.get("Cand.Red.", 0.0)) >= 0.25]
    return max(valid, key=lambda r: (float(r["AUC@20"]), float(r["P"]) + float(r["MS"]), float(r["Cand.Red."])))
