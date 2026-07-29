from typing import Dict, Iterable, List, Tuple

import numpy as np

from experiments.fgap_stage11.fapmatcher_sg_expanded_graph import (
    _sg_confidence_matrix,
    build_expanded_candidate_graph,
)
from experiments.fgap_stage11.fapmatcher_sg_sensitivity import assignment_from_score


def sg_confidence_matrix_for_graph(cg, superglue_npz_dir: str) -> np.ndarray:
    return _sg_confidence_matrix(superglue_npz_dir, cg.pair_id, cg.keypoints0, cg.keypoints1)


def anchor_mask_from_policy(cg, sg_conf: np.ndarray, policy: str) -> np.ndarray:
    sg_mask = sg_conf > 0
    anchors = np.zeros_like(sg_mask, dtype=bool)
    vals = sg_conf[sg_mask]
    if vals.size == 0:
        return anchors
    if policy == "top50":
        q = np.quantile(vals, 0.50)
        anchors = sg_mask & (sg_conf >= q)
    elif policy == "top75":
        q = np.quantile(vals, 0.25)
        anchors = sg_mask & (sg_conf >= q)
    elif policy == "top90":
        q = np.quantile(vals, 0.10)
        anchors = sg_mask & (sg_conf >= q)
    elif policy == "conf>0.1":
        anchors = sg_mask & (sg_conf > 0.1)
    elif policy == "conf>0.2":
        anchors = sg_mask & (sg_conf > 0.2)
    elif policy == "conf>0.3":
        anchors = sg_mask & (sg_conf > 0.3)
    elif policy == "sg_matches_only_fapmatcher_selected":
        anchors = sg_mask.copy()
    else:
        raise ValueError(f"Unknown anchor policy: {policy}")
    return anchors & np.asarray(cg.candidate_mask, dtype=bool)


def anchor_assignment(anchor_mask: np.ndarray, score: np.ndarray) -> np.ndarray:
    return assignment_from_score(np.where(anchor_mask, score, 0.0), anchor_mask)


def anchor_first_assignment(score: np.ndarray, keep: np.ndarray, anchor_mask: np.ndarray, alternative_min_score: float = 0.995) -> np.ndarray:
    pairs: List[Tuple[int, int]] = []
    used_s, used_t = set(), set()
    anchor_pairs = anchor_assignment(anchor_mask & keep, score)
    for i, j in anchor_pairs:
        pairs.append((int(i), int(j)))
        used_s.add(int(i))
        used_t.add(int(j))
    alt_score = np.where(keep & ~anchor_mask, score, -1.0)
    for idx in np.argsort(-alt_score.reshape(-1), kind="mergesort"):
        i, j = divmod(int(idx), alt_score.shape[1])
        if alt_score[i, j] < alternative_min_score:
            break
        if i in used_s or j in used_t:
            continue
        pairs.append((i, j))
        used_s.add(i)
        used_t.add(j)
    return np.asarray(sorted(pairs), dtype=np.int64)


def retained_anchor_mask(cg, sens, sg_conf: np.ndarray, cfg: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = np.asarray(cg.candidate_mask, dtype=bool)
    anchor_policy = str(cfg.get("anchor_policy", "top75"))
    anchors = anchor_mask_from_policy(cg, sg_conf, anchor_policy)
    score = np.asarray(sens["clean_score"], dtype=np.float32).copy()
    node_s = np.asarray(sens["node_sensitivity"], dtype=np.float32)
    if len(node_s):
        src_s = node_s[: len(cg.keypoints0)]
        tgt_s = node_s[len(cg.keypoints0) :]
        score += float(cfg.get("sensitivity_keep_weight", 1.0)) * (src_s[:, None] + tgt_s[None, :]) * 0.10
    score += float(cfg.get("patch_protect_weight", 0.25)) * np.asarray(cg.score_matrix, dtype=np.float32)
    overlap_penalty = float(cfg.get("overlap_penalty", 0.1))
    if overlap_penalty:
        score -= overlap_penalty * np.sum(mask, axis=0, keepdims=True) / max(1, mask.shape[0])

    # Penalize alternatives that directly conflict with protected anchors. This keeps strong
    # SG anchors stable while allowing non-conflicting expanded candidates to survive.
    conflict_penalty = float(cfg.get("alternative_conflict_penalty", 0.5))
    if conflict_penalty and np.any(anchors):
        anchor_src = np.any(anchors, axis=1, keepdims=True)
        anchor_tgt = np.any(anchors, axis=0, keepdims=True)
        conflict = (anchor_src | anchor_tgt) & ~anchors
        score = np.where(conflict, score - conflict_penalty, score)
    score = np.where(mask, score, -1.0)

    expanded_total = max(1, int(np.sum(mask)))
    target = float(cfg.get("candidate_reduction_target_expanded", 0.25))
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
    return keep, anchors, score


def local_match_anchor_preserving(cg, sens, sg_conf: np.ndarray, cfg: Dict[str, object]):
    keep, anchors, corrected = retained_anchor_mask(cg, sens, sg_conf, cfg)
    assignment = anchor_first_assignment(
        corrected,
        keep,
        anchors,
        alternative_min_score=float(cfg.get("alternative_assignment_min_score", 0.995)),
    )
    full = max(1, len(cg.keypoints0) * len(cg.keypoints1))
    expanded = max(1, int(np.sum(cg.candidate_mask)))
    sg_count = max(1, int(np.sum(sg_conf > 0)))
    retained = int(np.sum(keep))
    return {
        "retained_mask": keep,
        "anchor_mask": anchors,
        "corrected_score": corrected,
        "assignment": assignment,
        "num_anchors": int(np.sum(anchors)),
        "num_retained_candidates": retained,
        "candidate_reduction_full_space": float(1.0 - retained / full),
        "candidate_reduction_sg_match_space": float(1.0 - retained / sg_count),
        "candidate_reduction_expanded_graph": float(1.0 - retained / expanded),
        "local_matching_success": True,
        "aggregation_success": True,
    }


def anchor_config_grid() -> List[Dict[str, object]]:
    configs: List[Dict[str, object]] = []
    for graph_type in [
        "SG+spatial-neighborhood expansion",
        "SG+descriptor-top-k",
        "SG+low-confidence expansion",
    ]:
        for k in [2, 4, 8]:
            for policy in ["top75", "top90", "conf>0.2", "sg_matches_only_fapmatcher_selected"]:
                for target in [0.10, 0.20, 0.25, 0.40, 0.50]:
                    for penalty in [0.25, 0.5, 1.0]:
                        configs.append(
                            {
                                "graph_type": graph_type,
                                "expansion_k": k,
                                "anchor_policy": policy,
                                "candidate_reduction_target_expanded": target,
                                "alternative_conflict_penalty": penalty,
                                "sensitivity_keep_weight": 1.0,
                                "patch_protect_weight": 0.25,
                                "overlap_penalty": 0.1,
                                "aggregation": "anchor-first highest corrected score",
                            }
                        )
    return configs


def build_anchor_graph(pair_id: str, descriptor_npz_dir: str, superglue_npz_dir: str, cfg: Dict[str, object]):
    graph_type = str(cfg.get("graph_type", "SG+spatial-neighborhood expansion"))
    if graph_type == "SG+hybrid expansion":
        graph_type = "SG+spatial-neighborhood expansion"
    return build_expanded_candidate_graph(
        pair_id,
        descriptor_npz_dir,
        superglue_npz_dir,
        graph_type=graph_type,
        expansion_k=int(cfg.get("expansion_k", 4)),
        max_keypoints=256,
        low_confidence_percent=float(cfg.get("low_confidence_percent", 0.10)),
    )


def select_anchor_auc(rows: Iterable[Dict[str, object]]) -> Dict[str, object]:
    valid = [r for r in rows if float(r.get("Cand.Red.Expanded", 0.0)) > 0.0]
    if not valid:
        valid = list(rows)
    return max(valid, key=lambda r: (float(r["AUC@20"]), float(r["P"]), float(r["MS"]), float(r.get("Cand.Red.Expanded", 0.0))))


def select_anchor_balanced(rows: Iterable[Dict[str, object]]) -> Dict[str, object]:
    valid = [r for r in rows if float(r.get("Cand.Red.Expanded", 0.0)) > 0.0]
    if not valid:
        valid = list(rows)
    return max(valid, key=lambda r: (float(r["AUC@20"]), float(r["P"]) + float(r["MS"]), float(r.get("Cand.Red.Expanded", 0.0))))
