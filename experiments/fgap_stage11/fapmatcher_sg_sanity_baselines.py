import random
from typing import Dict, Iterable, List, Tuple

import numpy as np

from experiments.fgap_stage11.fapmatcher_sg_eval import metric_for_assignment, summarize
from experiments.fgap_stage11.superglue_candidate_graph import build_candidate_graph


def _sg_assignment(cg) -> np.ndarray:
    return np.asarray(cg.candidates, dtype=np.int64).reshape(-1, 2)


def _descriptor_scores(cg, pairs: np.ndarray) -> np.ndarray:
    sim = np.asarray(cg.descriptors0, dtype=np.float32) @ np.asarray(cg.descriptors1, dtype=np.float32).T
    return np.asarray([sim[int(i), int(j)] for i, j in pairs], dtype=np.float32)


def _spatial_uniform_order(cg, pairs: np.ndarray) -> List[int]:
    if len(pairs) == 0:
        return []
    pts = cg.keypoints0[pairs[:, 0]]
    center = np.mean(pts, axis=0)
    quadrants = ((pts[:, 0] > center[0]).astype(int) * 2 + (pts[:, 1] > center[1]).astype(int)).astype(int)
    order = []
    remaining = set(range(len(pairs)))
    while remaining:
        for q in range(4):
            cand = [i for i in remaining if quadrants[i] == q]
            if cand:
                idx = cand[0]
                order.append(idx)
                remaining.remove(idx)
        if not order and remaining:
            idx = min(remaining)
            order.append(idx)
            remaining.remove(idx)
    return order


def prune_assignment(cg, method: str, keep_count: int, seed: int = 0) -> np.ndarray:
    pairs = _sg_assignment(cg)
    keep_count = min(int(keep_count), len(pairs))
    if keep_count <= 0:
        return np.zeros((0, 2), dtype=np.int64)
    if method == "superglue_all":
        return pairs
    if method == "confidence_top_p":
        scores = np.asarray(cg.candidate_scores, dtype=np.float32)
        order = np.argsort(-scores, kind="mergesort")
    elif method == "descriptor_top_p":
        order = np.argsort(-_descriptor_scores(cg, pairs), kind="mergesort")
    elif method == "random":
        rng = random.Random(int(seed))
        order = list(range(len(pairs)))
        rng.shuffle(order)
        order = np.asarray(order, dtype=np.int64)
    elif method == "spatial_uniform":
        order = np.asarray(_spatial_uniform_order(cg, pairs), dtype=np.int64)
    else:
        raise ValueError(method)
    return pairs[order[:keep_count]]


def evaluate_pruning_baseline(args, ids: Iterable[str], keep_counts: Dict[str, int], method: str, convention, meta_by_pair, seed: int = 0):
    rows = []
    for pid in ids:
        cg = build_candidate_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, "SG-matches-only", 0, max_keypoints=256)
        keep = int(keep_counts.get(pid, len(cg.candidates)))
        assignment = prune_assignment(cg, method, keep, seed=seed)
        metric = metric_for_assignment(cg, assignment, meta_by_pair[pid], args.image_root, args.superglue_root, convention)
        full = max(1, len(cg.keypoints0) * len(cg.keypoints1))
        rows.append(
            {
                "pair_id": pid,
                "method": method if method != "random" else f"random_seed_{seed}",
                "num_matches": metric["num_matches"],
                "num_inliers": metric["num_inliers"],
                "precision": metric["precision"],
                "matching_score": metric["matching_score"],
                "pose_error_R": metric["pose_error_R"],
                "pose_error_t": metric["pose_error_t"],
                "pose_error_max": metric["pose_error_max"],
                "metric_status": metric["metric_status"],
                "retained_matches": int(len(assignment)),
                "candidate_reduction": float(1.0 - len(assignment) / full),
            }
        )
    summary = summarize(rows, args.superglue_root)
    summary["method"] = method if method != "random" else f"random_seed_{seed}"
    summary["Cand.Red."] = float(np.mean([r["candidate_reduction"] for r in rows])) if rows else 0.0
    summary["mean_retained_matches"] = float(np.mean([r["retained_matches"] for r in rows])) if rows else 0.0
    return rows, summary


def random_mean_std(summaries: List[Dict[str, object]]) -> Dict[str, object]:
    out = {"method": "random_pruning_mean_std", "num_seeds": len(summaries)}
    for key in ["AUC@5", "AUC@10", "AUC@20", "P", "MS", "Cand.Red."]:
        vals = [float(s[key]) for s in summaries]
        out[f"{key}_mean"] = float(np.mean(vals)) if vals else 0.0
        out[f"{key}_std"] = float(np.std(vals)) if vals else 0.0
    return out
