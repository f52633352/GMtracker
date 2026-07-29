import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from experiments.fgap_stage4.scannet_mini_adapter import (
    assign_with_mask,
    budgeted_sensitivity_from_affinity,
    minmax_normalize,
)
from experiments.fgap_stage4.scannet_pose_metrics import (
    ScanNetPairMeta,
    evaluate_correspondences,
    pair_id_from_names,
    scale_intrinsics,
)


@dataclass
class ScanNetMetricCase:
    pair_id: str
    image0: str
    image1: str
    keypoints0: np.ndarray
    keypoints1: np.ndarray
    descriptors0: np.ndarray
    descriptors1: np.ndarray
    scores0: np.ndarray
    scores1: np.ndarray
    matches0: np.ndarray
    match_confidence: np.ndarray
    K0: np.ndarray
    K1: np.ndarray
    T_0to1: np.ndarray


def stable_seed(*parts: object) -> int:
    text = "::".join(str(part) for part in parts)
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)) % (2**32 - 1)


def safe_l2_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    denom = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(denom, 1e-12)


def load_metric_case(meta: ScanNetPairMeta, descriptor_npz_dir: str, max_keypoints: int) -> ScanNetMetricCase:
    pair_id = pair_id_from_names(meta.image0, meta.image1)
    npz_path = os.path.join(descriptor_npz_dir, f"{pair_id}.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(npz_path)
    with np.load(npz_path, allow_pickle=False) as data:
        k0 = np.asarray(data["keypoints0"], dtype=np.float64)
        k1 = np.asarray(data["keypoints1"], dtype=np.float64)
        d0 = np.asarray(data["descriptors0"], dtype=np.float64)
        d1 = np.asarray(data["descriptors1"], dtype=np.float64)
        if d0.shape[0] != k0.shape[0] and d0.shape[1] == k0.shape[0]:
            d0 = d0.T
        if d1.shape[0] != k1.shape[0] and d1.shape[1] == k1.shape[0]:
            d1 = d1.T
        s0 = np.asarray(data["scores0"], dtype=np.float64) if "scores0" in data else np.ones((k0.shape[0],), dtype=np.float64)
        s1 = np.asarray(data["scores1"], dtype=np.float64) if "scores1" in data else np.ones((k1.shape[0],), dtype=np.float64)
        matches0 = np.asarray(data["matches0"] if "matches0" in data else data["matches"], dtype=np.int64).reshape(-1)
        conf = np.asarray(
            data["matching_scores0"] if "matching_scores0" in data else data["match_confidence"],
            dtype=np.float64,
        ).reshape(-1)
        scales0 = np.asarray(data["scales0"], dtype=np.float64) if "scales0" in data else np.ones((2,), dtype=np.float64)
        scales1 = np.asarray(data["scales1"], dtype=np.float64) if "scales1" in data else np.ones((2,), dtype=np.float64)

    idx0 = select_indices(s0, max_keypoints)
    idx1 = select_indices(s1, max_keypoints)
    old1_to_new = {int(old): int(new) for new, old in enumerate(idx1)}
    filtered_matches = np.full((len(idx0),), -1, dtype=np.int64)
    filtered_conf = np.zeros((len(idx0),), dtype=np.float64)
    for new_src, old_src in enumerate(idx0):
        old_tgt = int(matches0[int(old_src)]) if int(old_src) < len(matches0) else -1
        if old_tgt in old1_to_new:
            filtered_matches[int(new_src)] = old1_to_new[old_tgt]
            filtered_conf[int(new_src)] = float(conf[int(old_src)]) if int(old_src) < len(conf) else 0.0

    return ScanNetMetricCase(
        pair_id=pair_id,
        image0=meta.image0,
        image1=meta.image1,
        keypoints0=k0[idx0],
        keypoints1=k1[idx1],
        descriptors0=safe_l2_normalize(d0[idx0]),
        descriptors1=safe_l2_normalize(d1[idx1]),
        scores0=s0[idx0],
        scores1=s1[idx1],
        matches0=filtered_matches,
        match_confidence=filtered_conf,
        K0=scale_intrinsics(meta.K0, scales0),
        K1=scale_intrinsics(meta.K1, scales1),
        T_0to1=meta.T_0to1,
    )


def select_indices(scores: np.ndarray, max_keypoints: int) -> np.ndarray:
    n = len(scores)
    if n <= max_keypoints:
        return np.arange(n, dtype=np.int64)
    return np.sort(np.argsort(-scores, kind="mergesort")[: int(max_keypoints)]).astype(np.int64)


def descriptor_affinity(case: ScanNetMetricCase) -> np.ndarray:
    return np.asarray(case.descriptors0 @ case.descriptors1.T, dtype=np.float64)


def topk_mask(score: np.ndarray, k: int) -> np.ndarray:
    n0, n1 = score.shape
    mask = np.zeros((n0, n1), dtype=bool)
    if n0 == 0 or n1 == 0:
        return mask
    kr = max(1, min(int(k), n1))
    kc = max(1, min(int(k), n0))
    for i in range(n0):
        mask[i, np.argsort(-score[i], kind="mergesort")[:kr]] = True
    for j in range(n1):
        mask[np.argsort(-score[:, j], kind="mergesort")[:kc], j] = True
    return mask


def random_mask(shape: Tuple[int, int], k: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return topk_mask(rng.uniform(size=shape), k)


def superglue_confidence_matrix(case: ScanNetMetricCase) -> np.ndarray:
    mat = np.zeros((case.keypoints0.shape[0], case.keypoints1.shape[0]), dtype=np.float64)
    for i, j in enumerate(case.matches0):
        if 0 <= int(j) < mat.shape[1]:
            mat[int(i), int(j)] = float(case.match_confidence[int(i)])
    return mat


def coordinate_geometry_score(case: ScanNetMetricCase) -> np.ndarray:
    if len(case.keypoints0) == 0 or len(case.keypoints1) == 0:
        return np.zeros((len(case.keypoints0), len(case.keypoints1)), dtype=np.float64)
    p0 = case.keypoints0[:, None, :]
    p1 = case.keypoints1[None, :, :]
    dist = np.linalg.norm(p0 - p1, axis=2)
    return 1.0 - minmax_normalize(dist)


def patch_correct_score(score: np.ndarray, protect: np.ndarray, case: ScanNetMetricCase, rho: float, eta: float) -> np.ndarray:
    if score.size == 0:
        return score
    p = minmax_normalize(score)
    pts0 = case.keypoints0
    pts1 = case.keypoints1
    d0 = np.linalg.norm(pts0[:, None, :] - pts0[None, :, :], axis=2) if len(pts0) else np.zeros((0, 0))
    d1 = np.linalg.norm(pts1[:, None, :] - pts1[None, :, :], axis=2) if len(pts1) else np.zeros((0, 0))
    O0 = 1.0 - minmax_normalize(d0) if d0.size else d0
    O1 = 1.0 - minmax_normalize(d1) if d1.size else d1
    if O0.size:
        np.fill_diagonal(O0, 0.0)
    if O1.size:
        np.fill_diagonal(O1, 0.0)
    overlap_t = p @ O1 if O1.size else np.zeros_like(p)
    overlap_s = O0 @ p if O0.size else np.zeros_like(p)
    overlap = minmax_normalize(overlap_t + overlap_s)
    return score + float(rho) * minmax_normalize(protect) - float(eta) * overlap


def fap_score(
    case: ScanNetMetricCase,
    alpha: float,
    beta: float,
    gamma: float,
    delta: float,
    patch_enabled: bool,
    rho: float,
    eta: float,
) -> np.ndarray:
    affinity = descriptor_affinity(case)
    aff = minmax_normalize(affinity)
    src_sens, tgt_sens = budgeted_sensitivity_from_affinity(aff, probe_budget_nodes=8)
    sens = 0.5 * src_sens[:, None] + 0.5 * tgt_sens[None, :]
    geom = coordinate_geometry_score(case)
    sg = superglue_confidence_matrix(case)
    score = float(alpha) * aff + float(beta) * sens + float(gamma) * geom + float(delta) * minmax_normalize(sg)
    if patch_enabled:
        score = patch_correct_score(score, sg, case, rho=rho, eta=eta)
    return score


def correspondences_from_assignment(case: ScanNetMetricCase, assignment: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if assignment.size == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    pairs = np.asarray(assignment, dtype=np.int64)
    valid = (pairs[:, 0] >= 0) & (pairs[:, 0] < len(case.keypoints0)) & (pairs[:, 1] >= 0) & (pairs[:, 1] < len(case.keypoints1))
    pairs = pairs[valid]
    return case.keypoints0[pairs[:, 0]], case.keypoints1[pairs[:, 1]]


def correspondences_from_matches0(case: ScanNetMetricCase, threshold: float, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, int]:
    pairs = []
    for i, j in enumerate(case.matches0):
        if int(j) < 0:
            continue
        if float(case.match_confidence[int(i)]) < float(threshold):
            continue
        if mask is not None and not bool(mask[int(i), int(j)]):
            continue
        pairs.append((int(i), int(j)))
    if not pairs:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64), 0
    arr = np.asarray(pairs, dtype=np.int64)
    return case.keypoints0[arr[:, 0]], case.keypoints1[arr[:, 1]], len(pairs)


def evaluate_method(case: ScanNetMetricCase, method: str, params: Dict[str, object], split: str) -> Dict[str, object]:
    k = int(params.get("k", 2))
    conf_thr = float(params.get("confidence_threshold", 0.0))
    affinity = descriptor_affinity(case)
    n0, n1 = affinity.shape
    candidate_before = max(1, n0 * n1)
    alpha = float(params.get("alpha", 1.0))
    beta = float(params.get("beta", 0.5))
    gamma = float(params.get("gamma", 0.0))
    delta = float(params.get("delta", 1.0))
    patch_enabled = bool(params.get("patch_enabled", False))
    rho = float(params.get("rho_protect", 0.10))
    eta = float(params.get("eta_overlap", 0.10))

    if method == "superglue_baseline":
        mk0, mk1, retained = correspondences_from_matches0(case, conf_thr, mask=None)
        candidate_after = int(retained)
    elif method == "full_descriptor_matching":
        mask = np.ones_like(affinity, dtype=bool)
        assignment = assign_with_mask(affinity, mask)
        mk0, mk1 = correspondences_from_assignment(case, assignment)
        candidate_after = candidate_before
    elif method == "random_topk":
        mask = random_mask(affinity.shape, k, seed=stable_seed(case.pair_id, method, k))
        assignment = assign_with_mask(affinity, mask)
        mk0, mk1 = correspondences_from_assignment(case, assignment)
        candidate_after = int(mask.sum())
    elif method == "affinity_topk":
        mask = topk_mask(minmax_normalize(affinity), k)
        assignment = assign_with_mask(affinity, mask)
        mk0, mk1 = correspondences_from_assignment(case, assignment)
        candidate_after = int(mask.sum())
    elif method == "fapmatcher":
        score = fap_score(case, alpha, beta, gamma, delta, patch_enabled, rho, eta)
        mask = topk_mask(score, k)
        assignment = assign_with_mask(score, mask)
        mk0, mk1 = correspondences_from_assignment(case, assignment)
        candidate_after = int(mask.sum())
    elif method == "fapmatcher_superglue_filter":
        score = fap_score(case, alpha, beta, gamma, delta, patch_enabled, rho, eta)
        mask = topk_mask(score, k)
        mk0, mk1, retained = correspondences_from_matches0(case, conf_thr, mask=mask)
        candidate_after = int(mask.sum())
    else:
        raise ValueError(f"Unknown method: {method}")

    metrics = evaluate_correspondences(mk0, mk1, case.K0, case.K1, case.T_0to1, total_keypoints0=n0)
    out = {
        "pair_id": case.pair_id,
        "method": method,
        "split": split,
        "max_keypoints": params.get("max_keypoints"),
        "k": k,
        "confidence_threshold": conf_thr,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "delta": delta,
        "patch_enabled": patch_enabled,
        "num_keypoints0": n0,
        "num_keypoints1": n1,
        "candidate_reduction": float(1.0 - candidate_after / candidate_before),
    }
    out.update(metrics)
    return out


def summarize_method(rows: Sequence[Dict[str, object]], method_name: str) -> Dict[str, object]:
    from experiments.fgap_stage4.scannet_pose_metrics import mean_finite, pose_auc

    errors = [float(row["pose_error_max"]) for row in rows]
    auc5, auc10, auc20 = [100.0 * x for x in pose_auc(errors, [5, 10, 20])]
    return {
        "method": method_name,
        "num_pairs": len(rows),
        "AUC_5": auc5,
        "AUC_10": auc10,
        "AUC_20": auc20,
        "MatchPrecision": 100.0 * mean_finite(row["precision"] for row in rows),
        "MatchingScore": 100.0 * mean_finite(row["matching_score"] for row in rows),
        "CandidateReduction": 100.0 * mean_finite(row["candidate_reduction"] for row in rows),
        "mean_num_matches": mean_finite(row["num_matches"] for row in rows),
        "success_pairs": int(sum(str(row["metric_status"]) == "ok" for row in rows)),
        "metric_status": "ok" if rows else "not_run",
        "metric_notes": "",
    }

