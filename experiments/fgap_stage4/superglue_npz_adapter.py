import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.fgap_stage4.scannet_mini_adapter import (
    assignment_agreement,
    assign_with_mask,
    candidate_mask,
    descriptor_affinity,
    gt_metrics,
    gt_retention,
    safe_l2_normalize,
)


@dataclass
class SuperGlueMiniCase:
    pair_id: str
    source_file: str
    keypoints0: np.ndarray
    keypoints1: np.ndarray
    features0: np.ndarray
    features1: np.ndarray
    scores0: np.ndarray
    scores1: np.ndarray
    matches0: Optional[np.ndarray]
    feature_mode: str
    gt_available: bool


def _matches0_from_npz(data: np.lib.npyio.NpzFile, n0: int, n1: int) -> Optional[np.ndarray]:
    if "matches0" in data:
        raw = np.asarray(data["matches0"], dtype=np.int64).reshape(-1)
    elif "matches" in data:
        raw_arr = np.asarray(data["matches"], dtype=np.int64)
        if raw_arr.ndim == 1 and len(raw_arr) == n0:
            raw = raw_arr
        elif raw_arr.ndim == 2 and raw_arr.shape[1] >= 2:
            raw = np.full((n0,), -1, dtype=np.int64)
            for src, tgt in raw_arr[:, :2]:
                if 0 <= int(src) < n0 and 0 <= int(tgt) < n1:
                    raw[int(src)] = int(tgt)
        else:
            return None
    else:
        return None
    if len(raw) != n0:
        return None
    return np.where((raw >= 0) & (raw < n1), raw, -1).astype(np.int64)


def _scores(data: np.lib.npyio.NpzFile, n0: int, n1: int) -> Tuple[np.ndarray, np.ndarray]:
    scores0 = np.ones((n0,), dtype=np.float32)
    scores1 = np.ones((n1,), dtype=np.float32)
    if "matching_scores0" in data:
        raw = np.asarray(data["matching_scores0"], dtype=np.float32).reshape(-1)
        if len(raw) == n0:
            scores0 = raw
    elif "match_confidence" in data:
        raw = np.asarray(data["match_confidence"], dtype=np.float32).reshape(-1)
        if len(raw) == n0:
            scores0 = raw
    if "scores0" in data:
        raw = np.asarray(data["scores0"], dtype=np.float32).reshape(-1)
        if len(raw) == n0:
            scores0 = raw
    if "scores1" in data:
        raw = np.asarray(data["scores1"], dtype=np.float32).reshape(-1)
        if len(raw) == n1:
            scores1 = raw
    return scores0, scores1


def _descriptor_features(data: np.lib.npyio.NpzFile, n0: int, n1: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    keys0 = ["descriptors0", "desc0"]
    keys1 = ["descriptors1", "desc1"]
    key0 = next((key for key in keys0 if key in data), None)
    key1 = next((key for key in keys1 if key in data), None)
    if key0 is None or key1 is None:
        return None
    d0 = np.asarray(data[key0], dtype=np.float32)
    d1 = np.asarray(data[key1], dtype=np.float32)
    if d0.ndim != 2 or d1.ndim != 2:
        return None
    if d0.shape[0] != n0 and d0.shape[1] == n0:
        d0 = d0.T
    if d1.shape[0] != n1 and d1.shape[1] == n1:
        d1 = d1.T
    if d0.shape[0] != n0 or d1.shape[0] != n1:
        return None
    return safe_l2_normalize(d0), safe_l2_normalize(d1)


def _coordinate_features(kpts: np.ndarray, scores: np.ndarray) -> np.ndarray:
    pts = np.asarray(kpts, dtype=np.float32)
    if pts.size == 0:
        return np.zeros((0, 5), dtype=np.float32)
    xy = pts[:, :2]
    center = np.mean(xy, axis=0, keepdims=True)
    scale = np.std(xy, axis=0, keepdims=True) + 1e-6
    norm_xy = (xy - center) / scale
    radius = np.linalg.norm(norm_xy, axis=1, keepdims=True)
    score = np.asarray(scores, dtype=np.float32).reshape(-1, 1)
    return safe_l2_normalize(np.concatenate([norm_xy, radius, score, np.ones_like(score)], axis=1))


def _select_indices(scores: np.ndarray, max_keypoints: int) -> np.ndarray:
    n = len(scores)
    if n <= max_keypoints:
        return np.arange(n, dtype=np.int64)
    return np.sort(np.argsort(-scores, kind="mergesort")[:max_keypoints]).astype(np.int64)


def load_superglue_case(npz_path: str, max_keypoints: int = 128) -> SuperGlueMiniCase:
    with np.load(npz_path, allow_pickle=False) as data:
        k0 = np.asarray(data["keypoints0"], dtype=np.float32)
        k1 = np.asarray(data["keypoints1"], dtype=np.float32)
        n0, n1 = k0.shape[0], k1.shape[0]
        s0, s1 = _scores(data, n0, n1)
        matches0 = _matches0_from_npz(data, n0, n1)
        desc = _descriptor_features(data, n0, n1)
        if desc is None:
            f0 = _coordinate_features(k0, s0)
            f1 = _coordinate_features(k1, s1)
            feature_mode = "coordinate_feature_fallback"
        else:
            f0, f1 = desc
            feature_mode = "descriptor"

    idx0 = _select_indices(s0, max_keypoints)
    idx1 = _select_indices(s1, max_keypoints)
    old1_to_new = {int(old): int(new) for new, old in enumerate(idx1)}
    filtered = None
    if matches0 is not None:
        filtered = np.full((len(idx0),), -1, dtype=np.int64)
        for new_src, old_src in enumerate(idx0):
            old_tgt = int(matches0[int(old_src)])
            if old_tgt in old1_to_new:
                filtered[int(new_src)] = old1_to_new[old_tgt]
    return SuperGlueMiniCase(
        pair_id=os.path.splitext(os.path.basename(npz_path))[0],
        source_file=npz_path,
        keypoints0=k0[idx0],
        keypoints1=k1[idx1],
        features0=f0[idx0],
        features1=f1[idx1],
        scores0=s0[idx0],
        scores1=s1[idx1],
        matches0=filtered,
        feature_mode=feature_mode,
        gt_available=filtered is not None and np.any(filtered >= 0),
    )


def feature_affinity(case: SuperGlueMiniCase) -> np.ndarray:
    return np.asarray(case.features0 @ case.features1.T, dtype=np.float64)


def run_superglue_case_methods(case: SuperGlueMiniCase, methods: Sequence[str], k_values: Sequence[int], probe_budget_nodes: int = 8) -> List[Dict[str, object]]:
    affinity = feature_affinity(case)
    full_mask, _ = candidate_mask("full_matching", affinity, k=1, seed=0, probe_budget_nodes=probe_budget_nodes)
    full_assignment = assign_with_mask(affinity, full_mask)
    rows: List[Dict[str, object]] = []
    for method in methods:
        ks = [0] if method == "full_matching" else list(k_values)
        for k in ks:
            start = time.perf_counter()
            mask, sens_mode = candidate_mask(method, affinity, k=max(1, int(k)), seed=_stable_seed(case.pair_id, method, k), probe_budget_nodes=probe_budget_nodes)
            assignment = assign_with_mask(affinity, mask)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            gt = gt_metrics(assignment, case.matches0)
            before = int(mask.shape[0] * mask.shape[1])
            after = int(mask.sum())
            rows.append(
                {
                    "pair_id": case.pair_id,
                    "source_file": case.source_file,
                    "method": method,
                    "k": k,
                    "n_src": case.keypoints0.shape[0],
                    "n_tgt": case.keypoints1.shape[0],
                    "candidate_before": before,
                    "candidate_after": after,
                    "candidate_reduction": float(1.0 - after / max(1, before)),
                    "gt_available": bool(case.gt_available),
                    "gt_retention": gt_retention(mask, case.matches0),
                    "match_accuracy": gt["match_accuracy"],
                    "precision_at_matched": gt["precision_at_matched"],
                    "gt_correct": gt["gt_correct"],
                    "gt_total": gt["gt_total"],
                    "assignment_agreement_with_full": assignment_agreement(full_assignment, assignment),
                    "runtime_ms": elapsed_ms,
                    "sensitivity_mode": sens_mode,
                    "feature_mode": case.feature_mode,
                    "has_nan": bool(np.isnan(affinity).any()),
                    "has_inf": bool(np.isinf(affinity).any()),
                }
            )
    return rows


def _stable_seed(*parts: object) -> int:
    text = "::".join(str(part) for part in parts)
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)) % (2**32 - 1)
