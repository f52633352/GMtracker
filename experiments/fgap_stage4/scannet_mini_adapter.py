import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None


@dataclass
class ImageMatchCase:
    pair_id: str
    source_file: str
    keypoints0: np.ndarray
    keypoints1: np.ndarray
    descriptors0: np.ndarray
    descriptors1: np.ndarray
    scores0: np.ndarray
    scores1: np.ndarray
    matches0: Optional[np.ndarray]
    gt_available: bool


def safe_l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norm, eps)


def _descriptor_matrix(data: np.lib.npyio.NpzFile, names: Sequence[str], n_keypoints: int) -> np.ndarray:
    for name in names:
        if name in data:
            desc = np.asarray(data[name], dtype=np.float32)
            break
    else:
        raise KeyError(f"Missing descriptor key among {names}")
    if desc.ndim != 2:
        raise ValueError(f"Descriptor matrix must be 2D, got {desc.shape}")
    if desc.shape[0] == n_keypoints:
        out = desc
    elif desc.shape[1] == n_keypoints:
        out = desc.T
    else:
        raise ValueError(f"Cannot align descriptor matrix {desc.shape} with {n_keypoints} keypoints")
    return safe_l2_normalize(out)


def _scores(data: np.lib.npyio.NpzFile, name: str, n: int) -> np.ndarray:
    if name in data:
        scores = np.asarray(data[name], dtype=np.float32).reshape(-1)
        if len(scores) == n:
            return scores
    return np.ones((n,), dtype=np.float32)


def _matches0(data: np.lib.npyio.NpzFile, n0: int, n1: int) -> Optional[np.ndarray]:
    if "matches0" in data:
        matches = np.asarray(data["matches0"], dtype=np.int64).reshape(-1)
        if len(matches) == n0:
            return np.where((matches >= 0) & (matches < n1), matches, -1).astype(np.int64)
    if "matches" in data:
        raw = np.asarray(data["matches"], dtype=np.int64)
        if raw.ndim == 2 and raw.shape[1] >= 2:
            out = np.full((n0,), -1, dtype=np.int64)
            for src, tgt in raw[:, :2]:
                if 0 <= int(src) < n0 and 0 <= int(tgt) < n1:
                    out[int(src)] = int(tgt)
            return out
    return None


def load_image_match_case(npz_path: str, max_keypoints: int = 128, seed: int = 0) -> ImageMatchCase:
    with np.load(npz_path, allow_pickle=False) as data:
        keypoints0 = np.asarray(data["keypoints0"], dtype=np.float32)
        keypoints1 = np.asarray(data["keypoints1"], dtype=np.float32)
        if keypoints0.ndim != 2 or keypoints1.ndim != 2:
            raise ValueError("keypoints0/keypoints1 must be 2D")
        descriptors0 = _descriptor_matrix(data, ("descriptors0", "desc0"), keypoints0.shape[0])
        descriptors1 = _descriptor_matrix(data, ("descriptors1", "desc1"), keypoints1.shape[0])
        scores0 = _scores(data, "scores0", keypoints0.shape[0])
        scores1 = _scores(data, "scores1", keypoints1.shape[0])
        matches0 = _matches0(data, keypoints0.shape[0], keypoints1.shape[0])

    idx0 = _select_indices(scores0, max_keypoints, seed)
    idx1 = _select_indices(scores1, max_keypoints, seed + 17)
    old0_to_new = {int(old): int(new) for new, old in enumerate(idx0)}
    old1_to_new = {int(old): int(new) for new, old in enumerate(idx1)}
    filtered_matches = None
    if matches0 is not None:
        filtered_matches = np.full((len(idx0),), -1, dtype=np.int64)
        for old_src in idx0:
            old_tgt = int(matches0[int(old_src)])
            if old_tgt in old1_to_new:
                filtered_matches[old0_to_new[int(old_src)]] = old1_to_new[old_tgt]
    return ImageMatchCase(
        pair_id=os.path.splitext(os.path.basename(npz_path))[0],
        source_file=npz_path,
        keypoints0=keypoints0[idx0],
        keypoints1=keypoints1[idx1],
        descriptors0=descriptors0[idx0],
        descriptors1=descriptors1[idx1],
        scores0=scores0[idx0],
        scores1=scores1[idx1],
        matches0=filtered_matches,
        gt_available=filtered_matches is not None and np.any(filtered_matches >= 0),
    )


def _select_indices(scores: np.ndarray, max_keypoints: int, seed: int) -> np.ndarray:
    n = len(scores)
    if n <= max_keypoints:
        return np.arange(n, dtype=np.int64)
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    if np.allclose(scores, scores[0]):
        rng = np.random.RandomState(seed)
        return np.sort(rng.choice(np.arange(n), size=max_keypoints, replace=False)).astype(np.int64)
    return np.sort(order[:max_keypoints]).astype(np.int64)


def descriptor_affinity(case: ImageMatchCase) -> np.ndarray:
    return np.asarray(case.descriptors0 @ case.descriptors1.T, dtype=np.float64)


def minmax_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo)


def _topk_mask(score: np.ndarray, k: int) -> np.ndarray:
    n_src, n_tgt = score.shape
    mask = np.zeros((n_src, n_tgt), dtype=bool)
    if n_src == 0 or n_tgt == 0:
        return mask
    k_row = max(1, min(int(k), n_tgt))
    k_col = max(1, min(int(k), n_src))
    for src in range(n_src):
        mask[src, np.argsort(-score[src], kind="mergesort")[:k_row]] = True
    for tgt in range(n_tgt):
        mask[np.argsort(-score[:, tgt], kind="mergesort")[:k_col], tgt] = True
    return mask


def _random_mask(shape: Tuple[int, int], k: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return _topk_mask(rng.uniform(size=shape), k)


def budgeted_sensitivity_from_affinity(affinity: np.ndarray, probe_budget_nodes: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    aff = minmax_normalize(affinity)
    if aff.size == 0:
        return np.zeros((aff.shape[0],)), np.zeros((aff.shape[1],))
    src_margin = _top1_top2_margin(aff, axis=1)
    tgt_margin = _top1_top2_margin(aff, axis=0)
    src = 1.0 - minmax_normalize(src_margin)
    tgt = 1.0 - minmax_normalize(tgt_margin)
    # Mark a small deterministic probe budget as higher confidence without running a neural solver.
    budget = max(0, int(probe_budget_nodes))
    candidates = [(float(src[i]), "src", i) for i in range(len(src))] + [(float(tgt[j]), "tgt", j) for j in range(len(tgt))]
    for _, side, idx in sorted(candidates, key=lambda item: (-item[0], item[1], item[2]))[:budget]:
        if side == "src":
            src[idx] = max(src[idx], 1.0)
        else:
            tgt[idx] = max(tgt[idx], 1.0)
    return minmax_normalize(src), minmax_normalize(tgt)


def _top1_top2_margin(values: np.ndarray, axis: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or arr.shape[axis] < 2:
        other = arr.shape[1 - axis] if arr.ndim == 2 else 0
        return np.ones((other,), dtype=np.float64)
    sorted_values = np.sort(arr, axis=axis)
    if axis == 1:
        return sorted_values[:, -1] - sorted_values[:, -2]
    return sorted_values[-1, :] - sorted_values[-2, :]


def candidate_mask(method: str, affinity: np.ndarray, k: int, seed: int, probe_budget_nodes: int = 8) -> Tuple[np.ndarray, str]:
    aff_norm = minmax_normalize(affinity)
    if method == "full_matching":
        return np.ones_like(aff_norm, dtype=bool), "exact_full"
    if method == "random_topk":
        return _random_mask(aff_norm.shape, k, seed), "random_topk"
    if method == "affinity_topk":
        return _topk_mask(aff_norm, k), "affinity_topk"
    if method == "sensitivity_topk":
        src_sens, tgt_sens = budgeted_sensitivity_from_affinity(aff_norm, probe_budget_nodes=probe_budget_nodes)
        sens_pair = 0.5 * src_sens[:, None] + 0.5 * tgt_sens[None, :]
        score = aff_norm + 0.5 * sens_pair
        return _topk_mask(score, k), "approx_budgeted_sensitivity"
    raise ValueError(f"Unknown method: {method}")


def assign_with_mask(score: np.ndarray, mask: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    valid = np.asarray(mask, dtype=bool)
    if score.size == 0 or not valid.any():
        return np.zeros((0, 2), dtype=np.int64)
    work = score.copy()
    work[~valid] = -1e9
    if linear_sum_assignment is not None:
        rows, cols = linear_sum_assignment(-work)
        return np.asarray([(int(r), int(c)) for r, c in zip(rows, cols) if valid[int(r), int(c)]], dtype=np.int64)
    assignments = []
    used_cols = set()
    for row in np.argsort(-np.max(work, axis=1), kind="mergesort"):
        for col in np.argsort(-work[int(row)], kind="mergesort"):
            if int(col) not in used_cols and valid[int(row), int(col)]:
                assignments.append((int(row), int(col)))
                used_cols.add(int(col))
                break
    return np.asarray(assignments, dtype=np.int64)


def assignment_agreement(a: np.ndarray, b: np.ndarray) -> float:
    set_a = set((int(x), int(y)) for x, y in np.asarray(a, dtype=np.int64))
    set_b = set((int(x), int(y)) for x, y in np.asarray(b, dtype=np.int64))
    denom = max(1, len(set_a | set_b))
    return float(len(set_a & set_b) / denom)


def gt_metrics(assignments: np.ndarray, matches0: Optional[np.ndarray]) -> Dict[str, float]:
    if matches0 is None or not np.any(matches0 >= 0):
        return {"match_accuracy": float("nan"), "precision_at_matched": float("nan"), "gt_correct": float("nan"), "gt_total": float("nan")}
    gt_total = int(np.sum(matches0 >= 0))
    correct = 0
    for src, tgt in np.asarray(assignments, dtype=np.int64):
        if 0 <= int(src) < len(matches0) and int(matches0[int(src)]) == int(tgt):
            correct += 1
    return {
        "match_accuracy": float(correct / max(1, gt_total)),
        "precision_at_matched": float(correct / max(1, len(assignments))),
        "gt_correct": float(correct),
        "gt_total": float(gt_total),
    }


def gt_retention(mask: np.ndarray, matches0: Optional[np.ndarray]) -> float:
    if matches0 is None or not np.any(matches0 >= 0):
        return float("nan")
    values = []
    for src, tgt in enumerate(matches0):
        if int(tgt) >= 0 and src < mask.shape[0] and int(tgt) < mask.shape[1]:
            values.append(bool(mask[src, int(tgt)]))
    return float(np.mean(values)) if values else float("nan")


def run_case_methods(case: ImageMatchCase, methods: Sequence[str], k_values: Sequence[int], probe_budget_nodes: int = 8) -> List[Dict[str, object]]:
    affinity = descriptor_affinity(case)
    full_mask, _ = candidate_mask("full_matching", affinity, k=1, seed=0, probe_budget_nodes=probe_budget_nodes)
    full_assignment = assign_with_mask(affinity, full_mask)
    rows: List[Dict[str, object]] = []
    for method in methods:
        ks = [0] if method == "full_matching" else list(k_values)
        for k in ks:
            start = time.perf_counter()
            mask, sensitivity_mode = candidate_mask(method, affinity, k=max(1, int(k)), seed=_stable_seed(case.pair_id, method, k), probe_budget_nodes=probe_budget_nodes)
            assignment = assign_with_mask(affinity, mask)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            gt = gt_metrics(assignment, case.matches0)
            candidate_before = int(mask.shape[0] * mask.shape[1])
            candidate_after = int(mask.sum())
            rows.append(
                {
                    "pair_id": case.pair_id,
                    "source_file": case.source_file,
                    "method": method,
                    "k": k,
                    "n_src": case.keypoints0.shape[0],
                    "n_tgt": case.keypoints1.shape[0],
                    "candidate_before": candidate_before,
                    "candidate_after": candidate_after,
                    "candidate_reduction": float(1.0 - candidate_after / max(1, candidate_before)),
                    "gt_available": bool(case.gt_available),
                    "gt_retention": gt_retention(mask, case.matches0),
                    "match_accuracy": gt["match_accuracy"],
                    "precision_at_matched": gt["precision_at_matched"],
                    "gt_correct": gt["gt_correct"],
                    "gt_total": gt["gt_total"],
                    "assignment_agreement_with_full": assignment_agreement(full_assignment, assignment),
                    "runtime_ms": elapsed_ms,
                    "sensitivity_mode": sensitivity_mode,
                    "has_nan": bool(np.isnan(affinity).any()),
                    "has_inf": bool(np.isinf(affinity).any()),
                }
            )
    return rows


def _stable_seed(*parts: object) -> int:
    text = "::".join(str(part) for part in parts)
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)) % (2**32 - 1)
