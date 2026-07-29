from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def safe_l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    array = np.asarray(x, dtype=np.float32)
    if array.ndim == 1:
        norm = float(np.linalg.norm(array))
        if norm <= eps:
            return array.copy()
        return (array / norm).astype(np.float32)
    if array.ndim == 2:
        norm = np.linalg.norm(array, axis=1, keepdims=True)
        return np.divide(array, np.maximum(norm, eps), out=np.zeros_like(array), where=norm > eps).astype(np.float32)
    raise ValueError(f"safe_l2_normalize expects 1D or 2D input, got shape {array.shape}")


def stable_softmax(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    array = np.asarray(x, dtype=np.float64)
    shifted = array - np.max(array, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    denom = np.maximum(np.sum(exp, axis=-1, keepdims=True), eps)
    return exp / denom


def _js_divergence_probs(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = np.maximum(p, eps)
    q = np.maximum(q, eps)
    p = p / np.sum(p, axis=-1, keepdims=True)
    q = q / np.sum(q, axis=-1, keepdims=True)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * (np.log(p) - np.log(m)), axis=-1)
    kl_qm = np.sum(q * (np.log(q) - np.log(m)), axis=-1)
    return 0.5 * (kl_pm + kl_qm)


def row_js_divergence(baseline_score: np.ndarray, perturbed_score: np.ndarray, eps: float = 1e-12) -> float:
    if baseline_score.shape != perturbed_score.shape:
        raise ValueError(f"score_map shape mismatch: {baseline_score.shape} vs {perturbed_score.shape}")
    p = stable_softmax(baseline_score, eps=eps)
    q = stable_softmax(perturbed_score, eps=eps)
    return float(np.mean(_js_divergence_probs(p, q, eps=eps)))


def global_js_divergence(baseline_score: np.ndarray, perturbed_score: np.ndarray, eps: float = 1e-12) -> float:
    if baseline_score.shape != perturbed_score.shape:
        raise ValueError(f"score_map shape mismatch: {baseline_score.shape} vs {perturbed_score.shape}")
    p = stable_softmax(baseline_score.reshape(1, -1), eps=eps)
    q = stable_softmax(perturbed_score.reshape(1, -1), eps=eps)
    return float(_js_divergence_probs(p, q, eps=eps)[0])


def score_change_metrics(baseline_score: np.ndarray, perturbed_score: np.ndarray) -> Dict[str, float]:
    if baseline_score.shape != perturbed_score.shape:
        raise ValueError(f"score_map shape mismatch: {baseline_score.shape} vs {perturbed_score.shape}")
    diff = np.asarray(baseline_score, dtype=np.float64) - np.asarray(perturbed_score, dtype=np.float64)
    return {
        "score_l1": float(np.mean(np.abs(diff))),
        "score_l2": float(np.sqrt(np.mean(diff * diff))),
        "row_js_divergence": row_js_divergence(baseline_score, perturbed_score),
        "global_js_divergence": global_js_divergence(baseline_score, perturbed_score),
    }


def assignment_to_src_mapping(assignment: np.ndarray, n_src: int) -> np.ndarray:
    mapping = np.full(n_src, -1, dtype=np.int64)
    assignment = np.asarray(assignment)
    if assignment.ndim != 2 or assignment.shape[1] != 2:
        raise ValueError(f"assignment must have shape [k, 2], got {assignment.shape}")
    for src_idx, tgt_idx in assignment:
        if 0 <= int(src_idx) < n_src:
            mapping[int(src_idx)] = int(tgt_idx)
    return mapping


def matching_accuracy(assignment: np.ndarray, gt_perm: np.ndarray) -> float:
    gt = np.asarray(gt_perm, dtype=np.int64)
    pred = assignment_to_src_mapping(assignment, len(gt))
    return float(np.mean(pred == gt))


def assignment_changed_fraction(baseline_assignment: np.ndarray, perturbed_assignment: np.ndarray, n_src: int) -> float:
    baseline = assignment_to_src_mapping(baseline_assignment, n_src)
    perturbed = assignment_to_src_mapping(perturbed_assignment, n_src)
    return float(np.mean(baseline != perturbed))


def has_nan_inf(*arrays: np.ndarray) -> Tuple[bool, bool]:
    has_nan = any(np.isnan(np.asarray(array)).any() for array in arrays)
    has_inf = any(np.isinf(np.asarray(array)).any() for array in arrays)
    return bool(has_nan), bool(has_inf)


def minmax_normalize(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return out
    min_value = float(np.min(arr[finite]))
    max_value = float(np.max(arr[finite]))
    if abs(max_value - min_value) <= 1e-12:
        return out
    out[finite] = (arr[finite] - min_value) / (max_value - min_value)
    return out


def add_composite_sensitivity(rows: List[Dict[str, object]]) -> None:
    components = {
        "score_l1": 0.40,
        "row_js_divergence": 0.30,
        "global_js_divergence": 0.10,
        "assignment_changed_frac": 0.20,
    }
    normalized = {
        key: minmax_normalize([float(row[key]) for row in rows])
        for key in components
    }
    for idx, row in enumerate(rows):
        score = 0.0
        for key, weight in components.items():
            score += weight * float(normalized[key][idx])
        row["sensitivity_score"] = float(score)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        avg_rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def spearman_correlation(x: Iterable[float], y: Iterable[float]) -> Tuple[float, str]:
    x_arr = np.asarray(list(x), dtype=np.float64)
    y_arr = np.asarray(list(y), dtype=np.float64)
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if finite.sum() < 2:
        return float("nan"), "insufficient_finite_values"
    x_arr = x_arr[finite]
    y_arr = y_arr[finite]
    if np.allclose(x_arr, x_arr[0]) or np.allclose(y_arr, y_arr[0]):
        return float("nan"), "constant_vector"
    xr = _average_ranks(x_arr)
    yr = _average_ranks(y_arr)
    xr = xr - np.mean(xr)
    yr = yr - np.mean(yr)
    denom = np.sqrt(np.sum(xr * xr) * np.sum(yr * yr))
    if denom <= 1e-12:
        return float("nan"), "zero_rank_variance"
    return float(np.sum(xr * yr) / denom), ""


def diagnostic_for_group(rows: List[Dict[str, object]], case_id: str, seed: int, mode: str, side: str, operator: str) -> Dict[str, object]:
    n_nodes = len(rows)
    k = max(1, int(np.floor(n_nodes / 3)))
    sorted_rows = sorted(rows, key=lambda row: float(row["sensitivity_score"]), reverse=True)
    top = sorted_rows[:k]
    bottom = sorted_rows[-k:]

    def mean_of(items: List[Dict[str, object]], key: str) -> float:
        values = [float(item[key]) for item in items if np.isfinite(float(item[key]))]
        return float(np.mean(values)) if values else float("nan")

    sensitivity_values = [float(row["sensitivity_score"]) for row in rows]
    spearman, warning = spearman_correlation(
        sensitivity_values,
        [float(row["accuracy_delta"]) for row in rows],
    )
    warnings = []
    if warning:
        warnings.append(f"spearman_{warning}")
    if np.allclose(sensitivity_values, sensitivity_values[0]):
        warnings.append("constant_sensitivity")

    return {
        "case_id": case_id,
        "seed": seed,
        "mode": mode,
        "side": side,
        "operator": operator,
        "n_nodes": n_nodes,
        "k": k,
        "sensitivity_std": float(np.std(sensitivity_values)),
        "topk_mean_sensitivity": mean_of(top, "sensitivity_score"),
        "bottomk_mean_sensitivity": mean_of(bottom, "sensitivity_score"),
        "topk_mean_score_l1": mean_of(top, "score_l1"),
        "bottomk_mean_score_l1": mean_of(bottom, "score_l1"),
        "topk_mean_row_js": mean_of(top, "row_js_divergence"),
        "bottomk_mean_row_js": mean_of(bottom, "row_js_divergence"),
        "topk_mean_assignment_changed_frac": mean_of(top, "assignment_changed_frac"),
        "bottomk_mean_assignment_changed_frac": mean_of(bottom, "assignment_changed_frac"),
        "topk_mean_accuracy_delta": mean_of(top, "accuracy_delta"),
        "bottomk_mean_accuracy_delta": mean_of(bottom, "accuracy_delta"),
        "spearman_sensitivity_vs_accuracy_delta": spearman,
        "warning": ";".join(warnings),
    }

