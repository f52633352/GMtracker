from typing import Dict, Iterable

import numpy as np


def row_softmax(x: np.ndarray, tau: float = 1.0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr
    z = arr / max(float(tau), 1e-12)
    z = z - np.max(z, axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / np.maximum(np.sum(exp, axis=1, keepdims=True), 1e-12)


def compute_distribution_shift(P_clean: np.ndarray, P_forget: np.ndarray) -> Dict[str, float]:
    a = np.asarray(P_clean, dtype=np.float64)
    b = np.asarray(P_forget, dtype=np.float64)
    l1 = float(np.mean(np.abs(a - b))) if a.shape == b.shape and a.size else float("nan")
    l2 = float(np.sqrt(np.mean((a - b) ** 2))) if a.shape == b.shape and a.size else float("nan")
    js = float("nan")
    if a.shape == b.shape and a.size:
        aa = a / np.maximum(np.sum(a, axis=1, keepdims=True), 1e-12)
        bb = b / np.maximum(np.sum(b, axis=1, keepdims=True), 1e-12)
        m = 0.5 * (aa + bb)
        kl_am = np.sum(np.where(aa > 0, aa * np.log(np.maximum(aa, 1e-12) / np.maximum(m, 1e-12)), 0.0), axis=1)
        kl_bm = np.sum(np.where(bb > 0, bb * np.log(np.maximum(bb, 1e-12) / np.maximum(m, 1e-12)), 0.0), axis=1)
        js = float(np.mean(0.5 * (kl_am + kl_bm)))
    return {"l1": l1, "l2": l2, "js": js}


def distribution_shift(P_clean: np.ndarray, P_forget: np.ndarray) -> Dict[str, float]:
    return compute_distribution_shift(P_clean, P_forget)


def assignment_change_fraction(clean_assignment: np.ndarray, forgotten_assignment: np.ndarray) -> float:
    clean = set((int(i), int(j)) for i, j in np.asarray(clean_assignment, dtype=np.int64))
    forgot = set((int(i), int(j)) for i, j in np.asarray(forgotten_assignment, dtype=np.int64))
    return float(1.0 - len(clean & forgot) / max(1, len(clean | forgot)))


def compute_assignment_shift(clean_assignment: np.ndarray, forgotten_assignment: np.ndarray) -> Dict[str, float]:
    clean = set((int(i), int(j)) for i, j in np.asarray(clean_assignment, dtype=np.int64))
    forgot = set((int(i), int(j)) for i, j in np.asarray(forgotten_assignment, dtype=np.int64))
    return {
        "assignment_change_fraction": assignment_change_fraction(clean_assignment, forgotten_assignment),
        "matched_pair_change_count": int(len(clean.symmetric_difference(forgot))),
    }


def estimate_node_sensitivity(clean_output, forgotten_output) -> Dict[str, float]:
    d = compute_distribution_shift(clean_output.get("matching_distribution"), forgotten_output.get("matching_distribution"))
    a = compute_assignment_shift(clean_output.get("assignment"), forgotten_output.get("assignment"))
    value = float(np.nanmean([d["l1"], d["l2"], d["js"], a["assignment_change_fraction"]]))
    if not np.isfinite(value):
        value = float(a["assignment_change_fraction"])
    return {
        "l1_shift": d["l1"],
        "l2_shift": d["l2"],
        "js_shift": d["js"],
        "assignment_change_fraction": a["assignment_change_fraction"],
        "matched_pair_change_count": a["matched_pair_change_count"],
        "node_sensitivity": value,
    }


def estimate_edge_sensitivity(clean_output, forgotten_output) -> Dict[str, float]:
    d = compute_distribution_shift(clean_output.get("matching_distribution"), forgotten_output.get("matching_distribution"))
    a = compute_assignment_shift(clean_output.get("assignment"), forgotten_output.get("assignment"))
    value = float(np.nanmean([d["l1"], d["l2"], d["js"], a["assignment_change_fraction"]]))
    if not np.isfinite(value):
        value = float(a["assignment_change_fraction"])
    return {
        "l1_shift": d["l1"],
        "l2_shift": d["l2"],
        "js_shift": d["js"],
        "assignment_change_fraction": a["assignment_change_fraction"],
        "matched_pair_change_count": a["matched_pair_change_count"],
        "edge_sensitivity": value,
    }


def estimate_sensitivity_from_forgetting(P_clean, forgotten_outputs: Dict[int, np.ndarray]) -> Dict[int, float]:
    sensitivity = {}
    for target, P_forget in forgotten_outputs.items():
        shift = distribution_shift(P_clean, P_forget)
        sensitivity[int(target)] = float(shift["l1"])
    return sensitivity


def assert_sensitivity_not_importance(node_importance_prior, node_sensitivity) -> bool:
    if node_importance_prior is None or node_sensitivity is None:
        return False
    a = np.asarray(node_importance_prior, dtype=np.float64).reshape(-1)
    b = np.asarray(node_sensitivity, dtype=np.float64).reshape(-1)
    if len(a) != len(b) or len(a) == 0:
        return False
    return not np.allclose(a, b)
