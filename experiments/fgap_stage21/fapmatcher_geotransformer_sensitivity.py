from __future__ import annotations

from typing import Dict, List

import numpy as np


def normalize_distribution(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = np.maximum(values, 0.0)
    total = float(values.sum())
    if total <= 1e-12:
        return np.ones_like(values) / max(1, values.size)
    return values / total


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = normalize_distribution(p)
    q = normalize_distribution(q)
    m = 0.5 * (p + q)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def kl(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 1e-12
    return float(np.sum(p[mask] * np.log((p[mask] + 1e-12) / (q[mask] + 1e-12))))


def measure_sensitivity(graphs: List[Dict[str, object]], forgotten: Dict[str, Dict[str, object]]) -> Dict[str, np.ndarray]:
    rows = []
    sensitivities = {}
    for graph in graphs:
        pair_id = str(graph["pair_id"])
        clean = np.asarray(graph["candidate_score"], dtype=np.float64)
        node = np.asarray(forgotten[pair_id]["node"]["forgotten_scores"], dtype=np.float64)
        edge = np.asarray(forgotten[pair_id]["edge"]["edge_forgotten_scores"], dtype=np.float64)
        combined = 0.5 * node + 0.5 * edge
        l1 = np.abs(normalize_distribution(clean) - normalize_distribution(combined))
        sensitivity = normalize(l1 + 0.5 * np.abs(clean - combined))
        assignment_changed = np.abs(np.argsort(clean) - np.argsort(combined)).mean() / max(1, clean.size)
        rows.append(
            {
                "pair_id": pair_id,
                "D_L1": float(l1.sum()),
                "D_JS": js_divergence(clean, combined),
                "assignment_changed_frac": float(assignment_changed),
                "mean_sensitivity": float(sensitivity.mean()) if sensitivity.size else 0.0,
                "measured_sensitivity_used": True,
            }
        )
        sensitivities[pair_id] = sensitivity
    return {"rows": rows, "sensitivities": sensitivities}


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-12:
        return np.ones_like(values) * 0.5
    return (values - lo) / (hi - lo)
