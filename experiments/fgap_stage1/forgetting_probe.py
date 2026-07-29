import hashlib
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from experiments.fgap_stage1.gmtracker_debug_adapter import run_graphnet_debug
from experiments.fgap_stage1.graphpack import MatchResult
from experiments.fgap_stage1.sensitivity_metrics import (
    assignment_changed_fraction,
    global_js_divergence,
    has_nan_inf,
    matching_accuracy,
    row_js_divergence,
    safe_l2_normalize,
    score_change_metrics,
)


@dataclass
class Perturbation:
    src_features: np.ndarray
    tgt_features: np.ndarray
    metadata: Dict[str, object]


def deterministic_probe_seed(case_seed: int, side: str, node_idx: int, operator: str) -> int:
    text = f"{case_seed}:{side}:{node_idx}:{operator}".encode("utf-8")
    digest = hashlib.sha256(text).digest()
    return int.from_bytes(digest[:4], "little")


def _selected_feature_matrix(src_features: np.ndarray, tgt_features: np.ndarray, side: str) -> np.ndarray:
    if side == "src":
        return src_features
    if side == "tgt":
        return tgt_features
    raise ValueError(f"side must be 'src' or 'tgt', got {side!r}")


def _assign_selected_feature_matrix(
    src_features: np.ndarray,
    tgt_features: np.ndarray,
    side: str,
    selected: np.ndarray,
) -> Perturbation:
    if side == "src":
        return Perturbation(selected, tgt_features, {})
    return Perturbation(src_features, selected, {})


def perturb_node_features(
    src_features: np.ndarray,
    tgt_features: np.ndarray,
    side: str,
    node_idx: int,
    operator: str,
    case_seed: int,
    sigma: float = 0.25,
) -> Perturbation:
    src = np.asarray(src_features, dtype=np.float32).copy()
    tgt = np.asarray(tgt_features, dtype=np.float32).copy()
    if src.ndim != 2 or src.shape[1] != 512:
        raise ValueError(f"src_features must have shape [n_src, 512], got {src.shape}")
    if tgt.ndim != 2 or tgt.shape[1] != 512:
        raise ValueError(f"tgt_features must have shape [n_tgt, 512], got {tgt.shape}")

    selected = _selected_feature_matrix(src, tgt, side).copy()
    if node_idx < 0 or node_idx >= selected.shape[0]:
        raise ValueError(f"node_idx={node_idx} is out of range for side={side} with n={selected.shape[0]}")

    metadata: Dict[str, object] = {
        "operator": operator,
        "side": side,
        "node_idx": node_idx,
        "sigma": sigma if operator == "gaussian_noise" else "",
        "zero_norm_behavior": "keep_zero_vector",
    }

    if operator == "mean_mask":
        if selected.shape[0] == 1:
            replacement = np.zeros(selected.shape[1], dtype=np.float32)
            metadata["mean_mask_behavior"] = "single_node_zero_replacement"
        else:
            others = np.delete(selected, node_idx, axis=0)
            replacement = np.mean(others, axis=0).astype(np.float32)
            metadata["mean_mask_behavior"] = "mean_of_other_nodes_same_side"
        selected[node_idx] = safe_l2_normalize(replacement)
    elif operator == "gaussian_noise":
        rng = np.random.RandomState(deterministic_probe_seed(case_seed, side, node_idx, operator))
        noise = sigma * rng.normal(0.0, 1.0, size=selected.shape[1]).astype(np.float32)
        selected[node_idx] = safe_l2_normalize(selected[node_idx] + noise)
        metadata["noise_seed"] = deterministic_probe_seed(case_seed, side, node_idx, operator)
    elif operator == "zero_mask":
        selected[node_idx] = np.zeros(selected.shape[1], dtype=np.float32)
    elif operator == "feature_swap":
        if selected.shape[0] == 1:
            swap_idx = node_idx
        else:
            normalized = safe_l2_normalize(selected)
            sim = normalized @ normalized[node_idx]
            sim[node_idx] = -np.inf
            swap_idx = int(np.argmax(sim))
        selected[node_idx] = selected[swap_idx]
        metadata["swap_idx"] = swap_idx
    else:
        raise ValueError(f"Unknown forgetting operator: {operator}")

    perturbation = _assign_selected_feature_matrix(src, tgt, side, selected)
    perturbation.metadata.update(metadata)
    return perturbation


def run_clean_baseline(
    src_features: np.ndarray,
    tgt_features: np.ndarray,
    checkpoint_dir: Optional[str] = None,
    use_reranking: bool = False,
) -> MatchResult:
    return run_graphnet_debug(
        src_features,
        tgt_features,
        checkpoint_dir=checkpoint_dir,
        seq_name="MOT17-05",
        reid_thr=-1.1,
        use_reranking=use_reranking,
    )


def compute_probe_metrics(
    baseline: MatchResult,
    perturbed: MatchResult,
    gt_perm: np.ndarray,
) -> Dict[str, object]:
    if baseline.score_map.shape != perturbed.score_map.shape:
        raise ValueError(f"score_map shape mismatch: {baseline.score_map.shape} vs {perturbed.score_map.shape}")
    n_src = baseline.score_map.shape[0]
    score_metrics = score_change_metrics(baseline.score_map, perturbed.score_map)
    accuracy_clean = matching_accuracy(baseline.assignment, gt_perm)
    accuracy_perturbed = matching_accuracy(perturbed.assignment, gt_perm)
    arrays = []
    for result in (perturbed,):
        arrays.append(result.score_map)
        if result.graphpack is not None:
            arrays.extend([result.graphpack.B_raw, result.graphpack.B_solver, result.graphpack.qp_matrix])
    has_nan, has_inf = has_nan_inf(*arrays)
    return {
        **score_metrics,
        "row_js_divergence": row_js_divergence(baseline.score_map, perturbed.score_map),
        "global_js_divergence": global_js_divergence(baseline.score_map, perturbed.score_map),
        "assignment_changed_frac": assignment_changed_fraction(baseline.assignment, perturbed.assignment, n_src),
        "accuracy_clean": accuracy_clean,
        "accuracy_perturbed": accuracy_perturbed,
        "accuracy_delta": accuracy_clean - accuracy_perturbed,
        "solver_status": perturbed.solver_status,
        "solver_time_ms": float(perturbed.solver_time_ms),
        "has_nan": has_nan,
        "has_inf": has_inf,
    }

