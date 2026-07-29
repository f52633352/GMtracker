from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.fgap_stage1.candidate_pruning import connected_components


def _top1_top2(values: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.size == 0:
        return np.zeros((0,)), np.zeros((0,)), np.zeros((0,))
    if matrix.shape[axis] == 1:
        if axis == 1:
            top1 = matrix[:, 0]
        else:
            top1 = matrix[0, :]
        top2 = np.zeros_like(top1)
        return top1, top2, top1 - top2
    order = np.sort(matrix, axis=axis)
    if axis == 1:
        top1 = order[:, -1]
        top2 = order[:, -2]
    else:
        top1 = order[-1, :]
        top2 = order[-2, :]
    return top1, top2, top1 - top2


def _stats(values: Sequence[float], low_threshold: float) -> Dict[str, object]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "min": 0.0, "std": 0.0, "low_margin_count": 0}
    return {
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "std": float(np.std(arr)),
        "low_margin_count": int(np.sum(arr < float(low_threshold))),
    }


def _affinity_margin_stats(values: Sequence[float], low_threshold: float) -> Dict[str, object]:
    stats = _stats(values, low_threshold)
    return {
        "mean_top1_top2_margin": stats["mean"],
        "min_top1_top2_margin": stats["min"],
        "std_margin": stats["std"],
        "low_margin_count": stats["low_margin_count"],
    }


def component_stats(mask: np.ndarray) -> Dict[str, object]:
    components = connected_components(np.asarray(mask, dtype=bool))
    denom = max(1, len(components))
    singleton = 0
    rectangular = 0
    max_size = 0
    for src_nodes, tgt_nodes, _ in components:
        singleton += int(len(src_nodes) == 1 and len(tgt_nodes) == 1)
        rectangular += int(len(src_nodes) != len(tgt_nodes))
        max_size = max(max_size, len(src_nodes) + len(tgt_nodes))
    return {
        "component_count": int(len(components)),
        "singleton_ratio": float(singleton / denom),
        "rectangular_component_ratio": float(rectangular / denom),
        "max_component_size": int(max_size),
    }


def motion_iou_stats(iou_matrix: Optional[np.ndarray], low_iou_threshold: float) -> Dict[str, object]:
    if iou_matrix is None:
        return {"mean_iou": 0.0, "min_iou": 0.0, "low_iou_count": 0}
    iou = np.asarray(iou_matrix, dtype=np.float64)
    if iou.size == 0:
        return {"mean_iou": 0.0, "min_iou": 0.0, "low_iou_count": 0}
    return {
        "mean_iou": float(np.mean(iou)),
        "min_iou": float(np.min(iou)),
        "low_iou_count": int(np.sum(iou < float(low_iou_threshold))),
    }


def score_margin_stats(score_map: Optional[np.ndarray], low_score_margin: float) -> Dict[str, object]:
    if score_map is None:
        return {"mean": 0.0, "min": 0.0, "std": 0.0, "low_margin_count": 0}
    _, _, row_margin = _top1_top2(np.asarray(score_map, dtype=np.float64), axis=1)
    return _stats(row_margin, low_score_margin)


def build_graph_summary(
    case_id: str,
    affinity: np.ndarray,
    candidate_mask: np.ndarray,
    score_map: Optional[np.ndarray] = None,
    iou_matrix: Optional[np.ndarray] = None,
    task_type: str = "MOT",
    low_affinity_margin: float = 0.03,
    low_score_margin: float = 0.03,
    low_iou_threshold: float = 0.01,
) -> Dict[str, object]:
    affinity = np.asarray(affinity, dtype=np.float64)
    mask = np.asarray(candidate_mask, dtype=bool)
    n_src, n_tgt = affinity.shape
    src_top1, src_top2, src_margin = _top1_top2(affinity, axis=1)
    tgt_top1, tgt_top2, tgt_margin = _top1_top2(affinity, axis=0)
    src_degree = mask.sum(axis=1) if mask.size else np.zeros((n_src,), dtype=np.int64)
    tgt_degree = mask.sum(axis=0) if mask.size else np.zeros((n_tgt,), dtype=np.int64)

    motion_src_risk = np.zeros((n_src,), dtype=bool)
    motion_tgt_risk = np.zeros((n_tgt,), dtype=bool)
    if iou_matrix is not None and np.asarray(iou_matrix).shape == affinity.shape:
        iou = np.asarray(iou_matrix, dtype=np.float64)
        motion_src_risk = np.max(iou, axis=1) < float(low_iou_threshold)
        motion_tgt_risk = np.max(iou, axis=0) < float(low_iou_threshold)

    per_node: List[Dict[str, object]] = []
    for idx in range(n_src):
        per_node.append(
            {
                "node_index": int(idx),
                "side": "src",
                "top1_affinity": float(src_top1[idx]) if idx < len(src_top1) else 0.0,
                "top2_affinity": float(src_top2[idx]) if idx < len(src_top2) else 0.0,
                "margin": float(src_margin[idx]) if idx < len(src_margin) else 0.0,
                "degree_in_candidate_graph": int(src_degree[idx]) if idx < len(src_degree) else 0,
                "low_margin_flag": bool(idx < len(src_margin) and src_margin[idx] < low_affinity_margin),
                "motion_risk_flag": bool(idx < len(motion_src_risk) and motion_src_risk[idx]),
            }
        )
    for idx in range(n_tgt):
        per_node.append(
            {
                "node_index": int(idx),
                "side": "tgt",
                "top1_affinity": float(tgt_top1[idx]) if idx < len(tgt_top1) else 0.0,
                "top2_affinity": float(tgt_top2[idx]) if idx < len(tgt_top2) else 0.0,
                "margin": float(tgt_margin[idx]) if idx < len(tgt_margin) else 0.0,
                "degree_in_candidate_graph": int(tgt_degree[idx]) if idx < len(tgt_degree) else 0,
                "low_margin_flag": bool(idx < len(tgt_margin) and tgt_margin[idx] < low_affinity_margin),
                "motion_risk_flag": bool(idx < len(motion_tgt_risk) and motion_tgt_risk[idx]),
            }
        )

    all_margins = np.concatenate([src_margin, tgt_margin]) if src_margin.size or tgt_margin.size else np.zeros((0,))
    return {
        "case_id": str(case_id),
        "task_type": task_type,
        "n_src": int(n_src),
        "n_tgt": int(n_tgt),
        "candidate_before": int(n_src * n_tgt),
        "candidate_after_summary_mask": int(mask.sum()),
        "affinity_margin_stats": _affinity_margin_stats(all_margins, low_affinity_margin),
        "score_uncertainty_stats": score_margin_stats(score_map, low_score_margin),
        "motion_iou_stats": motion_iou_stats(iou_matrix, low_iou_threshold),
        "component_stats": component_stats(mask),
        "per_node_summary": per_node,
    }


def compact_summary_for_prompt(summary: Dict[str, object]) -> Dict[str, object]:
    allowed = {
        "case_id",
        "task_type",
        "n_src",
        "n_tgt",
        "candidate_before",
        "affinity_margin_stats",
        "score_uncertainty_stats",
        "motion_iou_stats",
        "component_stats",
        "per_node_summary",
    }
    return {key: summary[key] for key in allowed if key in summary}
