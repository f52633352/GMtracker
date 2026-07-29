import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class PairwiseCase:
    case_id: str
    sequence: str
    frame: int
    src_features: np.ndarray
    tgt_features: np.ndarray
    gt_perm: np.ndarray
    src_bboxes: np.ndarray
    tgt_bboxes: np.ndarray
    selected_ids: List[int]
    metadata: Dict[str, object] = field(default_factory=dict)


def safe_l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.divide(arr, np.maximum(norm, eps), out=np.zeros_like(arr), where=norm > eps).astype(np.float32)


def tlwh_to_xyxy(tlwh: np.ndarray) -> np.ndarray:
    arr = np.asarray(tlwh, dtype=np.float32)
    out = arr.copy()
    out[..., 2] = arr[..., 0] + arr[..., 2]
    out[..., 3] = arr[..., 1] + arr[..., 3]
    return out


def bbox_iou_matrix(src_tlwh: np.ndarray, tgt_tlwh: np.ndarray) -> np.ndarray:
    src = tlwh_to_xyxy(src_tlwh)
    tgt = tlwh_to_xyxy(tgt_tlwh)
    out = np.zeros((src.shape[0], tgt.shape[0]), dtype=np.float32)
    for i, a in enumerate(src):
        ax1, ay1, ax2, ay2 = a
        a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        for j, b in enumerate(tgt):
            bx1, by1, bx2, by2 = b
            inter_x1 = max(ax1, bx1)
            inter_y1 = max(ay1, by1)
            inter_x2 = min(ax2, bx2)
            inter_y2 = min(ay2, by2)
            inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
            b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            denom = a_area + b_area - inter
            out[i, j] = 0.0 if denom <= 0 else inter / denom
    return out


def infer_feature_start_and_dim(cols: int) -> Tuple[Optional[int], Optional[int], str]:
    if cols - 9 == 512:
        return 9, 512, "cols_minus_9"
    if cols - 10 == 512:
        return 10, 512, "cols_minus_10"
    if cols - 9 > 128:
        return 9, cols - 9, "cols_minus_9_non512"
    if cols - 10 > 128:
        return 10, cols - 10, "cols_minus_10_non512"
    return None, None, "unsupported_column_count"


def load_mot_feature_npy(path: str) -> Tuple[np.ndarray, Dict[str, object]]:
    arr = np.load(path, allow_pickle=False)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D npy array, got {arr.shape}")
    feature_start, feature_dim, rule = infer_feature_start_and_dim(arr.shape[1])
    if feature_start is None or feature_dim != 512:
        raise ValueError(f"Unsupported feature layout: cols={arr.shape[1]} inferred_dim={feature_dim}")
    metadata = {
        "source_file": path,
        "feature_start": feature_start,
        "feature_dim": feature_dim,
        "feature_inference_rule": rule,
        "sequence": infer_sequence_name(path),
    }
    return np.asarray(arr, dtype=np.float32), metadata


def infer_sequence_name(path: str) -> str:
    base = os.path.basename(path)
    for suffix in ("-gt.npy", ".npy"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    return base


def _rows_by_identity(rows: np.ndarray) -> Dict[int, np.ndarray]:
    out: Dict[int, np.ndarray] = {}
    for identity in np.unique(rows[:, 1].astype(np.int64)):
        out[int(identity)] = rows[rows[:, 1].astype(np.int64) == identity]
    return out


def build_pairwise_cases_from_npy(
    path: str,
    max_cases: int = 10,
    min_nodes: int = 3,
    max_nodes: int = 8,
    history_window: int = 30,
    seed: int = 0,
) -> Tuple[List[PairwiseCase], Dict[str, object]]:
    rows, metadata = load_mot_feature_npy(path)
    feature_start = int(metadata["feature_start"])
    frames = sorted(np.unique(rows[:, 0].astype(np.int64)).tolist())
    rng = np.random.RandomState(seed)
    cases: List[PairwiseCase] = []

    for frame in frames:
        if len(cases) >= max_cases:
            break
        current = rows[rows[:, 0].astype(np.int64) == frame]
        history = rows[(rows[:, 0] < frame) & (rows[:, 0] >= frame - history_window)]
        if current.size == 0 or history.size == 0:
            continue
        current_by_id = _rows_by_identity(current)
        history_by_id = _rows_by_identity(history)
        common_ids = sorted(set(current_by_id).intersection(history_by_id))
        if len(common_ids) < min_nodes:
            continue
        if len(common_ids) > max_nodes:
            common_ids = sorted(rng.choice(np.asarray(common_ids), size=max_nodes, replace=False).astype(np.int64).tolist())

        src_items = []
        tgt_items = []
        for identity in common_ids:
            hist_rows = history_by_id[identity]
            curr_rows = current_by_id[identity]
            hist_rows = hist_rows[np.argsort(hist_rows[:, 0])]
            track_feature = np.mean(hist_rows[:, feature_start:], axis=0)
            track_bbox = hist_rows[-1, 2:6]
            det_feature = curr_rows[0, feature_start:]
            det_bbox = curr_rows[0, 2:6]
            src_items.append((identity, track_feature, track_bbox))
            tgt_items.append((identity, det_feature, det_bbox))

        src_order = rng.permutation(len(src_items))
        tgt_order = rng.permutation(len(tgt_items))
        src_perm = [src_items[idx] for idx in src_order]
        tgt_perm_items = [tgt_items[idx] for idx in tgt_order]
        tgt_pos = {identity: pos for pos, (identity, _, _) in enumerate(tgt_perm_items)}
        gt_perm = np.asarray([tgt_pos[identity] for identity, _, _ in src_perm], dtype=np.int64)
        src_features = safe_l2_normalize(np.vstack([item[1] for item in src_perm]))
        tgt_features = safe_l2_normalize(np.vstack([item[1] for item in tgt_perm_items]))
        src_bboxes = np.vstack([item[2] for item in src_perm]).astype(np.float32)
        tgt_bboxes = np.vstack([item[2] for item in tgt_perm_items]).astype(np.float32)
        iou = bbox_iou_matrix(src_bboxes, tgt_bboxes)
        case_id = f"{metadata['sequence']}_frame{int(frame)}_n{len(common_ids)}_case{len(cases)}"
        cases.append(
            PairwiseCase(
                case_id=case_id,
                sequence=str(metadata["sequence"]),
                frame=int(frame),
                src_features=src_features,
                tgt_features=tgt_features,
                gt_perm=gt_perm,
                src_bboxes=src_bboxes,
                tgt_bboxes=tgt_bboxes,
                selected_ids=[int(item[0]) for item in src_perm],
                metadata={
                    **metadata,
                    "history_window": history_window,
                    "mean_iou": float(np.mean(iou)) if iou.size else 0.0,
                    "min_iou": float(np.min(iou)) if iou.size else 0.0,
                    "max_iou": float(np.max(iou)) if iou.size else 0.0,
                },
            )
        )
    return cases, metadata


def compute_affinity_ambiguity(B_solver: np.ndarray, gt_perm: np.ndarray) -> Dict[str, object]:
    matrix = np.asarray(B_solver, dtype=np.float64)
    margins = []
    gt_ranks = []
    gt_not_top1 = 0
    for src_idx, gt_tgt in enumerate(gt_perm):
        row = matrix[src_idx]
        order = np.argsort(-row, kind="mergesort")
        top1 = row[order[0]]
        top2 = row[order[1]] if len(order) > 1 else row[order[0]]
        margins.append(float(top1 - top2))
        rank = int(np.where(order == int(gt_tgt))[0][0]) + 1
        gt_ranks.append(rank)
        if rank != 1:
            gt_not_top1 += 1
    return {
        "mean_affinity_margin": float(np.mean(margins)) if margins else 0.0,
        "min_affinity_margin": float(np.min(margins)) if margins else 0.0,
        "mean_gt_rank_in_B_solver": float(np.mean(gt_ranks)) if gt_ranks else 0.0,
        "gt_not_top1_count": int(gt_not_top1),
    }

