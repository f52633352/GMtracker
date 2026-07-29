import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.fgap_stage2.mot_pairwise_dataset import (
    PairwiseCase,
    bbox_iou_matrix,
    infer_sequence_name,
    load_mot_feature_npy,
    safe_l2_normalize,
)


def find_gt_npy(npy_root: str, sequence: str) -> Optional[str]:
    target = f"{sequence}-gt.npy"
    for root, _, files in os.walk(npy_root):
        if target in files:
            return os.path.join(root, target)
    return None


def _rows_by_identity(rows: np.ndarray) -> Dict[int, np.ndarray]:
    out: Dict[int, np.ndarray] = {}
    for identity in np.unique(rows[:, 1].astype(np.int64)):
        out[int(identity)] = rows[rows[:, 1].astype(np.int64) == identity]
    return out


def _stable_seed(sequence: str, frame: int, base_seed: int) -> int:
    seq_value = sum((idx + 1) * ord(ch) for idx, ch in enumerate(sequence))
    return int((base_seed * 1000003 + seq_value * 9176 + int(frame)) % (2**32 - 1))


def build_sequence_dryrun_cases_from_npy(
    path: str,
    min_nodes: int = 3,
    max_nodes: int = 12,
    history_window: int = 30,
    frame_stride: int = 5,
    max_frames_per_sequence: int = 80,
    seed: int = 0,
) -> Tuple[List[PairwiseCase], Dict[str, object]]:
    rows, metadata = load_mot_feature_npy(path)
    feature_start = int(metadata["feature_start"])
    sequence = str(metadata.get("sequence") or infer_sequence_name(path))
    frames = sorted(np.unique(rows[:, 0].astype(np.int64)).tolist())
    cases: List[PairwiseCase] = []
    considered = 0

    for frame in frames:
        if len(cases) >= max_frames_per_sequence:
            break
        if considered % max(1, int(frame_stride)) != 0:
            considered += 1
            continue
        considered += 1

        current = rows[rows[:, 0].astype(np.int64) == frame]
        history = rows[(rows[:, 0] < frame) & (rows[:, 0] >= frame - history_window)]
        if current.size == 0 or history.size == 0:
            continue

        current_by_id = _rows_by_identity(current)
        history_by_id = _rows_by_identity(history)
        common_ids = sorted(set(current_by_id).intersection(history_by_id))
        if len(common_ids) < min_nodes:
            continue

        rng = np.random.RandomState(_stable_seed(sequence, int(frame), seed))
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
        case_id = f"{sequence}_frame{int(frame)}_n{len(common_ids)}_dry{len(cases)}"
        cases.append(
            PairwiseCase(
                case_id=case_id,
                sequence=sequence,
                frame=int(frame),
                src_features=src_features,
                tgt_features=tgt_features,
                gt_perm=gt_perm,
                src_bboxes=src_bboxes,
                tgt_bboxes=tgt_bboxes,
                selected_ids=[int(item[0]) for item in src_perm],
                metadata={
                    **metadata,
                    "source_file": path,
                    "history_window": history_window,
                    "frame_stride": frame_stride,
                    "mean_iou": float(np.mean(iou)) if iou.size else 0.0,
                    "min_iou": float(np.min(iou)) if iou.size else 0.0,
                    "max_iou": float(np.max(iou)) if iou.size else 0.0,
                },
            )
        )

    metadata = {
        **metadata,
        "sequence": sequence,
        "num_frames_total": len(frames),
        "num_cases": len(cases),
        "frame_stride": frame_stride,
        "history_window": history_window,
    }
    return cases, metadata
