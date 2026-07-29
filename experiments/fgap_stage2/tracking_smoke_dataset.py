import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from experiments.fgap_stage2.mot_pairwise_dataset import load_mot_feature_npy, safe_l2_normalize
from experiments.fgap_stage2.sequence_dryrun_dataset import find_gt_npy


@dataclass
class SmokeDetection:
    frame: int
    gt_id: int
    tlwh: np.ndarray
    feature: np.ndarray
    confidence: float = 1.0


def load_sequence_detections(npy_root: str, sequence: str, min_confidence: float = 0.0) -> Dict[int, List[SmokeDetection]]:
    path = find_gt_npy(npy_root, sequence)
    if path is None:
        raise RuntimeError(f"No labeled GT npy found for {sequence} under {npy_root}")
    rows, metadata = load_mot_feature_npy(path)
    feature_start = int(metadata["feature_start"])
    by_frame: Dict[int, List[SmokeDetection]] = {}
    for row in rows:
        confidence = float(row[6]) if row.shape[0] > 6 else 1.0
        if confidence < min_confidence:
            continue
        frame = int(row[0])
        det = SmokeDetection(
            frame=frame,
            gt_id=int(row[1]),
            tlwh=np.asarray(row[2:6], dtype=np.float32),
            feature=safe_l2_normalize(np.asarray(row[feature_start:], dtype=np.float32).reshape(1, -1))[0],
            confidence=confidence,
        )
        by_frame.setdefault(frame, []).append(det)
    for detections in by_frame.values():
        detections.sort(key=lambda item: (item.gt_id, float(item.tlwh[0]), float(item.tlwh[1])))
    return dict(sorted(by_frame.items()))


def sequence_file_exists(npy_root: str, sequence: str) -> bool:
    return find_gt_npy(npy_root, sequence) is not None
