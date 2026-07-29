import numpy as np

from experiments.fgap_stage4.scannet_pose_metrics import load_pair_metadata, pair_id_from_names
from experiments.fgap_stage8.scannet_superglue_eval_adapter import (
    evaluate_matches_official_style,
    official_scaled_pose,
    summarize_metrics,
)


def metadata_by_pair(pair_list):
    return {pair_id_from_names(m.image0, m.image1): m for m in load_pair_metadata(pair_list, None)}


def metric_for_assignment(cg, assignment, meta, image_root, superglue_root, convention):
    arr = np.asarray(assignment, dtype=np.int64).reshape(-1, 2) if np.asarray(assignment).size else np.zeros((0, 2), dtype=np.int64)
    if len(arr):
        arr = arr[(arr[:, 0] >= 0) & (arr[:, 1] >= 0) & (arr[:, 0] < len(cg.keypoints0)) & (arr[:, 1] < len(cg.keypoints1))]
    mk0 = cg.keypoints0[arr[:, 0]] if len(arr) else np.zeros((0, 2), dtype=np.float32)
    mk1 = cg.keypoints1[arr[:, 1]] if len(arr) else np.zeros((0, 2), dtype=np.float32)
    K0, K1, T, *_ = official_scaled_pose(meta, image_root, superglue_root)
    if convention.get("pose_mode") == "T_1to0_inverse":
        mk0, mk1 = mk1, mk0
        K0, K1 = K1, K0
        T = np.linalg.inv(T)
    return evaluate_matches_official_style(
        mk0,
        mk1,
        len(cg.keypoints0),
        K0,
        K1,
        T,
        superglue_root,
        epi_threshold=float(convention.get("epi_threshold", 0.01)),
        pose_thresh_px=float(convention.get("pose_threshold_px", 5.0)),
    )


def summarize(rows, superglue_root):
    return summarize_metrics(rows, superglue_root)
