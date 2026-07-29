import itertools
from typing import Dict, List

import numpy as np

from experiments.fgap_stage4.scannet_pose_metrics import load_pair_metadata, pair_id_from_names
from experiments.fgap_stage8.scannet_superglue_eval_adapter import (
    evaluate_matches_official_style,
    load_superglue_npz,
    official_scaled_pose,
    summarize_metrics,
    valid_match_arrays,
)


def invert_pose(T: np.ndarray) -> np.ndarray:
    return np.linalg.inv(np.asarray(T, dtype=float))


def evaluate_conventions(pair_list: str, image_root: str, superglue_root: str, npz_dir: str, max_pairs: int = -1):
    metas = load_pair_metadata(pair_list, None if int(max_pairs) < 0 else int(max_pairs))
    grid_rows: List[Dict[str, object]] = []
    per_pair_rows: List[Dict[str, object]] = []
    pose_modes = ["T_0to1", "T_1to0_inverse"]
    coord_modes = ["raw", "shift_minus_0_5"]
    epi_thresholds = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    pose_thresholds = [0.5, 1.0, 2.0, 5.0]
    conf_thresholds = [0.0, 0.05, 0.1, 0.2]
    config_id = 0
    for pose_mode, coord_mode, epi_thr, pose_thr, conf_thr in itertools.product(
        pose_modes, coord_modes, epi_thresholds, pose_thresholds, conf_thresholds
    ):
        rows = []
        for meta in metas:
            pair_id = pair_id_from_names(meta.image0, meta.image1)
            npz = load_superglue_npz(npz_dir, pair_id)
            mk0, mk1, _ = valid_match_arrays(npz, confidence_threshold=conf_thr)
            if coord_mode == "shift_minus_0_5":
                mk0 = mk0 - 0.5
                mk1 = mk1 - 0.5
            K0, K1, T, *_ = official_scaled_pose(meta, image_root, superglue_root)
            if pose_mode == "T_1to0_inverse":
                T = invert_pose(T)
                K0, K1 = K1, K0
                mk0, mk1 = mk1, mk0
            metric = evaluate_matches_official_style(
                mk0,
                mk1,
                len(npz["keypoints0"]),
                K0,
                K1,
                T,
                superglue_root,
                epi_threshold=epi_thr,
                pose_thresh_px=pose_thr,
            )
            rows.append({"pair_id": pair_id, **metric})
        summary = summarize_metrics(rows, superglue_root)
        grid_rows.append(
            {
                "config_id": config_id,
                "pose_mode": pose_mode,
                "intrinsics_mode": "official_scaled_to_resize_640x480",
                "coord_mode": coord_mode,
                "epi_threshold": epi_thr,
                "pose_threshold_px": pose_thr,
                "confidence_threshold": conf_thr,
                "valid_pairs": sum(1 for r in rows if r["metric_status"] == "ok"),
                "mean_matches": float(np.mean([r["num_matches"] for r in rows])) if rows else 0.0,
                "mean_inliers": float(np.mean([r["num_inliers"] for r in rows])) if rows else 0.0,
                "mean_precision": summary["P"],
                "mean_matching_score": summary["MS"],
                "AUC@5": summary["AUC@5"],
                "AUC@10": summary["AUC@10"],
                "AUC@20": summary["AUC@20"],
                "pose_error_R_mean": float(np.mean([r["pose_error_R"] for r in rows if np.isfinite(r["pose_error_R"])])) if rows else float("nan"),
                "pose_error_t_mean": float(np.mean([r["pose_error_t"] for r in rows if np.isfinite(r["pose_error_t"])])) if rows else float("nan"),
            }
        )
        for row in rows:
            per_pair_rows.append({"config_id": config_id, "pose_mode": pose_mode, "coord_mode": coord_mode, "epi_threshold": epi_thr, "pose_threshold_px": pose_thr, "confidence_threshold": conf_thr, **row})
        config_id += 1
    best = max(
        grid_rows,
        key=lambda r: (
            float(r["AUC@20"]),
            float(r["AUC@10"]),
            float(r["mean_inliers"]),
            float(r["mean_precision"]),
            -abs(float(r["confidence_threshold"])),
        ),
    )
    best_pair_rows = [r for r in per_pair_rows if int(r["config_id"]) == int(best["config_id"])]
    return grid_rows, best, best_pair_rows
