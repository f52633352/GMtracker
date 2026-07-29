import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from experiments.fgap_stage4.scannet_pose_metrics import load_pair_metadata, pair_id_from_names


def load_superglue_utils(superglue_root: str):
    root = os.path.abspath(superglue_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from models.utils import (  # type: ignore
        compute_epipolar_error,
        compute_pose_error,
        estimate_pose,
        pose_auc,
        read_image,
        rotate_intrinsics,
        rotate_pose_inplane,
        scale_intrinsics,
    )

    return {
        "compute_epipolar_error": compute_epipolar_error,
        "compute_pose_error": compute_pose_error,
        "estimate_pose": estimate_pose,
        "pose_auc": pose_auc,
        "read_image": read_image,
        "rotate_intrinsics": rotate_intrinsics,
        "rotate_pose_inplane": rotate_pose_inplane,
        "scale_intrinsics": scale_intrinsics,
    }


def load_superglue_npz(npz_dir: str, pair_id: str) -> Dict[str, np.ndarray]:
    path = os.path.join(npz_dir, f"{pair_id}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=False)
    matches = data["matches0"] if "matches0" in data.files else data["matches"]
    conf = data["matching_scores0"] if "matching_scores0" in data.files else data["match_confidence"]
    return {
        "path": path,
        "keypoints0": np.asarray(data["keypoints0"], dtype=np.float32),
        "keypoints1": np.asarray(data["keypoints1"], dtype=np.float32),
        "matches": np.asarray(matches, dtype=np.int64),
        "match_confidence": np.asarray(conf, dtype=np.float32),
        "keys": np.asarray(data.files),
    }


def valid_match_arrays(npz: Dict[str, np.ndarray], confidence_threshold: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    kpts0 = np.asarray(npz["keypoints0"], dtype=np.float32)
    kpts1 = np.asarray(npz["keypoints1"], dtype=np.float32)
    matches = np.asarray(npz["matches"], dtype=np.int64)
    conf = np.asarray(npz["match_confidence"], dtype=np.float32)
    valid = (matches > -1) & (matches < len(kpts1)) & (conf >= float(confidence_threshold))
    return kpts0[valid], kpts1[matches[valid]], conf[valid]


def official_scaled_pose(meta, image_root: str, superglue_root: str, resize: Sequence[int] = (640, 480)):
    utils = load_superglue_utils(superglue_root)
    image0, _, scales0 = utils["read_image"](Path(image_root) / meta.image0, "cpu", list(resize), meta.rot0, False)
    image1, _, scales1 = utils["read_image"](Path(image_root) / meta.image1, "cpu", list(resize), meta.rot1, False)
    if image0 is None or image1 is None:
        raise RuntimeError(f"IMAGE_READ_FAILED {meta.image0} {meta.image1}")
    K0 = utils["scale_intrinsics"](np.asarray(meta.K0, dtype=float), scales0)
    K1 = utils["scale_intrinsics"](np.asarray(meta.K1, dtype=float), scales1)
    T = np.asarray(meta.T_0to1, dtype=float).copy()
    if meta.rot0 != 0 or meta.rot1 != 0:
        cam0_T_w = np.eye(4)
        cam1_T_w = T
        if meta.rot0 != 0:
            K0 = utils["rotate_intrinsics"](K0, image0.shape, meta.rot0)
            cam0_T_w = utils["rotate_pose_inplane"](cam0_T_w, meta.rot0)
        if meta.rot1 != 0:
            K1 = utils["rotate_intrinsics"](K1, image1.shape, meta.rot1)
            cam1_T_w = utils["rotate_pose_inplane"](cam1_T_w, meta.rot1)
        T = cam1_T_w @ np.linalg.inv(cam0_T_w)
    return K0, K1, T, image0.shape, image1.shape, scales0, scales1


def evaluate_matches_official_style(
    mkpts0: np.ndarray,
    mkpts1: np.ndarray,
    all_kpts0_count: int,
    K0: np.ndarray,
    K1: np.ndarray,
    T_0to1: np.ndarray,
    superglue_root: str,
    epi_threshold: float = 5e-4,
    pose_thresh_px: float = 1.0,
) -> Dict[str, object]:
    utils = load_superglue_utils(superglue_root)
    if len(mkpts0) == 0:
        return {
            "num_matches": 0,
            "num_inliers": 0,
            "precision": 0.0,
            "matching_score": 0.0,
            "pose_error_R": float("inf"),
            "pose_error_t": float("inf"),
            "pose_error_max": float("inf"),
            "metric_status": "no_matches",
            "metric_notes": "No matches.",
        }
    epi_errs = utils["compute_epipolar_error"](mkpts0, mkpts1, T_0to1, K0, K1)
    correct = epi_errs < float(epi_threshold)
    num_correct = int(np.sum(correct))
    precision = float(np.mean(correct)) if len(correct) else 0.0
    matching_score = float(num_correct / max(1, int(all_kpts0_count)))
    try:
        ret = utils["estimate_pose"](mkpts0, mkpts1, K0, K1, float(pose_thresh_px))
    except Exception as exc:
        ret = None
        pose_note = str(exc)
    else:
        pose_note = ""
    if ret is None:
        err_t, err_R = float("inf"), float("inf")
        status = "pose_failed"
        notes = pose_note or "Essential matrix pose estimation failed."
    else:
        R, t, _ = ret
        err_t, err_R = utils["compute_pose_error"](T_0to1, R, t)
        status = "ok"
        notes = ""
    return {
        "num_matches": int(len(mkpts0)),
        "num_inliers": num_correct,
        "precision": precision,
        "matching_score": matching_score,
        "pose_error_R": float(err_R),
        "pose_error_t": float(err_t),
        "pose_error_max": float(max(err_R, err_t)),
        "metric_status": status,
        "metric_notes": notes,
    }


def summarize_metrics(rows: List[Dict[str, object]], superglue_root: str) -> Dict[str, object]:
    utils = load_superglue_utils(superglue_root)
    errors = [float(r["pose_error_max"]) for r in rows]
    aucs = [100.0 * float(v) for v in utils["pose_auc"](errors, [5, 10, 20])]
    return {
        "num_pairs": len(rows),
        "AUC@5": aucs[0] if aucs else 0.0,
        "AUC@10": aucs[1] if len(aucs) > 1 else 0.0,
        "AUC@20": aucs[2] if len(aucs) > 2 else 0.0,
        "P": 100.0 * float(np.mean([float(r["precision"]) for r in rows])) if rows else 0.0,
        "MS": 100.0 * float(np.mean([float(r["matching_score"]) for r in rows])) if rows else 0.0,
    }


def evaluate_existing_superglue_npz(
    pair_list: str,
    image_root: str,
    superglue_root: str,
    npz_dir: str,
    max_pairs: int = -1,
    confidence_threshold: float = 0.0,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    metas = load_pair_metadata(pair_list, None if max_pairs is None or int(max_pairs) < 0 else int(max_pairs))
    rows = []
    for meta in metas:
        pair_id = pair_id_from_names(meta.image0, meta.image1)
        npz = load_superglue_npz(npz_dir, pair_id)
        K0, K1, T, shape0, shape1, scales0, scales1 = official_scaled_pose(meta, image_root, superglue_root)
        mkpts0, mkpts1, _ = valid_match_arrays(npz, confidence_threshold=confidence_threshold)
        metric = evaluate_matches_official_style(mkpts0, mkpts1, len(npz["keypoints0"]), K0, K1, T, superglue_root)
        rows.append(
            {
                "pair_id": pair_id,
                "image0": meta.image0,
                "image1": meta.image1,
                "confidence_threshold": confidence_threshold,
                "num_keypoints0": int(len(npz["keypoints0"])),
                "num_keypoints1": int(len(npz["keypoints1"])),
                "image0_resized_shape": str(tuple(shape0)),
                "image1_resized_shape": str(tuple(shape1)),
                "scales0": str(tuple(scales0)),
                "scales1": str(tuple(scales1)),
                **metric,
            }
        )
    return rows, summarize_metrics(rows, superglue_root)
