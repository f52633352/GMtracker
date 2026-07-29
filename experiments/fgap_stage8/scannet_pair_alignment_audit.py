import os
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from experiments.fgap_stage4.scannet_pose_metrics import load_pair_metadata, pair_id_from_names
from experiments.fgap_stage8.scannet_superglue_eval_adapter import load_superglue_npz


def image_size(path: str):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return int(img.shape[1]), int(img.shape[0])


def audit_pair_alignment(pair_list: str, image_root: str, superglue_npz_dir: str, max_pairs: int = -1) -> Dict[str, List[Dict[str, object]]]:
    metas = load_pair_metadata(pair_list, None if int(max_pairs) < 0 else int(max_pairs))
    pair_rows = []
    npz_rows = []
    range_rows = []
    align_rows = []
    thresh_rows = []
    for order, meta in enumerate(metas):
        pair_id = pair_id_from_names(meta.image0, meta.image1)
        img0_path = Path(image_root) / meta.image0
        img1_path = Path(image_root) / meta.image1
        size0 = image_size(str(img0_path))
        size1 = image_size(str(img1_path))
        npz_path = os.path.join(superglue_npz_dir, f"{pair_id}.npz")
        npz_exists = os.path.exists(npz_path)
        pair_rows.append(
            {
                "pair_order": order,
                "pair_id": pair_id,
                "image0": meta.image0,
                "image1": meta.image1,
                "image0_path_exists": img0_path.exists(),
                "image1_path_exists": img1_path.exists(),
                "original_image0_size": "" if size0 is None else f"{size0[0]}x{size0[1]}",
                "original_image1_size": "" if size1 is None else f"{size1[0]}x{size1[1]}",
                "rot0": meta.rot0,
                "rot1": meta.rot1,
                "K0_available": meta.K0.shape == (3, 3),
                "K1_available": meta.K1.shape == (3, 3),
                "relative_pose_available": meta.T_0to1.shape == (4, 4),
                "pose_direction_assumed": "T_0to1_from_pair_list",
                "line_has_resize_metadata": False,
            }
        )
        if not npz_exists:
            npz_rows.append({"pair_id": pair_id, "npz_exists": False, "npz_path": npz_path})
            align_rows.append({"pair_id": pair_id, "alignment_pass": False, "invalid_reason": "NPZ_MISSING"})
            continue
        npz = load_superglue_npz(superglue_npz_dir, pair_id)
        k0, k1 = npz["keypoints0"], npz["keypoints1"]
        matches = npz["matches"]
        conf = npz["match_confidence"]
        valid = matches > -1
        npz_rows.append(
            {
                "pair_id": pair_id,
                "npz_exists": True,
                "npz_path": npz_path,
                "npz_keys": " ".join(map(str, npz["keys"])),
                "keypoints0_shape": str(tuple(k0.shape)),
                "keypoints1_shape": str(tuple(k1.shape)),
                "matches_shape": str(tuple(matches.shape)),
                "matching_scores_shape": str(tuple(conf.shape)),
            }
        )
        range_rows.append(
            {
                "pair_id": pair_id,
                "keypoints0_min_x": float(np.min(k0[:, 0])) if len(k0) else np.nan,
                "keypoints0_max_x": float(np.max(k0[:, 0])) if len(k0) else np.nan,
                "keypoints0_min_y": float(np.min(k0[:, 1])) if len(k0) else np.nan,
                "keypoints0_max_y": float(np.max(k0[:, 1])) if len(k0) else np.nan,
                "keypoints1_min_x": float(np.min(k1[:, 0])) if len(k1) else np.nan,
                "keypoints1_max_x": float(np.max(k1[:, 0])) if len(k1) else np.nan,
                "keypoints1_min_y": float(np.min(k1[:, 1])) if len(k1) else np.nan,
                "keypoints1_max_y": float(np.max(k1[:, 1])) if len(k1) else np.nan,
                "coordinate_range_inferred": "resized_640x480_like" if len(k0) and np.max(k0[:, 0]) <= 640 and np.max(k0[:, 1]) <= 480 else "unknown_or_original",
            }
        )
        align_pass = len(matches) == len(k0) and np.all((matches[valid] >= 0) & (matches[valid] < len(k1)))
        align_rows.append(
            {
                "pair_id": pair_id,
                "npz_filename_matches_pair_id": Path(npz_path).stem == pair_id,
                "matches0_interpretation": "matches0[i]_is_index_in_image1",
                "valid_match_index_range": bool(align_pass),
                "alignment_pass": bool(align_pass),
                "invalid_reason": "" if align_pass else "MATCH_INDEX_RANGE_INVALID",
            }
        )
        for thr in [0.0, 0.1, 0.2]:
            thresh_rows.append(
                {
                    "pair_id": pair_id,
                    "confidence_threshold": thr,
                    "num_valid_matches": int(np.sum(valid & (conf >= thr))),
                }
            )
    return {
        "pair_list_parsed": pair_rows,
        "npz_key_audit": npz_rows,
        "image_size_keypoint_range_audit": range_rows,
        "pair_npz_alignment_audit": align_rows,
        "match_count_by_threshold": thresh_rows,
    }
