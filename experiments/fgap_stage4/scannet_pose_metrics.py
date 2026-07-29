import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class ScanNetPairMeta:
    image0: str
    image1: str
    rot0: int
    rot1: int
    K0: np.ndarray
    K1: np.ndarray
    T_0to1: np.ndarray


def parse_scannet_pair_line(line: str) -> ScanNetPairMeta:
    parts = line.strip().split()
    if len(parts) < 38:
        raise ValueError(f"Expected at least 38 fields, got {len(parts)}")
    image0, image1 = parts[0], parts[1]
    rot0, rot1 = int(float(parts[2])), int(float(parts[3]))
    values = [float(x) for x in parts[4:]]
    K0 = np.asarray(values[0:9], dtype=np.float64).reshape(3, 3)
    K1 = np.asarray(values[9:18], dtype=np.float64).reshape(3, 3)
    T_0to1 = np.asarray(values[18:34], dtype=np.float64).reshape(4, 4)
    return ScanNetPairMeta(image0=image0, image1=image1, rot0=rot0, rot1=rot1, K0=K0, K1=K1, T_0to1=T_0to1)


def load_pair_metadata(pair_list: str, max_pairs: Optional[int] = None) -> List[ScanNetPairMeta]:
    metas: List[ScanNetPairMeta] = []
    with open(pair_list, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            metas.append(parse_scannet_pair_line(line))
            if max_pairs is not None and len(metas) >= int(max_pairs):
                break
    return metas


def pair_id_from_names(image0: str, image1: str) -> str:
    stem0 = image0.rsplit(".", 1)[0]
    stem1 = image1.rsplit(".", 1)[0]
    return f"{stem0}_{stem1}_matches"


def scale_intrinsics(K: np.ndarray, scales: Sequence[float]) -> np.ndarray:
    sx, sy = float(scales[0]), float(scales[1])
    S = np.diag([1.0 / max(sx, 1e-12), 1.0 / max(sy, 1e-12), 1.0])
    return S @ np.asarray(K, dtype=np.float64)


def to_homogeneous(points: np.ndarray) -> np.ndarray:
    return np.concatenate([points, np.ones_like(points[:, :1])], axis=-1)


def compute_epipolar_error(kpts0: np.ndarray, kpts1: np.ndarray, T_0to1: np.ndarray, K0: np.ndarray, K1: np.ndarray) -> np.ndarray:
    if len(kpts0) == 0:
        return np.zeros((0,), dtype=np.float64)
    p0 = (kpts0 - K0[[0, 1], [2, 2]][None]) / K0[[0, 1], [0, 1]][None]
    p1 = (kpts1 - K1[[0, 1], [2, 2]][None]) / K1[[0, 1], [0, 1]][None]
    p0 = to_homogeneous(p0)
    p1 = to_homogeneous(p1)
    t0, t1, t2 = T_0to1[:3, 3]
    t_skew = np.array([[0, -t2, t1], [t2, 0, -t0], [-t1, t0, 0]], dtype=np.float64)
    E = t_skew @ T_0to1[:3, :3]
    Ep0 = p0 @ E.T
    Etp1 = p1 @ E
    p1Ep0 = np.sum(p1 * Ep0, axis=-1)
    denom = (1.0 / np.maximum(Ep0[:, 0] ** 2 + Ep0[:, 1] ** 2, 1e-12)) + (
        1.0 / np.maximum(Etp1[:, 0] ** 2 + Etp1[:, 1] ** 2, 1e-12)
    )
    return p1Ep0**2 * denom


def estimate_pose(kpts0: np.ndarray, kpts1: np.ndarray, K0: np.ndarray, K1: np.ndarray, thresh: float = 1.0, conf: float = 0.99999):
    if len(kpts0) < 5:
        return None
    f_mean = np.mean([K0[0, 0], K1[1, 1], K0[0, 0], K1[1, 1]])
    norm_thresh = thresh / max(float(f_mean), 1e-12)
    p0 = (kpts0 - K0[[0, 1], [2, 2]][None]) / K0[[0, 1], [0, 1]][None]
    p1 = (kpts1 - K1[[0, 1], [2, 2]][None]) / K1[[0, 1], [0, 1]][None]
    E, mask = cv2.findEssentialMat(p0, p1, np.eye(3), threshold=norm_thresh, prob=conf, method=cv2.RANSAC)
    if E is None or mask is None:
        return None
    best_num_inliers = 0
    best = None
    try:
        Es = np.split(E, int(len(E) / 3))
    except Exception:
        Es = [E]
    for E_i in Es:
        n, R, t, _ = cv2.recoverPose(E_i, p0, p1, np.eye(3), 1e9, mask=mask)
        if n > best_num_inliers:
            best_num_inliers = int(n)
            best = (R, t[:, 0], mask.ravel() > 0)
    return best


def angle_error_mat(R1: np.ndarray, R2: np.ndarray) -> float:
    cos = (np.trace(R1.T @ R2) - 1.0) / 2.0
    cos = np.clip(cos, -1.0, 1.0)
    return float(np.rad2deg(abs(np.arccos(cos))))


def angle_error_vec(v1: np.ndarray, v2: np.ndarray) -> float:
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < 1e-12:
        return float("inf")
    return float(np.rad2deg(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))))


def compute_pose_error(T_0to1: np.ndarray, R: np.ndarray, t: np.ndarray) -> Tuple[float, float]:
    R_gt = T_0to1[:3, :3]
    t_gt = T_0to1[:3, 3]
    error_t = angle_error_vec(t, t_gt)
    error_t = min(error_t, 180.0 - error_t)
    error_R = angle_error_mat(R, R_gt)
    return float(error_t), float(error_R)


def pose_auc(errors: Sequence[float], thresholds: Sequence[float]) -> List[float]:
    if not errors:
        return [0.0 for _ in thresholds]
    arr = np.array([float(e) for e in errors], dtype=np.float64)
    arr = arr[np.argsort(arr)]
    recall = (np.arange(len(arr)) + 1) / len(arr)
    arr = np.r_[0.0, arr]
    recall = np.r_[0.0, recall]
    aucs = []
    for threshold in thresholds:
        idx = np.searchsorted(arr, threshold)
        if idx == 0:
            aucs.append(0.0)
            continue
        r = np.r_[recall[:idx], recall[idx - 1]]
        e = np.r_[arr[:idx], threshold]
        aucs.append(float(np.trapz(r, x=e) / threshold))
    return aucs


def evaluate_correspondences(kpts0: np.ndarray, kpts1: np.ndarray, K0: np.ndarray, K1: np.ndarray, T_0to1: np.ndarray, total_keypoints0: int) -> dict:
    if len(kpts0) == 0:
        return {
            "num_matches": 0,
            "num_inliers": 0,
            "precision": 0.0,
            "matching_score": 0.0,
            "pose_error_R": float("inf"),
            "pose_error_t": float("inf"),
            "pose_error_max": float("inf"),
            "metric_status": "no_matches",
            "metric_notes": "No predicted correspondences.",
        }
    epi_err = compute_epipolar_error(kpts0, kpts1, T_0to1, K0, K1)
    correct = epi_err < 5e-4
    num_correct = int(np.sum(correct))
    precision = float(np.mean(correct)) if len(correct) else 0.0
    matching_score = float(num_correct / max(1, int(total_keypoints0)))
    ret = estimate_pose(kpts0, kpts1, K0, K1, thresh=1.0)
    if ret is None:
        err_t, err_R = float("inf"), float("inf")
        status = "pose_failed"
        notes = "Essential matrix pose estimation failed or had fewer than five correspondences."
    else:
        R, t, _ = ret
        err_t, err_R = compute_pose_error(T_0to1, R, t)
        status = "ok"
        notes = ""
    return {
        "num_matches": int(len(kpts0)),
        "num_inliers": num_correct,
        "precision": precision,
        "matching_score": matching_score,
        "pose_error_R": float(err_R),
        "pose_error_t": float(err_t),
        "pose_error_max": float(max(err_R, err_t)),
        "metric_status": status,
        "metric_notes": notes,
    }


def mean_finite(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")
