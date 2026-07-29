import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def _stable_pair_id(image0: str, image1: str) -> str:
    return f"{Path(image0).stem}_{Path(image1).stem}"


def read_pair_lines(pair_list: str, max_pairs: int) -> List[List[str]]:
    pairs: List[List[str]] = []
    with open(pair_list, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            pairs.append(parts)
            if len(pairs) >= max_pairs:
                break
    return pairs


def load_previous_matches(previous_npz_dir: Optional[str], pair_id: str, n0: int, n1: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
    if not previous_npz_dir:
        return None, None, False
    path = os.path.join(previous_npz_dir, f"{pair_id}_matches.npz")
    if not os.path.exists(path):
        return None, None, False
    try:
        with np.load(path, allow_pickle=False) as data:
            if "matches0" in data:
                matches = np.asarray(data["matches0"], dtype=np.int64).reshape(-1)
            elif "matches" in data:
                matches = np.asarray(data["matches"], dtype=np.int64).reshape(-1)
            else:
                return None, None, False
            if len(matches) != n0:
                return None, None, False
            matches = np.where((matches >= 0) & (matches < n1), matches, -1).astype(np.int64)
            if "matching_scores0" in data:
                scores = np.asarray(data["matching_scores0"], dtype=np.float32).reshape(-1)
            elif "match_confidence" in data:
                scores = np.asarray(data["match_confidence"], dtype=np.float32).reshape(-1)
            else:
                scores = np.zeros((n0,), dtype=np.float32)
            if len(scores) != n0:
                scores = np.zeros((n0,), dtype=np.float32)
            return matches, scores, True
    except Exception:
        return None, None, False


def _to_numpy(pred: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for key, value in pred.items():
        arr = value[0].detach().cpu().numpy()
        if key.startswith("descriptors") and arr.ndim == 2:
            arr = arr.T
        out[key] = arr
    return out


def extract_descriptor_pairs(
    superglue_root: str,
    image_root: str,
    pair_list: str,
    output_dir: str,
    previous_npz_dir: Optional[str] = None,
    max_pairs: int = 15,
    max_keypoints: int = 128,
    resize: Sequence[int] = (640, 480),
    keypoint_threshold: float = 0.005,
    nms_radius: int = 4,
    match_threshold: float = 0.2,
    force_cpu: bool = True,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Run SuperPoint/SuperGlue and save descriptors without modifying SuperGlue."""
    os.makedirs(output_dir, exist_ok=True)
    sg_root = os.path.abspath(superglue_root)
    if sg_root not in sys.path:
        sys.path.insert(0, sg_root)

    from models.matching import Matching
    from models.utils import read_image

    device = "cuda" if torch.cuda.is_available() and not force_cpu else "cpu"
    config = {
        "superpoint": {
            "nms_radius": int(nms_radius),
            "keypoint_threshold": float(keypoint_threshold),
            "max_keypoints": int(max_keypoints),
        },
        "superglue": {
            "weights": "indoor",
            "sinkhorn_iterations": 20,
            "match_threshold": float(match_threshold),
        },
    }
    start_load = time.perf_counter()
    torch.set_grad_enabled(False)
    matching = Matching(config).eval().to(device)
    model_load_sec = time.perf_counter() - start_load

    rows: List[Dict[str, object]] = []
    pairs = read_pair_lines(pair_list, max_pairs=max_pairs)
    total_start = time.perf_counter()
    for pair in pairs:
        image0, image1 = pair[:2]
        pair_id = _stable_pair_id(image0, image1)
        out_path = os.path.join(output_dir, f"{pair_id}_matches.npz")
        frame_start = time.perf_counter()
        img0, tensor0, scales0 = read_image(Path(image_root) / image0, device, list(resize), 0, False)
        img1, tensor1, scales1 = read_image(Path(image_root) / image1, device, list(resize), 0, False)
        if img0 is None or img1 is None:
            rows.append(
                {
                    "pair_id": pair_id,
                    "image0": image0,
                    "image1": image1,
                    "n_keypoints0": 0,
                    "n_keypoints1": 0,
                    "descriptor_shape0": "",
                    "descriptor_shape1": "",
                    "has_matches": False,
                    "has_nan": False,
                    "has_inf": False,
                    "runtime_ms": (time.perf_counter() - frame_start) * 1000.0,
                    "status": "image_load_failed",
                }
            )
            continue

        pred = matching({"image0": tensor0, "image1": tensor1})
        pred_np = _to_numpy(pred)
        k0 = np.asarray(pred_np["keypoints0"], dtype=np.float32)
        k1 = np.asarray(pred_np["keypoints1"], dtype=np.float32)
        d0 = np.asarray(pred_np["descriptors0"], dtype=np.float32)
        d1 = np.asarray(pred_np["descriptors1"], dtype=np.float32)
        s0 = np.asarray(pred_np["scores0"], dtype=np.float32)
        s1 = np.asarray(pred_np["scores1"], dtype=np.float32)
        matches = np.asarray(pred_np["matches0"], dtype=np.int64).reshape(-1)
        match_scores = np.asarray(pred_np["matching_scores0"], dtype=np.float32).reshape(-1)

        prev_matches, prev_scores, used_previous = load_previous_matches(previous_npz_dir, pair_id, k0.shape[0], k1.shape[0])
        if prev_matches is not None:
            matches = prev_matches
            match_scores = prev_scores if prev_scores is not None else match_scores

        has_nan = bool(np.isnan(k0).any() or np.isnan(k1).any() or np.isnan(d0).any() or np.isnan(d1).any())
        has_inf = bool(np.isinf(k0).any() or np.isinf(k1).any() or np.isinf(d0).any() or np.isinf(d1).any())
        np.savez(
            out_path,
            keypoints0=k0,
            keypoints1=k1,
            descriptors0=d0,
            descriptors1=d1,
            scores0=s0,
            scores1=s1,
            matches0=matches,
            matches=matches,
            matching_scores0=match_scores,
            match_confidence=match_scores,
            image0=np.asarray(image0),
            image1=np.asarray(image1),
            scales0=np.asarray(scales0, dtype=np.float32),
            scales1=np.asarray(scales1, dtype=np.float32),
            used_previous_matches=np.asarray(used_previous),
        )
        rows.append(
            {
                "pair_id": pair_id,
                "image0": image0,
                "image1": image1,
                "n_keypoints0": int(k0.shape[0]),
                "n_keypoints1": int(k1.shape[0]),
                "descriptor_shape0": "x".join(str(x) for x in d0.shape),
                "descriptor_shape1": "x".join(str(x) for x in d1.shape),
                "has_matches": bool(np.any(matches >= 0)),
                "used_previous_matches": bool(used_previous),
                "has_nan": has_nan,
                "has_inf": has_inf,
                "runtime_ms": (time.perf_counter() - frame_start) * 1000.0,
                "status": "ok",
            }
        )

    meta = {
        "device": device,
        "model_load_sec": model_load_sec,
        "total_runtime_sec": time.perf_counter() - total_start,
        "pairs_requested": len(pairs),
        "pairs_written": int(sum(row.get("status") == "ok" for row in rows)),
        "max_keypoints": int(max_keypoints),
        "resize": list(resize),
        "keypoint_threshold": float(keypoint_threshold),
        "nms_radius": int(nms_radius),
        "match_threshold": float(match_threshold),
    }
    return rows, meta
