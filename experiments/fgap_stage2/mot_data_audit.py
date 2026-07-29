import json
import os
from typing import Dict, Iterable, List, Optional

import numpy as np


DEFAULT_MOT_ROOTS = ["data/MOT17/train", "data/MOT17/test"]
DEFAULT_NPY_ROOTS = ["npy", "npy/npytrain", "npy/npyval_tracktor", "npy/npytest_tracktor"]
DEFAULT_CHECKPOINT_ROOTS = ["experiments/moving/params", "experiments/static/params"]


def _path_info(path: str) -> Dict[str, object]:
    exists = os.path.exists(path)
    return {
        "path": path,
        "exists": exists,
        "is_dir": os.path.isdir(path) if exists else False,
    }


def _find_files(roots: Iterable[str], suffix: str, limit: int = 500) -> List[str]:
    files: List[str] = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for filename in filenames:
                if filename.lower().endswith(suffix.lower()):
                    files.append(os.path.join(dirpath, filename))
                    if len(files) >= limit:
                        return sorted(files)
    return sorted(files)


def infer_npy_layout(path: str) -> Dict[str, object]:
    info: Dict[str, object] = {
        "path": path,
        "loadable": False,
        "shape": None,
        "feature_start": None,
        "feature_dim": None,
        "identity_column": 1,
        "labeled_candidate": False,
        "suitable_for_labeled_pairwise": False,
        "reason": "",
    }
    try:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        info["loadable"] = True
        info["shape"] = list(arr.shape)
        if arr.ndim != 2 or arr.shape[1] < 10:
            info["reason"] = "expected a 2D MOT-like numeric array with at least 10 columns"
            return info
        cols = int(arr.shape[1])
        if cols - 9 == 512:
            feature_start = 9
        elif cols - 10 == 512:
            feature_start = 10
        elif cols - 9 > 128:
            feature_start = 9
        elif cols - 10 > 128:
            feature_start = 10
        else:
            info["reason"] = "could not infer a ReID feature block"
            return info
        feature_dim = cols - feature_start
        info["feature_start"] = feature_start
        info["feature_dim"] = feature_dim
        if feature_dim != 512:
            info["reason"] = f"feature_dim={feature_dim}; Stage 2A adapter currently requires 512"
            return info

        ids = np.asarray(arr[:, 1])
        finite = np.isfinite(ids)
        integer_like = finite.all() and np.allclose(ids, np.round(ids))
        if not integer_like:
            info["reason"] = "identity column is not integer-like"
            return info
        unique, counts = np.unique(ids.astype(np.int64), return_counts=True)
        repeated = int(np.sum(counts > 1))
        filename = os.path.basename(path).lower()
        labelish_name = filename.endswith("-gt.npy") or "-gt" in filename or "gt.npy" in filename
        info["labeled_candidate"] = bool(labelish_name or repeated > 0)
        info["repeated_identity_count"] = repeated
        if repeated <= 0:
            info["reason"] = "no repeated identities across rows"
            return info
        info["suitable_for_labeled_pairwise"] = True
        info["reason"] = "usable labeled MOT-like feature file"
        return info
    except Exception as exc:
        info["reason"] = f"failed to inspect npy: {type(exc).__name__}: {exc}"
        return info


def run_data_audit(
    output_dir: str,
    mot_root: Optional[str] = None,
    npy_root: Optional[str] = None,
    checkpoint_dir: Optional[str] = None,
) -> Dict[str, object]:
    mot_roots = [mot_root] if mot_root else DEFAULT_MOT_ROOTS
    npy_roots = [npy_root] if npy_root else DEFAULT_NPY_ROOTS
    checkpoint_roots = [checkpoint_dir] if checkpoint_dir else DEFAULT_CHECKPOINT_ROOTS

    npy_files = _find_files(npy_roots, ".npy")
    checkpoint_files = _find_files(checkpoint_roots, "params.pt")
    npy_infos = [infer_npy_layout(path) for path in npy_files]
    usable = [info for info in npy_infos if info.get("suitable_for_labeled_pairwise")]
    detection_only = [
        info for info in npy_infos
        if info.get("loadable") and not info.get("suitable_for_labeled_pairwise")
    ]

    audit = {
        "mot_roots": [_path_info(path) for path in mot_roots],
        "npy_roots": [_path_info(path) for path in npy_roots],
        "checkpoint_roots": [_path_info(path) for path in checkpoint_roots],
        "npy_file_count": len(npy_files),
        "checkpoint_file_count": len(checkpoint_files),
        "npy_files": npy_infos,
        "usable_labeled_files": usable,
        "detection_or_unsupported_files": detection_only,
        "checkpoint_files": checkpoint_files,
        "has_usable_labeled_pairwise_data": bool(usable),
    }
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "data_audit.json"), "w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
    write_audit_markdown(audit, os.path.join(output_dir, "data_audit.md"))
    return audit


def write_audit_markdown(audit: Dict[str, object], path: str) -> None:
    lines = [
        "# Stage 2A Data Audit",
        "",
        f"Usable labeled pairwise data found: {audit['has_usable_labeled_pairwise_data']}.",
        f"NPY files inspected: {audit['npy_file_count']}.",
        f"Checkpoint files found: {audit['checkpoint_file_count']}.",
        "",
        "## MOT Roots",
        "",
    ]
    for item in audit["mot_roots"]:
        lines.append(f"- `{item['path']}` exists={item['exists']} is_dir={item['is_dir']}")
    lines.extend(["", "## NPY Roots", ""])
    for item in audit["npy_roots"]:
        lines.append(f"- `{item['path']}` exists={item['exists']} is_dir={item['is_dir']}")
    lines.extend(["", "## Checkpoint Roots", ""])
    for item in audit["checkpoint_roots"]:
        lines.append(f"- `{item['path']}` exists={item['exists']} is_dir={item['is_dir']}")
    lines.extend(["", "## Usable Labeled Files", ""])
    usable = audit["usable_labeled_files"]
    if usable:
        for item in usable[:20]:
            lines.append(
                f"- `{item['path']}` shape={item['shape']} feature_start={item['feature_start']} feature_dim={item['feature_dim']}"
            )
    else:
        lines.append("No usable labeled MOT feature `.npy` file was found.")
    lines.extend(
        [
            "",
            "## Data Requirements",
            "",
            "- MOT17 train sequence folders are recommended under `data/MOT17/train`.",
            "- Labeled feature `.npy` files are required for accuracy, preferably `*-gt.npy` or equivalent arrays with frame, identity, bbox, and 512-D ReID feature columns.",
            "- A checkpoint `params.pt` is optional for adapter smoke tests, but needed for final real-model conclusions.",
            "",
        ]
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

