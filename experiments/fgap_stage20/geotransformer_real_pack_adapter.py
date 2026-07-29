from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch


def read_manifest(path: Path, max_pairs: int) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= max_pairs:
                break
    return rows


def resolve_fragment_path(raw_path: str, data_root: Path) -> Path:
    raw = Path(raw_path.replace("\\", "/"))
    parts = raw.parts
    if "3DMatch" in parts:
        idx = parts.index("3DMatch")
        suffix = Path(*parts[idx + 1 :])
        return data_root / suffix
    if len(parts) >= 2 and parts[0].lower() == "data":
        return data_root / Path(*parts[1:])
    return data_root / raw.name


def load_points_with_open3d(path: Path) -> np.ndarray:
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(path))
    points = np.asarray(pcd.points, dtype=np.float32)
    return points


def deterministic_limit(points: np.ndarray, point_limit: int | None) -> np.ndarray:
    if point_limit is None or points.shape[0] <= point_limit:
        return points
    indices = np.linspace(0, points.shape[0] - 1, point_limit, dtype=np.int64)
    return points[indices]


def make_item(pair: Dict[str, object], data_root: Path, point_limit: int | None = 30000) -> Tuple[Dict[str, object], Dict[str, object]]:
    src_path = resolve_fragment_path(str(pair["source_fragment"]), data_root)
    ref_path = resolve_fragment_path(str(pair["target_fragment"]), data_root)
    src_points = deterministic_limit(load_points_with_open3d(src_path), point_limit)
    ref_points = deterministic_limit(load_points_with_open3d(ref_path), point_limit)
    transform = np.asarray(pair["gt_transform"], dtype=np.float32)

    item = {
        "ref_points": ref_points.astype(np.float32),
        "src_points": src_points.astype(np.float32),
        "ref_feats": np.ones((ref_points.shape[0], 1), dtype=np.float32),
        "src_feats": np.ones((src_points.shape[0], 1), dtype=np.float32),
        "transform": transform.astype(np.float32),
        "scene_name": str(pair.get("scene_id", "")),
        "pair_id": str(pair.get("pair_id", "")),
        "ref_path": str(ref_path),
        "src_path": str(src_path),
    }
    audit = {
        "pair_id": str(pair.get("pair_id", "")),
        "scene": str(pair.get("scene_id", "")),
        "source_fragment": str(pair.get("source_fragment", "")),
        "target_fragment": str(pair.get("target_fragment", "")),
        "resolved_src_path": str(src_path),
        "resolved_ref_path": str(ref_path),
        "src_exists": src_path.exists(),
        "ref_exists": ref_path.exists(),
        "src_points": int(src_points.shape[0]),
        "ref_points": int(ref_points.shape[0]),
        "transform_shape": "x".join(str(x) for x in transform.shape),
        "has_gt_transform": bool(np.isfinite(transform).all() and transform.shape == (4, 4)),
        "num_eval_correspondences": int(pair.get("num_eval_correspondences", 0) or 0),
        "exact_pir_labels": False,
    }
    return item, audit


def validate_item(item: Dict[str, object]) -> Dict[str, object]:
    required = ["ref_points", "src_points", "ref_feats", "src_feats", "transform"]
    missing = [key for key in required if key not in item]
    result: Dict[str, object] = {
        "pair_id": item.get("pair_id", ""),
        "required_keys_present": not missing,
        "missing_keys": ";".join(missing),
        "ref_points_shape": shape_str(item.get("ref_points")),
        "src_points_shape": shape_str(item.get("src_points")),
        "ref_feats_shape": shape_str(item.get("ref_feats")),
        "src_feats_shape": shape_str(item.get("src_feats")),
        "transform_shape": shape_str(item.get("transform")),
        "finite_values": True,
        "point_count_positive": True,
    }
    for key in required:
        value = item.get(key)
        if isinstance(value, np.ndarray):
            result["finite_values"] = bool(result["finite_values"] and np.isfinite(value).all())
    result["point_count_positive"] = bool(item["ref_points"].shape[0] > 0 and item["src_points"].shape[0] > 0)
    result["valid"] = bool(result["required_keys_present"] and result["finite_values"] and result["point_count_positive"])
    return result


def shape_str(value: object) -> str:
    if isinstance(value, np.ndarray):
        return "x".join(str(x) for x in value.shape)
    return ""


def save_items(items: Iterable[Dict[str, object]], out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for index, item in enumerate(items):
        pair_id = str(item.get("pair_id", f"pair_{index}")).replace("/", "_").replace("\\", "_")
        path = out_dir / f"{index:03d}_{pair_id}.pth"
        torch.save(item, path)
        paths.append(path)
    return paths
