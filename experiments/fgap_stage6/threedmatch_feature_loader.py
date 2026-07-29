import json
import os
import struct
from typing import Dict, Iterable, List, Optional

import numpy as np


def workspace_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def resolve_existing_path(raw_path: str, search_roots: Iterable[str]) -> Optional[str]:
    if not raw_path:
        return None
    normalized = raw_path.replace("/", os.sep)
    candidates = []
    if os.path.isabs(normalized):
        candidates.append(normalized)
    for root in search_roots:
        root_abs = os.path.abspath(root)
        candidates.append(os.path.join(root_abs, normalized))
        if normalized.lower().startswith("data" + os.sep + "3dmatch" + os.sep):
            candidates.append(os.path.join(root_abs, normalized.split(os.sep, 1)[1]))
        if normalized.lower().startswith("data" + os.sep + "3dmatch"):
            candidates.append(os.path.join(root_abs, normalized.replace("data" + os.sep + "3DMatch", "3DMatch", 1)))
            candidates.append(os.path.join(root_abs, normalized.replace("data" + os.sep + "3dmatch", "3DMatch", 1)))
    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    return None


def read_jsonl(path: str, limit: Optional[int] = None) -> List[Dict[str, object]]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_keypoints_bin(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.float32)
    if data.size < 4:
        raise ValueError(f"Invalid keypoint binary file: {path}")
    count = int(round(float(data[0])))
    payload = data[1:]
    if count > 0 and payload.size == count * 3:
        return payload.reshape(count, 3).astype(np.float32)
    if payload.size % 3 == 0:
        return payload.reshape(-1, 3).astype(np.float32)
    raise ValueError(f"Cannot infer keypoint shape for {path}: {data.size} floats")


def load_descriptor_bin(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.float32)
    if data.size < 3:
        raise ValueError(f"Invalid descriptor binary file: {path}")
    count = int(round(float(data[0])))
    dim = int(round(float(data[1])))
    payload = data[2:]
    if count > 0 and dim > 0 and payload.size == count * dim:
        return l2_normalize(payload.reshape(count, dim).astype(np.float32))
    if dim > 0 and payload.size % dim == 0:
        return l2_normalize(payload.reshape(-1, dim).astype(np.float32))
    raise ValueError(f"Cannot infer descriptor shape for {path}: {data.size} floats")


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norm, eps)


def coordinate_features(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return np.zeros((0, 7), dtype=np.float32)
    center = np.mean(pts, axis=0, keepdims=True)
    scale = np.std(pts, axis=0, keepdims=True) + 1e-6
    norm_xyz = (pts - center) / scale
    radius = np.linalg.norm(norm_xyz, axis=1, keepdims=True)
    return l2_normalize(np.concatenate([norm_xyz, radius, norm_xyz * norm_xyz], axis=1))


def load_npz_feature_pair(path: str) -> Optional[Dict[str, object]]:
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        point0_key = next((k for k in ("points0", "keypoints0", "xyz0") if k in keys), None)
        point1_key = next((k for k in ("points1", "keypoints1", "xyz1") if k in keys), None)
        desc0_key = next((k for k in ("descriptors0", "desc0", "features0") if k in keys), None)
        desc1_key = next((k for k in ("descriptors1", "desc1", "features1") if k in keys), None)
        if point0_key is None or point1_key is None or desc0_key is None or desc1_key is None:
            return None
        out: Dict[str, object] = {
            "points0": np.asarray(data[point0_key], dtype=np.float32),
            "points1": np.asarray(data[point1_key], dtype=np.float32),
            "features0": l2_normalize(np.asarray(data[desc0_key], dtype=np.float32)),
            "features1": l2_normalize(np.asarray(data[desc1_key], dtype=np.float32)),
            "feature_mode": "descriptor_npz",
        }
        if "matches0" in keys:
            out["matches0"] = np.asarray(data["matches0"], dtype=np.int64).reshape(-1)
        elif "correspondences" in keys:
            corr = np.asarray(data["correspondences"], dtype=np.int64)
            matches0 = np.full((out["points0"].shape[0],), -1, dtype=np.int64)
            if corr.ndim == 2 and corr.shape[1] >= 2:
                for src, tgt in corr[:, :2]:
                    if 0 <= int(src) < len(matches0) and 0 <= int(tgt) < out["points1"].shape[0]:
                        matches0[int(src)] = int(tgt)
                out["matches0"] = matches0
        for key in ("transform", "T_gt", "gt_transform"):
            if key in keys:
                out["gt_transform"] = np.asarray(data[key], dtype=np.float64).reshape(4, 4)
                break
        return out


def load_ply_xyz(path: str, max_vertices: Optional[int] = None) -> np.ndarray:
    with open(path, "rb") as handle:
        header_lines = []
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"Invalid PLY header: {path}")
            text = line.decode("ascii", errors="ignore").strip()
            header_lines.append(text)
            if text == "end_header":
                break
        vertex_count = 0
        fmt = "ascii"
        properties = []
        in_vertex = False
        for text in header_lines:
            parts = text.split()
            if len(parts) >= 2 and parts[0] == "format":
                fmt = parts[1]
            elif len(parts) >= 3 and parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif in_vertex and len(parts) >= 3 and parts[0] == "property":
                properties.append((parts[1], parts[2]))
        if max_vertices is not None:
            vertex_count = min(vertex_count, max_vertices)
        xyz_indices = [idx for idx, (_, name) in enumerate(properties) if name in ("x", "y", "z")]
        if len(xyz_indices) < 3:
            raise ValueError(f"PLY vertex x/y/z properties not found: {path}")
        if fmt == "ascii":
            points = []
            for _ in range(vertex_count):
                parts = handle.readline().decode("ascii", errors="ignore").strip().split()
                if len(parts) >= len(properties):
                    points.append([float(parts[xyz_indices[0]]), float(parts[xyz_indices[1]]), float(parts[xyz_indices[2]])])
            return np.asarray(points, dtype=np.float32)
        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format {fmt}: {path}")
        type_map = {
            "float": ("f", 4),
            "float32": ("f", 4),
            "double": ("d", 8),
            "float64": ("d", 8),
            "uchar": ("B", 1),
            "uint8": ("B", 1),
            "char": ("b", 1),
            "int8": ("b", 1),
            "ushort": ("H", 2),
            "uint16": ("H", 2),
            "short": ("h", 2),
            "int16": ("h", 2),
            "uint": ("I", 4),
            "uint32": ("I", 4),
            "int": ("i", 4),
            "int32": ("i", 4),
        }
        fmt_chars = []
        for type_name, _ in properties:
            if type_name not in type_map:
                raise ValueError(f"Unsupported PLY property type {type_name}: {path}")
            fmt_chars.append(type_map[type_name][0])
        row_struct = struct.Struct("<" + "".join(fmt_chars))
        points = []
        for _ in range(vertex_count):
            values = row_struct.unpack(handle.read(row_struct.size))
            points.append([values[xyz_indices[0]], values[xyz_indices[1]], values[xyz_indices[2]]])
        return np.asarray(points, dtype=np.float32)
