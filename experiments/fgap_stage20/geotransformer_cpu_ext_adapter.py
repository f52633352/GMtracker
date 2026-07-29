from __future__ import annotations

import sys
import types
from typing import Dict, List

import numpy as np
import torch


def _grid_subsampling(points: torch.Tensor, lengths: torch.Tensor, voxel_size: float):
    device = points.device
    dtype = points.dtype
    points_np = points.detach().cpu().numpy()
    lengths_np = lengths.detach().cpu().numpy().astype(np.int64)
    out_points: List[np.ndarray] = []
    out_lengths: List[int] = []
    start = 0
    for length in lengths_np:
        cur = points_np[start : start + length]
        start += length
        if cur.size == 0:
            out_points.append(cur.reshape(0, 3))
            out_lengths.append(0)
            continue
        voxels = np.floor(cur / float(voxel_size)).astype(np.int64)
        _, inverse = np.unique(voxels, axis=0, return_inverse=True)
        sums = np.zeros((inverse.max() + 1, 3), dtype=np.float64)
        counts = np.bincount(inverse).astype(np.float64)
        np.add.at(sums, inverse, cur)
        subsampled = (sums / counts[:, None]).astype(np.float32)
        out_points.append(subsampled)
        out_lengths.append(int(subsampled.shape[0]))
    merged = np.concatenate(out_points, axis=0) if out_points else np.empty((0, 3), dtype=np.float32)
    return torch.as_tensor(merged, dtype=dtype, device=device), torch.as_tensor(out_lengths, dtype=lengths.dtype, device=device)


def _radius_neighbors(
    q_points: torch.Tensor,
    s_points: torch.Tensor,
    q_lengths: torch.Tensor,
    s_lengths: torch.Tensor,
    radius: float,
):
    from sklearn.neighbors import NearestNeighbors

    device = q_points.device
    q_np = q_points.detach().cpu().numpy()
    s_np = s_points.detach().cpu().numpy()
    q_lengths_np = q_lengths.detach().cpu().numpy().astype(np.int64)
    s_lengths_np = s_lengths.detach().cpu().numpy().astype(np.int64)
    all_rows: List[np.ndarray] = []
    max_k = 1
    q_start = 0
    s_start = 0
    sentinel = int(s_points.shape[0])
    for q_len, s_len in zip(q_lengths_np, s_lengths_np):
        q_cur = q_np[q_start : q_start + q_len]
        s_cur = s_np[s_start : s_start + s_len]
        if q_len == 0 or s_len == 0:
            rows = [np.array([], dtype=np.int64) for _ in range(q_len)]
        else:
            nn = NearestNeighbors(radius=float(radius), algorithm="kd_tree")
            nn.fit(s_cur)
            neighborhoods = nn.radius_neighbors(q_cur, return_distance=False)
            rows = [np.asarray(row, dtype=np.int64) + s_start for row in neighborhoods]
        for row in rows:
            max_k = max(max_k, int(row.shape[0]))
            all_rows.append(row)
        q_start += q_len
        s_start += s_len
    padded = np.full((len(all_rows), max_k), sentinel, dtype=np.int64)
    for idx, row in enumerate(all_rows):
        if row.shape[0] > 0:
            padded[idx, : row.shape[0]] = row
    return torch.as_tensor(padded, dtype=torch.long, device=device)


def install_cpu_smoke_adapter() -> Dict[str, object]:
    module = types.ModuleType("geotransformer.ext")
    module.grid_subsampling = _grid_subsampling
    module.radius_neighbors = _radius_neighbors
    sys.modules["geotransformer.ext"] = module
    if "ipdb" not in sys.modules:
        ipdb_stub = types.ModuleType("ipdb")
        ipdb_stub.set_trace = lambda *args, **kwargs: None  # noqa: ARG005
        sys.modules["ipdb"] = ipdb_stub
    if "matplotlib" not in sys.modules:
        mpl_stub = types.ModuleType("matplotlib")
        colors_stub = types.ModuleType("matplotlib.colors")
        colors_stub.CSS4_COLORS = {
            "red": "#ff0000",
            "green": "#008000",
            "blue": "#0000ff",
            "yellow": "#ffff00",
            "black": "#000000",
            "white": "#ffffff",
        }

        def _to_rgb(value):  # noqa: ANN001
            if isinstance(value, str) and value.startswith("#") and len(value) == 7:
                return tuple(int(value[i : i + 2], 16) / 255.0 for i in (1, 3, 5))
            if isinstance(value, (tuple, list)) and len(value) == 3:
                return tuple(float(x) for x in value)
            return (0.0, 0.0, 0.0)

        colors_stub.to_rgb = _to_rgb
        pyplot_stub = types.ModuleType("matplotlib.pyplot")
        pyplot_stub.figure = lambda *args, **kwargs: None  # noqa: ARG005
        pyplot_stub.show = lambda *args, **kwargs: None  # noqa: ARG005
        pyplot_stub.close = lambda *args, **kwargs: None  # noqa: ARG005
        mpl_stub.colors = colors_stub
        sys.modules["matplotlib"] = mpl_stub
        sys.modules["matplotlib.colors"] = colors_stub
        sys.modules["matplotlib.pyplot"] = pyplot_stub
    return {
        "adapter": "GEOTRANSFORMER_CPU_SMOKE_ADAPTER",
        "operators": ["grid_subsampling", "radius_neighbors"],
        "notes": "Pure Python CPU smoke adapter injected via sys.modules; no upstream source files modified.",
    }


def patch_torch_cuda_noop_for_cpu_smoke() -> Dict[str, object]:
    if torch.cuda.is_available():
        return {"patched": False, "reason": "cuda_available"}

    def _cuda_noop(self, *args, **kwargs):  # noqa: ANN001, ARG001
        return self

    torch.Tensor.cuda = _cuda_noop  # type: ignore[method-assign]
    return {
        "patched": True,
        "reason": "cpu_only_smoke",
        "notes": "Patched torch.Tensor.cuda to no-op inside this process to bypass GeoTransformer hardcoded CPU->CUDA SVD calls.",
    }


def patch_torch_view_fallback_for_cpu_smoke() -> Dict[str, object]:
    original_view = torch.Tensor.view

    if getattr(torch.Tensor.view, "_stage20f_view_fallback", False):
        return {"patched": False, "reason": "already_patched"}

    def _view_with_reshape_fallback(self, *shape):  # noqa: ANN001
        try:
            return original_view(self, *shape)
        except RuntimeError as exc:
            if "view size is not compatible" in str(exc):
                return self.reshape(*shape)
            raise

    _view_with_reshape_fallback._stage20f_view_fallback = True  # type: ignore[attr-defined]
    torch.Tensor.view = _view_with_reshape_fallback  # type: ignore[method-assign]
    return {
        "patched": True,
        "reason": "torch_2_noncontiguous_view_compat",
        "notes": "Patched torch.Tensor.view to fall back to reshape for CPU smoke only.",
    }
