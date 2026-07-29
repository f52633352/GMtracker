import importlib
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from experiments.fgap_gmatcher_mini.cvxpy_scs_backend_shim import CvxpySCSBackendShim
from utils.build_graphs import gh


PROTECTED_SOLVER_MODULE = "GMMOT.gmatching"
PROTECTED_SOLVER_FILE = os.path.join("GMMOT", "gmatching.py")


@dataclass
class SolverMetadata:
    solver_name: str = "GMTracker GraphNet"
    solver_module: str = PROTECTED_SOLVER_MODULE
    solver_file_path: str = PROTECTED_SOLVER_FILE
    checkpoint_path: str = ""
    original_solver_available: bool = False
    original_solver_used: bool = False
    protected_forward_called: bool = False
    external_faithful_wrapper_used: bool = False
    solver_backend_requested: str = ""
    solver_backend_actual: str = ""
    backend_override_used: bool = False
    faithful_backend_substitution: bool = False
    fallback_solver_used: bool = False
    fallback_reason: str = ""
    strict_method: bool = True
    full_solve_success: bool = False
    local_solve_success: bool = False
    assignment_available: bool = False
    score_map_available: bool = False
    distribution_available: bool = False
    distribution_proxy_used: bool = False
    invalid_reason: str = ""
    input_shape_summary: Dict[str, Any] = field(default_factory=dict)
    output_shape_summary: Dict[str, Any] = field(default_factory=dict)
    notes: Dict[str, Any] = field(default_factory=dict)


class StrictMethodBlocker(RuntimeError):
    pass


class ScanNetGraph:
    def __init__(
        self,
        keypoints0,
        keypoints1,
        descriptors0,
        descriptors1,
        image0=None,
        image1=None,
        K0=None,
        K1=None,
        T_0to1=None,
        pair_id=None,
        edge_k: int = 4,
        edges0=None,
        edges1=None,
    ):
        self.keypoints0 = np.asarray(keypoints0, dtype=np.float32)
        self.keypoints1 = np.asarray(keypoints1, dtype=np.float32)
        self.descriptors0 = _safe_l2(np.asarray(descriptors0, dtype=np.float32))
        self.descriptors1 = _safe_l2(np.asarray(descriptors1, dtype=np.float32))
        self.image0 = image0
        self.image1 = image1
        self.K0 = None if K0 is None else np.asarray(K0, dtype=np.float64)
        self.K1 = None if K1 is None else np.asarray(K1, dtype=np.float64)
        self.T_0to1 = None if T_0to1 is None else np.asarray(T_0to1, dtype=np.float64)
        self.pair_id = pair_id or "unknown_pair"
        self.edge_k = int(edge_k)
        self.node_affinity = np.asarray(self.descriptors0 @ self.descriptors1.T, dtype=np.float32)
        if edges0 is None:
            self.edges0, self.edge_features0 = _knn_edges(self.keypoints0, self.edge_k)
        else:
            self.edges0 = np.asarray(edges0, dtype=np.int64)
            self.edge_features0 = _edge_features_from_edges(self.keypoints0, self.edges0)
        if edges1 is None:
            self.edges1, self.edge_features1 = _knn_edges(self.keypoints1, self.edge_k)
        else:
            self.edges1 = np.asarray(edges1, dtype=np.int64)
            self.edge_features1 = _edge_features_from_edges(self.keypoints1, self.edges1)
        self.edge_compatibility = _edge_compatibility(self.edge_features0, self.edge_features1)
        self.metadata = {
            "pair_id": self.pair_id,
            "image0": self.image0,
            "image1": self.image1,
            "num_nodes0": int(len(self.keypoints0)),
            "num_nodes1": int(len(self.keypoints1)),
            "num_edges0": int(len(self.edges0)),
            "num_edges1": int(len(self.edges1)),
            "edge_k": int(self.edge_k),
            "node_descriptor_source": "SuperPoint descriptor NPZ",
            "edge_builder": "keypoint_knn_relative_geometry",
        }

    def subset(self, node_indices0: Sequence[int], node_indices1: Sequence[int]) -> "ScanNetGraph":
        idx0 = np.asarray(node_indices0, dtype=np.int64)
        idx1 = np.asarray(node_indices1, dtype=np.int64)
        sub = ScanNetGraph(
            self.keypoints0[idx0],
            self.keypoints1[idx1],
            self.descriptors0[idx0],
            self.descriptors1[idx1],
            image0=self.image0,
            image1=self.image1,
            K0=self.K0,
            K1=self.K1,
            T_0to1=self.T_0to1,
            pair_id=f"{self.pair_id}_sub",
            edge_k=self.edge_k,
        )
        if hasattr(self, "pairwise_iou_prior"):
            sub.pairwise_iou_prior = np.asarray(self.pairwise_iou_prior, dtype=np.float32)[np.ix_(idx0, idx1)]
        if hasattr(self, "kf_gate_prior"):
            sub.kf_gate_prior = np.asarray(self.kf_gate_prior, dtype=np.float32)[np.ix_(idx0, idx1)]
        if hasattr(self, "adapter_variant"):
            sub.adapter_variant = self.adapter_variant
        return sub


def _safe_l2(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(denom, 1e-12)


def _to_512_features(desc: np.ndarray) -> np.ndarray:
    arr = _safe_l2(np.asarray(desc, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError(f"descriptors must be 2D, got {arr.shape}")
    if arr.shape[1] == 512:
        return arr.astype(np.float32)
    if arr.shape[1] > 512:
        return _safe_l2(arr[:, :512]).astype(np.float32)
    out = np.zeros((arr.shape[0], 512), dtype=np.float32)
    out[:, : arr.shape[1]] = arr
    return _safe_l2(out).astype(np.float32)


def _knn_edges(points: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=np.float32)
    n = len(pts)
    if n <= 1:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    kk = max(1, min(int(k), n - 1))
    edges = []
    feats = []
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    for i in range(n):
        for j in np.argsort(d[i], kind="mergesort")[1 : kk + 1]:
            vec = pts[int(j)] - pts[int(i)]
            dist = float(np.linalg.norm(vec))
            angle = float(np.arctan2(vec[1], vec[0])) if len(vec) >= 2 else 0.0
            edges.append((int(i), int(j)))
            feats.append((float(vec[0]), float(vec[1]), dist, angle))
    return np.asarray(edges, dtype=np.int64), np.asarray(feats, dtype=np.float32)


def _edge_features_from_edges(points: np.ndarray, edges: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    feats = []
    for i, j in np.asarray(edges, dtype=np.int64):
        if 0 <= int(i) < len(pts) and 0 <= int(j) < len(pts):
            vec = pts[int(j)] - pts[int(i)]
            dist = float(np.linalg.norm(vec))
            angle = float(np.arctan2(vec[1], vec[0])) if len(vec) >= 2 else 0.0
            feats.append((float(vec[0]), float(vec[1]), dist, angle))
    return np.asarray(feats, dtype=np.float32)


def _edge_compatibility(edge_features0: np.ndarray, edge_features1: np.ndarray) -> np.ndarray:
    if len(edge_features0) == 0 or len(edge_features1) == 0:
        return np.zeros((len(edge_features0), len(edge_features1)), dtype=np.float32)
    f0 = _safe_l2(np.asarray(edge_features0, dtype=np.float32))
    f1 = _safe_l2(np.asarray(edge_features1, dtype=np.float32))
    return np.asarray(f0 @ f1.T, dtype=np.float32)


def _one_hot_score_map(assignment: np.ndarray, rows: int, cols: int) -> np.ndarray:
    score = np.zeros((rows, cols), dtype=np.float32)
    for i, j in np.asarray(assignment, dtype=np.int64):
        if 0 <= int(i) < rows and 0 <= int(j) < cols:
            score[int(i), int(j)] = 1.0
    return score


def _row_distribution(score: np.ndarray) -> np.ndarray:
    arr = np.asarray(score, dtype=np.float64)
    if arr.size == 0:
        return arr
    denom = np.sum(arr, axis=1, keepdims=True)
    return np.divide(arr, np.maximum(denom, 1e-12)).astype(np.float32)


def _start_end_from_edges(n: int, edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    start = np.zeros((n, n), dtype=np.float32)
    end = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        start[i, :] = i
        end[i, :] = i
    for u, v in np.asarray(edges, dtype=np.int64):
        if 0 <= int(u) < n and 0 <= int(v) < n and int(u) != int(v):
            start[int(u), int(v)] = int(u)
            end[int(u), int(v)] = int(v)
    return start, end


class GMatcherMiniAdapter:
    """Adapter around the frozen GMTracker GraphNet solver.

    The adapter intentionally refuses to relabel Hungarian, greedy, descriptor top-k,
    or SuperGlue filtering as GMatcher. ScanNet image-pair graph construction is not
    automatically compatible with the MOT-specific GraphNet signature; strict mode
    reports that blocker instead of silently falling back.
    """

    def __init__(
        self,
        strict_method: bool = True,
        allow_fallback: bool = False,
        checkpoint_path: Optional[str] = None,
        device: str = "cpu",
        allow_cpu_scs_backend_override: bool = True,
        require_protected_forward_call: bool = True,
        shim_record_path: Optional[str] = None,
    ):
        self.strict_method = bool(strict_method)
        self.allow_fallback = bool(allow_fallback)
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.allow_cpu_scs_backend_override = bool(allow_cpu_scs_backend_override)
        self.require_protected_forward_call = bool(require_protected_forward_call)
        self.shim_record_path = shim_record_path or os.path.join(
            "outputs", "fgap_gmatcher_mini", "cvxpy_scs_backend_shim_calls.csv"
        )
        self.metadata = SolverMetadata(strict_method=self.strict_method, checkpoint_path=checkpoint_path or "")
        self._graphnet_cls = None
        try:
            module = importlib.import_module(PROTECTED_SOLVER_MODULE)
            self._graphnet_cls = getattr(module, "GraphNet", None)
            self.metadata.original_solver_available = self._graphnet_cls is not None
            if self._graphnet_cls is None:
                self.metadata.invalid_reason = "GMTracker GraphNet class not found."
        except Exception as exc:
            self.metadata.invalid_reason = f"Cannot import frozen GMTracker solver: {exc}"

    def build_graph(self, scannet_pair=None, **kwargs) -> ScanNetGraph:
        if isinstance(scannet_pair, ScanNetGraph):
            return scannet_pair
        if scannet_pair is not None and isinstance(scannet_pair, dict):
            kwargs = {**scannet_pair, **kwargs}
        return ScanNetGraph(**kwargs)

    def _block_if_no_valid_solver(self) -> None:
        if not self.metadata.original_solver_available:
            raise StrictMethodBlocker("ORIGINAL_GMATCHER_SOLVER_UNAVAILABLE")

    def _resolve_checkpoint(self) -> Optional[str]:
        if self.checkpoint_path and os.path.exists(self.checkpoint_path):
            return self.checkpoint_path
        candidates = [
            os.path.join("experiments", "static", "params", "0001", "params.pt"),
            os.path.join("experiments", "moving", "params", "0001", "params.pt"),
        ]
        for path in candidates:
            if os.path.exists(path):
                self.checkpoint_path = path
                self.metadata.checkpoint_path = path
                return path
        return None

    def _call_original_graphnet(self, graph: ScanNetGraph) -> Dict[str, Any]:
        self._block_if_no_valid_solver()
        ckpt = self._resolve_checkpoint()
        if ckpt is None:
            raise StrictMethodBlocker("GMTRACKER_PARAMS_PT_CHECKPOINT_MISSING")
        n0, n1 = len(graph.keypoints0), len(graph.keypoints1)
        if n0 == 0 or n1 == 0:
            raise StrictMethodBlocker("EMPTY_SCANNET_GRAPH")
        inverse_flag = False
        src_features = _to_512_features(graph.descriptors0)
        tgt_features = _to_512_features(graph.descriptors1)
        if n0 < n1:
            src_features, tgt_features = tgt_features, src_features
            n0, n1 = n1, n0
            inverse_flag = True
        data1 = torch.as_tensor(src_features, dtype=torch.float32).t().unsqueeze(0)
        data2 = torch.as_tensor(tgt_features, dtype=torch.float32).t().unsqueeze(0)
        kf_np = np.asarray(getattr(graph, "kf_gate_prior", np.zeros((len(graph.keypoints0), len(graph.keypoints1)), dtype=np.float32)), dtype=np.float32)
        iou_np = np.asarray(getattr(graph, "pairwise_iou_prior", np.ones((len(graph.keypoints0), len(graph.keypoints1)), dtype=np.float32)), dtype=np.float32)
        if kf_np.shape != (len(graph.keypoints0), len(graph.keypoints1)):
            raise StrictMethodBlocker(f"KF_GATE_PRIOR_SHAPE_INVALID got={kf_np.shape}")
        if iou_np.shape != (len(graph.keypoints0), len(graph.keypoints1)):
            raise StrictMethodBlocker(f"PAIRWISE_IOU_PRIOR_SHAPE_INVALID got={iou_np.shape}")
        if inverse_flag:
            kf_np = kf_np.T
            iou_np = iou_np.T
        kf_gate = torch.as_tensor(kf_np, dtype=torch.float32)
        iou = torch.as_tensor(iou_np, dtype=torch.float32)
        start_src, end_src = _start_end_from_edges(n0, graph.edges0)
        start_tgt, end_tgt = _start_end_from_edges(n1, graph.edges1)
        model = self._graphnet_cls()
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state, strict=False)
        model.eval()
        start = time.perf_counter()
        self.metadata.protected_forward_called = True
        self.metadata.solver_backend_requested = "SCS_GPU"
        try:
            with CvxpySCSBackendShim(
                enabled=self.allow_cpu_scs_backend_override,
                force_cpu_when_gpu_unavailable=True,
                record_path=self.shim_record_path,
            ) as shim:
                with torch.no_grad():
                    assignment, thr_flag = model.forward(
                        data1,
                        data2,
                        kf_gate,
                        -1.1,
                        iou,
                        torch.as_tensor(start_src),
                        torch.as_tensor(end_src),
                        torch.as_tensor(start_tgt),
                        torch.as_tensor(end_tgt),
                        "MOT17-05",
                        inverse_flag=inverse_flag,
                    )
            override_used = any(bool(r.get("backend_override_used")) for r in shim.records)
            self.metadata.backend_override_used = bool(override_used)
            self.metadata.faithful_backend_substitution = bool(override_used)
            self.metadata.solver_backend_actual = "SCS_CPU" if override_used else "SCS_GPU"
        except Exception as exc:
            self.metadata.original_solver_used = False
            self.metadata.fallback_solver_used = False
            self.metadata.fallback_reason = ""
            self.metadata.invalid_reason = str(exc)
            self.metadata.solver_backend_actual = "SCS_CPU" if self.metadata.backend_override_used else "SCS_GPU"
            raise
        runtime_sec = time.perf_counter() - start
        assignment = np.asarray(assignment, dtype=np.int64)
        if inverse_flag:
            # GraphNet already returns original orientation when inverse_flag=True.
            rows, cols = len(graph.keypoints0), len(graph.keypoints1)
        else:
            rows, cols = len(graph.keypoints0), len(graph.keypoints1)
        score_proxy = _one_hot_score_map(assignment, rows, cols)
        distribution = _row_distribution(score_proxy)
        self.metadata.original_solver_used = True
        self.metadata.fallback_solver_used = False
        self.metadata.fallback_reason = ""
        self.metadata.assignment_available = True
        self.metadata.score_map_available = False
        self.metadata.distribution_available = True
        self.metadata.distribution_proxy_used = True
        self.metadata.input_shape_summary = {"n_src": rows, "n_tgt": cols, "feature_dim": 512}
        self.metadata.output_shape_summary = {"assignment": list(assignment.shape), "score_proxy": list(score_proxy.shape)}
        self.metadata.notes["distribution_proxy"] = "assignment_one_hot_from_original_GraphNet_forward"
        return {
            "assignment": assignment,
            "thr_flag": np.asarray(thr_flag, dtype=np.float32),
            "score_map": None,
            "matching_distribution": distribution,
            "distribution_proxy_used": True,
            "score_map_available": False,
            "distribution_available": True,
            "assignment_available": True,
            "runtime_sec": runtime_sec,
            "original_solver_used": True,
            "fallback_solver_used": False,
            "solver_status": "original_graphnet_forward_ok",
        }

    def solve_full(self, graph: Dict[str, Any]) -> Dict[str, Any]:
        out = self._call_original_graphnet(graph)
        self.metadata.full_solve_success = True
        return out

    def solve_local_subgraph(self, graph: Dict[str, Any], subgraph: Dict[str, Any]) -> Dict[str, Any]:
        local_graph = graph.subset(subgraph["source_indices"], subgraph["target_indices"])
        out = self._call_original_graphnet(local_graph)
        self.metadata.local_solve_success = True
        out["subgraph_id"] = subgraph.get("subgraph_id", 0)
        out["source_indices"] = list(map(int, subgraph["source_indices"]))
        out["target_indices"] = list(map(int, subgraph["target_indices"]))
        out["adapter_metadata"] = self.metadata_dict()
        return out

    def solve_partitioned(self, graph: Dict[str, Any], subgraphs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return {"local_results": [self.solve_local_subgraph(graph, sg) for sg in subgraphs]}

    def solve_masked(self, graph: Dict[str, Any], mask: np.ndarray) -> Dict[str, Any]:
        raise StrictMethodBlocker("GraphNet.forward does not accept an external candidate mask without modifying protected code.")

    def get_matching_distribution(self, solver_output: Dict[str, Any]) -> Optional[np.ndarray]:
        return solver_output.get("matching_distribution")

    def audit_solver_usage(self) -> Dict[str, Any]:
        return self.metadata_dict()

    @staticmethod
    def assignment_subset_of_mask(assignments: np.ndarray, mask: np.ndarray) -> bool:
        if assignments is None:
            return False
        valid = np.asarray(mask, dtype=bool)
        for src, tgt in np.asarray(assignments, dtype=np.int64):
            if src < 0 or tgt < 0 or src >= valid.shape[0] or tgt >= valid.shape[1] or not valid[src, tgt]:
                return False
        return True

    def metadata_dict(self) -> Dict[str, Any]:
        return dict(self.metadata.__dict__)
