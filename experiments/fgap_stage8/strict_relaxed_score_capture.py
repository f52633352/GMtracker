import csv
import importlib
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import cvxpy as cp
import numpy as np
import torch

from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import (
    ScanNetGraph,
    _row_distribution,
    _start_end_from_edges,
    _to_512_features,
)


@dataclass
class RelaxedSolveRecord:
    call_id: int
    original_gpu: object
    actual_gpu: object
    backend_override_used: bool
    solve_success: bool
    solve_status: str
    solve_time_sec: float
    exception_type: str
    exception_message: str
    variable_size: int
    finite: bool


class RelaxedScoreCapture:
    """Capture CVXPY variable values from protected GraphNet.forward.

    The context externally wraps cvxpy.Problem.solve. It preserves the protected
    objective and constraints, only changing SCS gpu=True to gpu=False because
    this environment lacks the SCS GPU module.
    """

    def __init__(self, record_path: Optional[str] = None):
        self.record_path = record_path
        self.records: List[RelaxedSolveRecord] = []
        self.variable_values: List[np.ndarray] = []
        self._orig_solve = None
        self._call_id = 0

    def __enter__(self):
        self._orig_solve = cp.Problem.solve
        capture = self

        def wrapped(problem, *args, **kwargs):
            capture._call_id += 1
            original_gpu = kwargs.get("gpu", None)
            actual_kwargs = dict(kwargs)
            override = False
            if kwargs.get("solver", args[0] if args else None) == cp.SCS and original_gpu is True:
                actual_kwargs["gpu"] = False
                override = True
            start = time.perf_counter()
            exc_type = ""
            exc_msg = ""
            success = False
            var_value = None
            try:
                result = capture._orig_solve(problem, *args, **actual_kwargs)
                success = True
                variables = problem.variables()
                if variables:
                    # GraphNet QP has one decision variable; choose largest if
                    # CVXPY introduces auxiliaries.
                    var = max(variables, key=lambda v: int(np.prod(v.shape)))
                    if var.value is not None:
                        var_value = np.asarray(var.value, dtype=np.float64).reshape(-1)
                        capture.variable_values.append(var_value.copy())
                return result
            except Exception as exc:
                exc_type = type(exc).__name__
                exc_msg = str(exc)
                raise
            finally:
                finite = bool(var_value is not None and np.isfinite(var_value).all())
                capture.records.append(
                    RelaxedSolveRecord(
                        call_id=capture._call_id,
                        original_gpu=original_gpu,
                        actual_gpu=actual_kwargs.get("gpu", original_gpu),
                        backend_override_used=override,
                        solve_success=success,
                        solve_status=str(problem.status),
                        solve_time_sec=time.perf_counter() - start,
                        exception_type=exc_type,
                        exception_message=exc_msg,
                        variable_size=0 if var_value is None else int(var_value.size),
                        finite=finite,
                    )
                )

        cp.Problem.solve = wrapped
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._orig_solve is not None:
            cp.Problem.solve = self._orig_solve
        if self.record_path:
            self.write_records(self.record_path)
        return False

    def write_records(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(RelaxedSolveRecord.__dataclass_fields__.keys()))
            writer.writeheader()
            for rec in self.records:
                writer.writerow(rec.__dict__)


def _resolve_checkpoint(checkpoint_path: Optional[str]) -> str:
    candidates = [
        checkpoint_path,
        os.path.join("experiments", "static", "params", "0001", "params.pt"),
        os.path.join("experiments", "moving", "params", "0001", "params.pt"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    raise RuntimeError("GMTRACKER_PARAMS_PT_CHECKPOINT_MISSING")


def _relaxed_to_score_map(x_value: np.ndarray, rows: int, cols: int, inverse_flag: bool) -> np.ndarray:
    arr = np.asarray(x_value, dtype=np.float64).reshape(-1)
    if arr.size != rows * cols:
        raise RuntimeError(f"RELAXED_VARIABLE_SHAPE_MISMATCH expected={rows*cols} got={arr.size}")
    score = arr.reshape(cols, rows).T
    score = np.clip(score, 0.0, 1.0)
    if inverse_flag:
        score = score.T
    return score.astype(np.float32)


def solve_graphnet_with_relaxed_score(
    graph: ScanNetGraph,
    checkpoint_path: Optional[str] = None,
    record_path: Optional[str] = None,
) -> Dict[str, object]:
    module = importlib.import_module("GMMOT.gmatching")
    graphnet_cls = getattr(module, "GraphNet", None)
    if graphnet_cls is None:
        raise RuntimeError("GRAPHNET_CLASS_NOT_FOUND")
    ckpt = _resolve_checkpoint(checkpoint_path)
    n_src_orig, n_tgt_orig = len(graph.keypoints0), len(graph.keypoints1)
    src_features = _to_512_features(graph.descriptors0)
    tgt_features = _to_512_features(graph.descriptors1)
    edges_src = graph.edges0
    edges_tgt = graph.edges1
    inverse_flag = False
    rows, cols = n_src_orig, n_tgt_orig
    if len(src_features) < len(tgt_features):
        src_features, tgt_features = tgt_features, src_features
        edges_src, edges_tgt = edges_tgt, edges_src
        rows, cols = cols, rows
        inverse_flag = True
    data1 = torch.as_tensor(src_features, dtype=torch.float32).t().unsqueeze(0)
    data2 = torch.as_tensor(tgt_features, dtype=torch.float32).t().unsqueeze(0)
    kf_np = np.asarray(getattr(graph, "kf_gate_prior", np.zeros((n_src_orig, n_tgt_orig), dtype=np.float32)), dtype=np.float32)
    iou_np = np.asarray(getattr(graph, "pairwise_iou_prior", np.ones((n_src_orig, n_tgt_orig), dtype=np.float32)), dtype=np.float32)
    if kf_np.shape != (n_src_orig, n_tgt_orig):
        raise RuntimeError(f"KF_GATE_PRIOR_SHAPE_INVALID got={kf_np.shape} expected={(n_src_orig, n_tgt_orig)}")
    if iou_np.shape != (n_src_orig, n_tgt_orig):
        raise RuntimeError(f"PAIRWISE_IOU_PRIOR_SHAPE_INVALID got={iou_np.shape} expected={(n_src_orig, n_tgt_orig)}")
    if inverse_flag:
        kf_np = kf_np.T
        iou_np = iou_np.T
    kf_gate = torch.as_tensor(kf_np, dtype=torch.float32)
    iou = torch.as_tensor(iou_np, dtype=torch.float32)
    start_src, end_src = _start_end_from_edges(rows, edges_src)
    start_tgt, end_tgt = _start_end_from_edges(cols, edges_tgt)
    model = graphnet_cls()
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state, strict=False)
    model.eval()
    start = time.perf_counter()
    with RelaxedScoreCapture(record_path=record_path) as capture:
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
    if not capture.variable_values:
        raise RuntimeError("RELAXED_SCORE_UNAVAILABLE_NO_CVXPY_VARIABLE_CAPTURED")
    score = _relaxed_to_score_map(capture.variable_values[-1], rows, cols, inverse_flag)
    if score.shape != (n_src_orig, n_tgt_orig):
        raise RuntimeError(f"RELAXED_SCORE_SHAPE_INVALID got={score.shape} expected={(n_src_orig, n_tgt_orig)}")
    one_hot_like = bool(np.all((score < 1e-5) | (score > 1 - 1e-5)))
    return {
        "assignment": np.asarray(assignment, dtype=np.int64),
        "thr_flag": np.asarray(thr_flag, dtype=np.float32),
        "relaxed_score": score,
        "relaxed_distribution": _row_distribution(score),
        "runtime_sec": time.perf_counter() - start,
        "protected_forward_called": True,
        "backend_override_used": any(r.backend_override_used for r in capture.records),
        "fallback_solver_used": False,
        "relaxed_available": True,
        "finite": bool(np.isfinite(score).all()),
        "not_one_hot_proxy": not one_hot_like,
        "capture_records": [r.__dict__ for r in capture.records],
    }
