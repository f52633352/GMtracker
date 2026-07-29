import os
import time
from typing import Any, Dict, Optional, Tuple

import cvxpy as cp
import numpy as np
import torch
import torch.nn.functional as F

from GMMOT.gmatching import GraphNet
from experiments.fgap_stage1.graphpack import GraphPack, MatchResult, as_numpy
from utils.build_graphs import gh
from utils.config import cfg
from utils.reranking import re_ranking


def _to_feature_tensor(features: Any, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(features, dtype=torch.float32)
    if tensor.ndim != 2 or tensor.shape[1] != 512:
        raise ValueError(f"{name} must have shape [n, 512], got {tuple(tensor.shape)}")
    return tensor


def _init_identity_cross_graph(model: GraphNet) -> None:
    with torch.no_grad():
        model.cross_graph.weight.zero_()
        model.cross_graph.weight.copy_(torch.eye(512, dtype=model.cross_graph.weight.dtype))
        model.cross_graph.bias.zero_()


def _load_or_init_model(checkpoint_dir: Optional[str], metadata: Dict[str, Any]) -> GraphNet:
    model = GraphNet()
    model.eval()
    params_path = None
    if checkpoint_dir:
        params_path = os.path.join(checkpoint_dir, "params.pt")
    if params_path and os.path.exists(params_path):
        state = torch.load(params_path, map_location="cpu")
        model.load_state_dict(state, strict=False)
        metadata["checkpoint_mode"] = "checkpoint"
        metadata["checkpoint_path"] = params_path
    else:
        _init_identity_cross_graph(model)
        metadata["checkpoint_mode"] = "identity_cross_graph_no_checkpoint"
        metadata["checkpoint_path"] = params_path
    return model


def _kronecker(model: GraphNet, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return model.kronecker(a, b)


def _cholesky_factor(
    matrix: torch.Tensor,
    metadata: Dict[str, Any],
    use_original_cholesky: bool,
) -> torch.Tensor:
    metadata["cholesky_jitter_used"] = False
    metadata["cholesky_jitter_value"] = 0.0
    try:
        if use_original_cholesky and hasattr(torch, "cholesky"):
            return torch.cholesky(matrix)
        return torch.linalg.cholesky(matrix)
    except Exception as exc:
        last_exc = exc

    eye = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
    for jitter in (1e-6, 1e-5, 1e-4, 1e-3):
        try:
            metadata["cholesky_jitter_used"] = True
            metadata["cholesky_jitter_value"] = jitter
            jittered = matrix + jitter * eye
            if use_original_cholesky and hasattr(torch, "cholesky"):
                return torch.cholesky(jittered)
            return torch.linalg.cholesky(jittered)
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"Cholesky factorization failed after jitter retries: {last_exc}")


def _build_qp_constraints(rows: int, cols: int, n_vars: int) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
    if rows > cols:
        a = np.zeros((rows, n_vars), dtype=np.float64)
        b = np.zeros((cols, n_vars), dtype=np.float64)
        for i in range(rows):
            for j in range(cols):
                a[i][j * rows + i] = 1
        for i in range(cols):
            b[i][i * rows:(i + 1) * rows] = 1
        return a, b, "rectangular_rows_gt_cols"

    if rows == cols:
        a = np.zeros((rows + cols, n_vars), dtype=np.float64)
        for i in range(cols):
            for j in range(rows):
                a[i][j * cols + i] = 1
        for i in range(rows):
            a[i + cols][i * cols:(i + 1) * cols] = 1
        return a, None, "square"

    raise ValueError(
        "GraphNet.forward expects source count >= target count. "
        "The original assignment wrapper swaps inputs when needed."
    )


def _solve_qp(
    factor: torch.Tensor,
    linear_term: torch.Tensor,
    rows: int,
    cols: int,
    allow_cpu_scs_fallback: bool,
    metadata: Dict[str, Any],
) -> Tuple[torch.Tensor, str, float]:
    n_vars = factor.shape[0]
    a, b, constraint_mode = _build_qp_constraints(rows, cols, n_vars)
    metadata["qp_constraint_mode"] = constraint_mode
    factor_np = as_numpy(factor).astype(np.float64)
    linear_np = as_numpy(linear_term).reshape(-1).astype(np.float64)

    x = cp.Variable(n_vars)
    objective = cp.Minimize(0.5 * cp.sum_squares(factor_np @ x) - linear_np.T @ x)
    if b is None:
        constraints = [a @ x == 1, x >= 0]
    else:
        constraints = [a @ x <= 1, b @ x == 1, x >= 0]
    problem = cp.Problem(objective, constraints)

    start = time.perf_counter()
    gpu_error = None
    try:
        problem.solve(solver=cp.SCS, gpu=True, use_indirect=True)
        status = "gpu_scs"
    except Exception as exc:
        gpu_error = exc
        if not allow_cpu_scs_fallback:
            raise
        problem.solve(solver=cp.SCS, use_indirect=True)
        status = "cpu_scs_fallback"
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    if gpu_error is not None:
        metadata["gpu_scs_error"] = repr(gpu_error)
    metadata["cvxpy_problem_status"] = problem.status
    metadata["cvxpy_problem_value"] = None if problem.value is None else float(problem.value)
    if x.value is None:
        raise RuntimeError(f"CVXPY SCS failed to produce a solution, status={problem.status}")

    solution = torch.tensor(np.asarray(x.value), dtype=torch.float32)
    score = solution.reshape(cols, rows).t().unsqueeze(0)
    score = torch.relu(score) - torch.relu(score - 1)
    return score, status, elapsed_ms


def _greedy_assignment(score: torch.Tensor, inverse_flag: bool) -> np.ndarray:
    if score.shape[1] < score.shape[2]:
        raise ValueError("Original GraphNet greedy path expects score rows >= score columns.")
    score_np = as_numpy(score.squeeze(0).t())
    n = min(score_np.shape)
    y = score_np.copy()
    z = np.zeros(y.shape, dtype=np.float32)
    replace = np.min(y) - 1
    for _ in range(n):
        row, col = np.unravel_index(np.argmax(y), y.shape)
        z[row, col] = 1
        y[row, :] = replace
        y[:, col] = replace
    match_tra = np.argmax(z, axis=1)
    if inverse_flag:
        return np.stack([np.arange(len(match_tra)), match_tra], axis=1).astype(np.int64)
    return np.stack([match_tra, np.arange(len(match_tra))], axis=1).astype(np.int64)


def _validate_arrays(graphpack: GraphPack) -> None:
    arrays = {
        "B_raw": graphpack.B_raw,
        "B_solver": graphpack.B_solver,
        "qp_matrix": graphpack.qp_matrix,
        "score_map": graphpack.score_map,
    }
    for name, array in arrays.items():
        if np.isnan(array).any():
            raise ValueError(f"{name} contains NaN values")
        if np.isinf(array).any():
            raise ValueError(f"{name} contains Inf values")
    if graphpack.score_map.shape != graphpack.B_solver.shape:
        raise ValueError(
            f"score_map shape {graphpack.score_map.shape} does not match B_solver shape {graphpack.B_solver.shape}"
        )
    if graphpack.assignment.ndim != 2 or graphpack.assignment.shape[1] != 2:
        raise ValueError(f"assignment must have shape [k, 2], got {graphpack.assignment.shape}")


def run_graphnet_debug(
    src_features: Any,
    tgt_features: Any,
    checkpoint_dir: Optional[str] = None,
    seq_name: str = "MOT17-05",
    iou: Optional[Any] = None,
    kf_gate: Optional[Any] = None,
    reid_thr: float = -1.1,
    inverse_flag: bool = False,
    use_reranking: bool = False,
    use_original_cholesky: bool = True,
    allow_cpu_scs_fallback: bool = True,
    return_graphpack: bool = True,
) -> MatchResult:
    metadata: Dict[str, Any] = {
        "seq_name": seq_name,
        "use_reranking": bool(use_reranking),
        "inverse_flag": bool(inverse_flag),
        "use_original_cholesky": bool(use_original_cholesky),
    }
    src = _to_feature_tensor(src_features, "src_features")
    tgt = _to_feature_tensor(tgt_features, "tgt_features")
    rows, cols = src.shape[0], tgt.shape[0]
    if rows < cols:
        raise ValueError(
            "src_features must have at least as many rows as tgt_features for this direct GraphNet debug path."
        )

    if iou is None:
        iou_t = torch.ones(rows, cols, dtype=torch.float32)
    else:
        iou_t = torch.as_tensor(iou, dtype=torch.float32)
    if kf_gate is None:
        kf_gate_t = torch.zeros(rows, cols, dtype=torch.float32)
    else:
        kf_gate_t = torch.as_tensor(kf_gate, dtype=torch.float32)
    if tuple(iou_t.shape) != (rows, cols):
        raise ValueError(f"iou must have shape {(rows, cols)}, got {tuple(iou_t.shape)}")
    if tuple(kf_gate_t.shape) != (rows, cols):
        raise ValueError(f"kf_gate must have shape {(rows, cols)}, got {tuple(kf_gate_t.shape)}")

    model = _load_or_init_model(checkpoint_dir, metadata)
    _, _, start_src_np, end_src_np = gh(rows)
    _, _, start_tgt_np, end_tgt_np = gh(cols)
    start_src = torch.tensor(start_src_np, dtype=torch.float32)
    end_src = torch.tensor(end_src_np, dtype=torch.float32)
    start_tgt = torch.tensor(start_tgt_np, dtype=torch.float32)
    end_tgt = torch.tensor(end_tgt_np, dtype=torch.float32)

    data_src = src.t().unsqueeze(0)
    data_tgt = tgt.t().unsqueeze(0)

    with torch.no_grad():
        if seq_name in cfg.DATA.STATIC:
            mp0 = torch.matmul(data_src.transpose(1, 2), data_tgt) + iou_t.unsqueeze(0)
        elif seq_name in cfg.DATA.MOVING:
            mp0 = torch.matmul(data_src.transpose(1, 2), data_tgt)
        else:
            raise ValueError(f"seq_name={seq_name!r} is not listed in cfg.DATA.STATIC or cfg.DATA.MOVING")

        emb1 = data_src.transpose(1, 2)
        emb2 = data_tgt.transpose(1, 2)
        m_emb1 = torch.bmm(mp0, emb2)
        m_emb2 = torch.bmm(mp0.transpose(1, 2), emb1)
        lambda_1 = torch.norm(emb1, p=2, dim=2, keepdim=True).repeat(1, 1, 512) / torch.clamp(
            torch.norm(m_emb1, p=2, dim=2, keepdim=True).repeat(1, 1, 512), min=1e-12
        )
        lambda_2 = torch.norm(emb2, p=2, dim=2, keepdim=True).repeat(1, 1, 512) / torch.clamp(
            torch.norm(m_emb2, p=2, dim=2, keepdim=True).repeat(1, 1, 512), min=1e-12
        )
        emb1_new = F.relu(model.cross_graph(emb1 + lambda_1 * m_emb1))
        emb2_new = F.relu(model.cross_graph(emb2 + lambda_2 * m_emb2))
        emb1_new = F.normalize(emb1_new.squeeze(0), p=2, dim=1).unsqueeze(0)
        emb2_new = F.normalize(emb2_new.squeeze(0), p=2, dim=1).unsqueeze(0)

        mp_before = torch.matmul(emb1_new, emb2_new.transpose(1, 2)).squeeze(0)
        if use_reranking:
            mp = torch.tensor(
                1.0
                - re_ranking(
                    as_numpy(mp_before),
                    as_numpy(emb1_new.squeeze(0) @ emb1_new.squeeze(0).t()),
                    as_numpy(emb2_new.squeeze(0) @ emb2_new.squeeze(0).t()),
                    k1=1,
                    k2=1,
                ),
                dtype=torch.float32,
            )
        else:
            mp = mp_before.clone()

        thr_flag = torch.zeros(rows, cols, dtype=torch.float32)
        for i in range(rows):
            for j in range(cols):
                if kf_gate_t[i][j] == -1 or iou_t[i][j] == 0 or mp_before[i][j] < reid_thr:
                    thr_flag[i][j] = 1

        mpp = mp.transpose(0, 1).reshape(mp.shape[0] * mp.shape[1]).unsqueeze(0).t()
        if rows == 1 and cols == 1:
            score = torch.ones(1, 1, 1, dtype=torch.float32)
            assignment = np.array([[0, 0]], dtype=np.int64)
            edge_matrix_pre = torch.zeros(1, 1, dtype=torch.float32)
            qp_matrix = torch.zeros(1, 1, dtype=torch.float32)
            solver_status = "single_pair_no_qp"
            solver_time_ms = 0.0
        else:
            kro_one_src = torch.ones(emb1_new.shape[1], emb1_new.shape[1])
            kro_one_tgt = torch.ones(emb2_new.shape[1], emb2_new.shape[1])
            mee1 = _kronecker(model, kro_one_tgt, start_src).long()
            mee2 = _kronecker(model, kro_one_tgt, end_src).long()
            mee3 = _kronecker(model, start_tgt, kro_one_src).long()
            mee4 = _kronecker(model, end_tgt, kro_one_src).long()
            src_pairs = torch.cat(
                [
                    emb1_new.squeeze(0).unsqueeze(1).repeat(1, emb1_new.shape[1], 1),
                    emb1_new.repeat(emb1_new.shape[1], 1, 1),
                ],
                dim=2,
            )
            tgt_pairs = torch.cat(
                [
                    emb2_new.squeeze(0).unsqueeze(1).repeat(1, emb2_new.shape[1], 1),
                    emb2_new.repeat(emb2_new.shape[1], 1, 1),
                ],
                dim=2,
            )
            src_tgt = (src_pairs.reshape(-1, 1024) @ tgt_pairs.reshape(-1, 1024).t()).reshape(
                emb1_new.shape[1], emb1_new.shape[1], emb2_new.shape[1], emb2_new.shape[1]
            )
            mask = ((mee1 - mee2).bool() & (mee3 - mee4).bool()).float()
            edge_matrix_pre = mask * (src_tgt[mee1, mee2, mee3, mee4] / 2)
            quadratic_pre_factor = edge_matrix_pre.unsqueeze(0)
            k = (mp.shape[0] - 1) * (mp.shape[1] - 1)
            quadratic = quadratic_pre_factor.clone()
            quadratic[0] = k * torch.eye(quadratic.shape[1], quadratic.shape[2]) - quadratic[0]
            metadata["quadratic_pre_factor_matrix"] = as_numpy(quadratic[0])
            if rows == 1 or cols == 1:
                qp_matrix = torch.zeros_like(quadratic[0])
            else:
                qp_matrix = _cholesky_factor(quadratic[0], metadata, use_original_cholesky)
            score, solver_status, solver_time_ms = _solve_qp(
                qp_matrix,
                mpp,
                rows,
                cols,
                allow_cpu_scs_fallback,
                metadata,
            )
            assignment = _greedy_assignment(score, inverse_flag=inverse_flag)

    score_map = as_numpy(score.squeeze(0)).astype(np.float32)
    if inverse_flag:
        thr_out = as_numpy(thr_flag.t()).astype(np.float32)
    else:
        thr_out = as_numpy(thr_flag).astype(np.float32)
    graphpack = None
    if return_graphpack:
        graphpack = GraphPack(
            src_features_input=as_numpy(src).astype(np.float32),
            tgt_features_input=as_numpy(tgt).astype(np.float32),
            src_features_enhanced=as_numpy(emb1_new.squeeze(0)).astype(np.float32),
            tgt_features_enhanced=as_numpy(emb2_new.squeeze(0)).astype(np.float32),
            B_raw=as_numpy(mp_before).astype(np.float32),
            B_solver=as_numpy(mp).astype(np.float32),
            edge_matrix_pre=as_numpy(edge_matrix_pre).astype(np.float32),
            qp_matrix=as_numpy(qp_matrix).astype(np.float32),
            score_map=score_map,
            assignment=assignment.astype(np.int64),
            thr_flag=thr_out,
            solver_status=solver_status,
            solver_time_ms=float(solver_time_ms),
            metadata=metadata,
        )
        _validate_arrays(graphpack)

    return MatchResult(
        assignment=assignment.astype(np.int64),
        score_map=score_map,
        thr_flag=thr_out,
        graphpack=graphpack,
        solver_status=solver_status,
        solver_time_ms=float(solver_time_ms),
    )

