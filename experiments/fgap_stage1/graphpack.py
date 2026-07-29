from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class GraphPack:
    src_features_input: np.ndarray
    tgt_features_input: np.ndarray
    src_features_enhanced: np.ndarray
    tgt_features_enhanced: np.ndarray
    B_raw: np.ndarray
    B_solver: np.ndarray
    edge_matrix_pre: np.ndarray
    qp_matrix: np.ndarray
    score_map: np.ndarray
    assignment: np.ndarray
    thr_flag: np.ndarray
    solver_status: str
    solver_time_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_npz_dict(self) -> Dict[str, Any]:
        data = {
            "src_features_input": self.src_features_input,
            "tgt_features_input": self.tgt_features_input,
            "src_features_enhanced": self.src_features_enhanced,
            "tgt_features_enhanced": self.tgt_features_enhanced,
            "B_raw": self.B_raw,
            "B_solver": self.B_solver,
            "edge_matrix_pre": self.edge_matrix_pre,
            "qp_matrix": self.qp_matrix,
            "score_map": self.score_map,
            "assignment": self.assignment,
            "thr_flag": self.thr_flag,
            "solver_status": np.array(self.solver_status),
            "solver_time_ms": np.array(self.solver_time_ms, dtype=np.float64),
            "metadata": np.array(self.metadata, dtype=object),
        }
        return data


@dataclass
class MatchResult:
    assignment: np.ndarray
    score_map: np.ndarray
    thr_flag: np.ndarray
    graphpack: Optional[GraphPack]
    solver_status: str
    solver_time_ms: float


def as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)

