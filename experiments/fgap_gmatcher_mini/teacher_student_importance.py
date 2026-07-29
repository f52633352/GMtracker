import csv
import json
import os
from typing import Dict, Optional, Tuple

import numpy as np


ACTIVE = "ACTIVE"
UNAVAILABLE = "UNAVAILABLE_BUT_REPORTED"
MISSING_INVALID = "MISSING_INVALID_FOR_FULL_METHOD"
ABLATION_ONLY = "ABLATION_ONLY"
STUDENT_ACTIVE = "STUDENT_ACTIVE"
STUDENT_ACTIVE_WITH_SCANNET_ADAPTER = "STUDENT_ACTIVE_WITH_SCANNET_ADAPTER"
STUDENT_UNAVAILABLE = "STUDENT_UNAVAILABLE"
STUDENT_SCHEMA_MISMATCH = "STUDENT_SCHEMA_MISMATCH"
STUDENT_ABLATION_ONLY = "STUDENT_ABLATION_ONLY"
IMPORTANCE_PRIOR_ABLATION_ONLY = "IMPORTANCE_PRIOR_ABLATION_ONLY_INVALID_FOR_FULL_METHOD"


def load_llm_teacher_labels(teacher_dir: Optional[str]) -> Dict[str, object]:
    if not teacher_dir:
        return {"status": MISSING_INVALID, "labels": {}, "path": ""}
    path = os.path.join(teacher_dir, "llm_parsed_predictions.jsonl")
    if not os.path.exists(path):
        return {"status": MISSING_INVALID, "labels": {}, "path": path}
    labels = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            labels[str(item.get("case_id", len(labels)))] = item
    return {"status": ACTIVE if labels else MISSING_INVALID, "labels": labels, "path": path, "count": len(labels)}


def _csv_header(path: str):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        return next(reader, [])


def load_student_models(student_dir: Optional[str]) -> Dict[str, object]:
    if not student_dir:
        return {"status": STUDENT_UNAVAILABLE, "models": {}, "path": ""}
    expected = {
        "node": os.path.join(student_dir, "node_student.pkl"),
        "edge": os.path.join(student_dir, "edge_student.pkl"),
        "strategy": os.path.join(student_dir, "strategy_student.pkl"),
    }
    found = {name: path for name, path in expected.items() if os.path.exists(path)}
    status = STUDENT_ACTIVE if {"node", "edge"}.issubset(set(found)) else STUDENT_UNAVAILABLE
    return {"status": status, "models": found, "path": student_dir, "count": len(found)}


def load_student_model(student_dir: Optional[str]) -> Dict[str, object]:
    return load_student_models(student_dir)


def build_student_features_from_scannet_graph(graph) -> Dict[str, object]:
    aff = np.asarray(graph.node_affinity, dtype=np.float64)
    n0, n1 = aff.shape
    src_top = _top_two(aff, axis=1)
    tgt_top = _top_two(aff.T, axis=1)
    margins_src = src_top[:, 0] - src_top[:, 1] if len(src_top) else np.zeros((0,), dtype=np.float64)
    margins_tgt = tgt_top[:, 0] - tgt_top[:, 1] if len(tgt_top) else np.zeros((0,), dtype=np.float64)
    degrees0 = np.zeros((n0,), dtype=np.float64)
    degrees1 = np.zeros((n1,), dtype=np.float64)
    for i, j in np.asarray(graph.edges0, dtype=np.int64):
        if 0 <= i < n0:
            degrees0[i] += 1
    for i, j in np.asarray(graph.edges1, dtype=np.int64):
        if 0 <= i < n1:
            degrees1[i] += 1
    node_features = {
        "node_index_norm": np.concatenate(
            [
                np.arange(n0, dtype=np.float64) / max(1, n0 - 1),
                np.arange(n1, dtype=np.float64) / max(1, n1 - 1),
            ]
        ),
        "top1_affinity": np.concatenate([src_top[:, 0], tgt_top[:, 0]]) if n0 and n1 else np.zeros((n0 + n1,)),
        "top2_affinity": np.concatenate([src_top[:, 1], tgt_top[:, 1]]) if n0 and n1 else np.zeros((n0 + n1,)),
        "affinity_margin": np.concatenate([margins_src, margins_tgt]),
        "degree_in_candidate_graph": np.concatenate([degrees0, degrees1]),
        "n_src": np.full((n0 + n1,), n0, dtype=np.float64),
        "n_tgt": np.full((n0 + n1,), n1, dtype=np.float64),
    }
    return {
        "status": STUDENT_SCHEMA_MISMATCH,
        "node_features": node_features,
        "edge_features": {},
        "scanNet_feature_schema": sorted(node_features.keys()),
        "reason": "Stage7B student was trained on MOT-style features; safe pickle inference and exact schema parity are unavailable.",
    }


def _top_two(arr: np.ndarray, axis: int = 1) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if x.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if axis != 1:
        x = np.swapaxes(x, axis, 1)
    out = np.zeros((x.shape[0], 2), dtype=np.float64)
    for i in range(x.shape[0]):
        row = np.sort(x[i])[::-1]
        out[i, 0] = row[0] if len(row) > 0 else 0.0
        out[i, 1] = row[1] if len(row) > 1 else 0.0
    return out


def audit_teacher_student_assets(teacher_dir: Optional[str], student_dir: Optional[str], distill_dir: Optional[str] = None) -> Dict[str, object]:
    teacher = load_llm_teacher_labels(teacher_dir)
    student = load_student_models(student_dir)
    distill_dir = distill_dir or os.path.dirname(student_dir or "")
    node_schema = _csv_header(os.path.join(distill_dir, "distill_node_dataset.csv"))
    edge_schema = _csv_header(os.path.join(distill_dir, "distill_edge_dataset.csv"))
    safe_adapter_exists = False
    student_status = student["status"]
    if student_status == STUDENT_ACTIVE:
        student_status = STUDENT_SCHEMA_MISMATCH
    return {
        "teacher_status": teacher["status"],
        "teacher_count": teacher.get("count", 0),
        "teacher_path": teacher.get("path", ""),
        "teacher_labels_found": teacher["status"] == ACTIVE,
        "student_status": student_status,
        "student_count": student.get("count", 0),
        "student_path": student.get("path", ""),
        "node_student_found": "node" in student.get("models", {}),
        "edge_student_found": "edge" in student.get("models", {}),
        "strategy_student_found": "strategy" in student.get("models", {}),
        "expected_node_feature_schema": node_schema,
        "expected_edge_feature_schema": edge_schema,
        "scannet_graph_feature_schema": [
            "node_index_norm",
            "top1_affinity",
            "top2_affinity",
            "affinity_margin",
            "degree_in_candidate_graph",
            "n_src",
            "n_tgt",
        ],
        "safe_feature_adapter_exists": safe_adapter_exists,
        "student_predictions_valid_on_scannet": False,
        "teacher_student_active": False,
        "reason": "Student checkpoint exists, but Stage7B schema is MOT-specific and is not safely applied to ScanNet graph features in strict mode.",
    }


def audit_teacher_student_availability(teacher_dir: Optional[str], student_dir: Optional[str]) -> Dict[str, object]:
    return audit_teacher_student_assets(teacher_dir, student_dir)


def _normalize01(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if abs(hi - lo) < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _affinity_entropy_prior(graph) -> Tuple[np.ndarray, np.ndarray]:
    aff = np.asarray(graph.node_affinity, dtype=np.float64)
    n0, n1 = aff.shape
    row_top = _top_two(aff, axis=1)
    col_top = _top_two(aff.T, axis=1)
    row_margin = row_top[:, 0] - row_top[:, 1] if len(row_top) else np.zeros((n0,), dtype=np.float64)
    col_margin = col_top[:, 0] - col_top[:, 1] if len(col_top) else np.zeros((n1,), dtype=np.float64)
    src_prior = 1.0 - _normalize01(row_margin)
    tgt_prior = 1.0 - _normalize01(col_margin)
    node_prior = _normalize01(np.concatenate([src_prior, tgt_prior]))
    edge_scores = []
    for side_edges, offset, margins in [(graph.edges0, 0, src_prior), (graph.edges1, n0, tgt_prior)]:
        for u, v in np.asarray(side_edges, dtype=np.int64):
            if 0 <= u < len(margins) and 0 <= v < len(margins):
                edge_scores.append(float(0.5 * (margins[int(u)] + margins[int(v)])))
    return node_prior, _normalize01(np.asarray(edge_scores, dtype=np.float64))


def predict_node_edge_importance(graph, student_bundle: Dict[str, object], strict_method: bool = True) -> Dict[str, object]:
    features = build_student_features_from_scannet_graph(graph)
    node_prior, edge_prior = _affinity_entropy_prior(graph)
    return {
        "node_importance_prior": node_prior,
        "edge_importance_prior": edge_prior,
        "status": IMPORTANCE_PRIOR_ABLATION_ONLY,
        "student_status": STUDENT_SCHEMA_MISMATCH,
        "teacher_status": student_bundle.get("teacher_status", ""),
        "student_active": False,
        "teacher_active": False,
        "valid_for_full_method": False,
        "invalid_reason": "STUDENT_SCANNET_FEATURE_ADAPTER_MISSING; using affinity/ambiguity prior for probe-selection ablation only.",
        "feature_audit": features,
    }
