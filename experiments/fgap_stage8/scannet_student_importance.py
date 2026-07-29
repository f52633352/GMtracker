import csv
import json
import os
import pickle
from typing import Dict, Iterable, List

import numpy as np


class StrictStudentBlocker(RuntimeError):
    pass


def write_csv(path: str, fieldnames: Iterable[str], rows: List[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_teacher_labels(parsed_jsonl: str) -> List[Dict[str, object]]:
    if not os.path.exists(parsed_jsonl):
        return []
    rows = []
    with open(parsed_jsonl, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_node_student_dataset(graphs, teacher_rows: List[Dict[str, object]], output_dir: str) -> List[Dict[str, object]]:
    teacher_by_pair = {r.get("pair_id"): r for r in teacher_rows}
    rows: List[Dict[str, object]] = []
    for graph in graphs:
        teacher = teacher_by_pair.get(graph.pair_id, {})
        labels = teacher.get("node_importance", {})
        aff = np.asarray(graph.node_affinity, dtype=np.float32)
        for side, count in [("source", len(graph.keypoints0)), ("target", len(graph.keypoints1))]:
            degree_edges = graph.edges0 if side == "source" else graph.edges1
            degree = np.bincount(np.asarray(degree_edges, dtype=np.int64).reshape(-1), minlength=count)
            for i in range(count):
                if side == "source":
                    best_aff = float(np.max(aff[i]))
                    std_aff = float(np.std(aff[i]))
                else:
                    best_aff = float(np.max(aff[:, i]))
                    std_aff = float(np.std(aff[:, i]))
                key = f"{side}:{i}"
                if key not in labels:
                    continue
                rows.append(
                    {
                        "pair_id": graph.pair_id,
                        "side": side,
                        "node_id": int(i),
                        "degree": int(degree[i]),
                        "best_affinity": best_aff,
                        "affinity_std": std_aff,
                        "teacher_importance": float(labels[key]),
                    }
                )
    write_csv(
        os.path.join(output_dir, "scannet_student_dataset.csv"),
        ["pair_id", "side", "node_id", "degree", "best_affinity", "affinity_std", "teacher_importance"],
        rows,
    )
    return rows


def train_scannet_student_or_block(dataset_rows: List[Dict[str, object]], output_dir: str, min_rows: int = 8) -> Dict[str, object]:
    os.makedirs(output_dir, exist_ok=True)
    if len(dataset_rows) < int(min_rows):
        write_csv(
            os.path.join(output_dir, "scannet_student_metrics.csv"),
            ["student_trained", "num_rows", "status", "invalid_reason"],
            [
                {
                    "student_trained": False,
                    "num_rows": len(dataset_rows),
                    "status": "STRICT_PIPELINE_BLOCKED_SCANNET_STUDENT_INSUFFICIENT_LABELS",
                    "invalid_reason": "ScanNet-specific teacher labels are insufficient for a strict student.",
                }
            ],
        )
        raise StrictStudentBlocker("STRICT_PIPELINE_BLOCKED_SCANNET_STUDENT_INSUFFICIENT_LABELS")
    # A deliberately small closed-form ridge regressor avoids adding a heavy
    # dependency while still training a ScanNet-specific student from labels.
    X = np.asarray([[r["degree"], r["best_affinity"], r["affinity_std"]] for r in dataset_rows], dtype=np.float64)
    y = np.asarray([r["teacher_importance"] for r in dataset_rows], dtype=np.float64)
    X_aug = np.c_[np.ones((len(X), 1)), X]
    reg = 1e-3 * np.eye(X_aug.shape[1])
    coef = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y)
    pred = X_aug @ coef
    mse = float(np.mean((pred - y) ** 2))
    model = {"type": "ridge_node_importance_student", "coef": coef.tolist(), "features": ["bias", "degree", "best_affinity", "affinity_std"]}
    with open(os.path.join(output_dir, "scannet_student_model.pkl"), "wb") as handle:
        pickle.dump(model, handle)
    write_csv(
        os.path.join(output_dir, "scannet_student_metrics.csv"),
        ["student_trained", "num_rows", "mse", "status", "invalid_reason"],
        [{"student_trained": True, "num_rows": len(dataset_rows), "mse": mse, "status": "STUDENT_ACTIVE", "invalid_reason": ""}],
    )
    return model


def predict_node_importance_with_student(graph, model: Dict[str, object]) -> np.ndarray:
    coef = np.asarray(model["coef"], dtype=np.float64)
    aff = np.asarray(graph.node_affinity, dtype=np.float32)
    values = []
    for side, count in [("source", len(graph.keypoints0)), ("target", len(graph.keypoints1))]:
        degree_edges = graph.edges0 if side == "source" else graph.edges1
        degree = np.bincount(np.asarray(degree_edges, dtype=np.int64).reshape(-1), minlength=count)
        for i in range(count):
            best_aff = float(np.max(aff[i])) if side == "source" else float(np.max(aff[:, i]))
            std_aff = float(np.std(aff[i])) if side == "source" else float(np.std(aff[:, i]))
            row = np.asarray([1.0, degree[i], best_aff, std_aff], dtype=np.float64)
            values.append(float(row @ coef))
    arr = np.asarray(values, dtype=np.float32)
    if arr.size:
        lo, hi = float(np.min(arr)), float(np.max(arr))
        arr = (arr - lo) / max(hi - lo, 1e-12)
    return arr
