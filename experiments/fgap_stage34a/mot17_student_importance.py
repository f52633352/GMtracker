from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np


FEATURE_KEYS = [
    "candidate_reduction_ratio",
    "risk_score",
    "appearance_affinity_mean_proxy",
    "appearance_affinity_min_proxy",
    "motion_iou_mean_proxy",
    "motion_iou_min_proxy",
    "ambiguity_proxy",
    "local_graph_density_proxy",
    "low_iou_pair_count",
    "low_affinity_pair_count",
]


def train_student(summaries: List[Dict[str, object]], labels: List[Dict[str, object]], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    by_case = {str(row.get("case_id")): row for row in labels}
    dataset: List[Dict[str, object]] = []
    for summary in summaries:
        case_id = str(summary.get("case_id"))
        label = by_case.get(case_id)
        if not label:
            continue
        graph = summary.get("track_detection_graph_summary", {})
        row = {"case_id": case_id}
        for key in FEATURE_KEYS:
            row[key] = float(graph.get(key, 0.0)) if isinstance(graph, dict) else 0.0
        row["target_node_importance"] = float(label.get("node_importance", 0.5))
        row["target_edge_importance"] = float(label.get("edge_importance", 0.5))
        row["target_probe_priority"] = float(label.get("probe_priority", 0.5))
        row["target_partition_risk"] = float(label.get("partition_risk", 0.5))
        dataset.append(row)
    write_dataset(output_dir / "student_dataset.csv", dataset)
    if len(dataset) < 3:
        write_report(output_dir, False, ["MOT17_STUDENT_BLOCKED_TOO_FEW_LABELS"], 0.0, {})
        return {"student_trained": False, "predictions_nonconstant": False, "predictions": [], "blockers": ["MOT17_STUDENT_BLOCKED_TOO_FEW_LABELS"]}
    x = np.asarray([[float(row[key]) for key in FEATURE_KEYS] for row in dataset], dtype=np.float64)
    y = np.asarray([float(row["target_probe_priority"]) for row in dataset], dtype=np.float64)
    model = RidgeStudent().fit(x, y)
    preds = model.predict(x)
    nonconstant = bool(np.std(preds) > 1e-9)
    with (output_dir / "student_model.pkl").open("wb") as f:
        pickle.dump({"model": model, "feature_keys": FEATURE_KEYS}, f)
    metrics = {
        "sample_count": len(dataset),
        "prediction_std": float(np.std(preds)),
        "target_std": float(np.std(y)),
        "mae_train": float(np.mean(np.abs(preds - y))),
        "small_data_limitation": True,
    }
    write_metrics(output_dir / "student_train_metrics.csv", metrics)
    write_feature_importance(output_dir / "student_feature_importance.csv", model)
    pred_rows = [{"case_id": row["case_id"], "student_probe_priority": float(pred)} for row, pred in zip(dataset, preds)]
    write_dataset(output_dir / "student_predictions.csv", pred_rows)
    blockers = [] if nonconstant else ["MOT17_STUDENT_PREDICTIONS_CONSTANT"]
    write_report(output_dir, True, blockers, float(np.std(preds)), metrics)
    return {"student_trained": True, "predictions_nonconstant": nonconstant, "predictions": pred_rows, "blockers": blockers}


class RidgeStudent:
    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RidgeStudent":
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0) + 1e-9
        z = (x - self.mean_) / self.scale_
        design = np.column_stack([np.ones(z.shape[0]), z])
        reg = np.eye(design.shape[1]) * self.alpha
        reg[0, 0] = 0.0
        self.coef_ = np.linalg.pinv(design.T @ design + reg) @ design.T @ y
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("model is not fit")
        z = (x - self.mean_) / self.scale_
        design = np.column_stack([np.ones(z.shape[0]), z])
        return np.clip(design @ self.coef_, 0.0, 1.0)


def write_dataset(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_metrics(path: Path, metrics: Dict[str, object]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)


def write_feature_importance(path: Path, model: RidgeStudent) -> None:
    coef = model.coef_[1:] if model.coef_ is not None else np.zeros(len(FEATURE_KEYS))
    rows = [{"feature": key, "coefficient_abs": float(abs(value)), "coefficient": float(value)} for key, value in zip(FEATURE_KEYS, coef)]
    write_dataset(path, rows)


def write_report(output_dir: Path, trained: bool, blockers: List[str], prediction_std: float, metrics: Dict[str, object]) -> None:
    lines = [
        "# MOT17 Student Importance",
        "",
        f"- Student trained: `{trained}`",
        f"- Prediction std: `{prediction_std}`",
        f"- Small-data limitation: `{metrics.get('small_data_limitation', True)}`",
        f"- Blockers: `{', '.join(blockers) if blockers else 'none'}`",
    ]
    (output_dir / "student_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

