import csv
import json
import os
import pickle
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

from experiments.fgap_stage7.llm_distillation_dataset import (
    EDGE_FEATURES,
    NODE_FEATURES,
    STRATEGIES,
    STRATEGY_FEATURES,
    load_csv_rows,
    matrix,
)

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
except Exception:  # pragma: no cover
    RandomForestClassifier = None
    LogisticRegression = None


def write_csv(path: str, rows: Sequence[Dict[str, object]], columns: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def split_cases(case_ids: Sequence[str], validation_fraction: float = 0.30) -> Tuple[set, set, str]:
    unique = sorted(set(case_ids))
    if len(unique) < 15:
        val_count = max(1, min(3, len(unique) // 3 or 1))
        return set(unique[:-val_count]), set(unique[-val_count:]), "tiny_case_holdout"
    val_count = max(1, int(round(len(unique) * validation_fraction)))
    return set(unique[:-val_count]), set(unique[-val_count:]), "case_holdout_70_30"


def _classifier(model_type: str, multiclass: bool = False):
    if RandomForestClassifier is None:
        raise RuntimeError("sklearn_unavailable")
    if model_type == "logistic_regression" and LogisticRegression is not None:
        return LogisticRegression(max_iter=1000, class_weight="balanced", multi_class="auto")
    return RandomForestClassifier(n_estimators=100, max_depth=4, class_weight="balanced", random_state=7)


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray, prefix: str) -> Dict[str, object]:
    out = {"task": prefix}
    if len(set(y_true.tolist())) >= 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        out["roc_auc"] = ""
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    out["positive_rate"] = float(np.mean(y_true)) if len(y_true) else 0.0
    return out


def _probability(model, x: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(x)
    if proba.shape[1] == 1:
        cls = int(model.classes_[0])
        return np.ones((x.shape[0],), dtype=np.float64) if cls == 1 else np.zeros((x.shape[0],), dtype=np.float64)
    one_index = list(model.classes_).index(1)
    return proba[:, one_index]


def train_binary_model(
    rows: Sequence[Dict[str, object]],
    features: Sequence[str],
    label: str,
    train_cases: set,
    val_cases: set,
    model_type: str,
    task_name: str,
):
    train_rows = [r for r in rows if r["case_id"] in train_cases]
    val_rows = [r for r in rows if r["case_id"] in val_cases]
    y_train = np.asarray([int(float(r[label])) for r in train_rows], dtype=np.int64)
    y_val = np.asarray([int(float(r[label])) for r in val_rows], dtype=np.int64)
    if len(train_rows) == 0 or len(val_rows) == 0 or len(set(y_train.tolist())) < 2:
        return None, {
            "task": task_name,
            "status": "not_trainable_label_degenerate",
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "train_positive_rate": float(np.mean(y_train)) if len(y_train) else 0.0,
        }, {
            "task": task_name,
            "status": "not_trainable_label_degenerate",
            "val_rows": len(val_rows),
            "val_positive_rate": float(np.mean(y_val)) if len(y_val) else 0.0,
        }
    model = _classifier(model_type)
    x_train = matrix(train_rows, features)
    x_val = matrix(val_rows, features)
    model.fit(x_train, y_train)
    train_prob = _probability(model, x_train)
    val_prob = _probability(model, x_val)
    train_pred = (train_prob >= 0.5).astype(np.int64)
    val_pred = (val_prob >= 0.5).astype(np.int64)
    train_metrics = {"status": "trained", "train_rows": len(train_rows), **_binary_metrics(y_train, train_prob, train_pred, task_name)}
    val_metrics = {"status": "trained", "val_rows": len(val_rows), **_binary_metrics(y_val, val_prob, val_pred, task_name)}
    return model, train_metrics, val_metrics


def train_strategy_model(rows: Sequence[Dict[str, object]], train_cases: set, val_cases: set, model_type: str):
    train_rows = [r for r in rows if r["case_id"] in train_cases]
    val_rows = [r for r in rows if r["case_id"] in val_cases]
    labels = sorted(set(r["recommended_strategy"] for r in train_rows))
    if len(train_rows) == 0 or len(val_rows) == 0 or len(labels) < 2:
        return None, {
            "task": "strategy",
            "status": "not_trainable_label_degenerate",
            "train_rows": len(train_rows),
            "label_distribution": dict(Counter(r.get("recommended_strategy", "") for r in train_rows)),
        }, {
            "task": "strategy",
            "status": "not_trainable_label_degenerate",
            "val_rows": len(val_rows),
        }, []
    model = _classifier(model_type, multiclass=True)
    x_train = matrix(train_rows, STRATEGY_FEATURES)
    x_val = matrix(val_rows, STRATEGY_FEATURES)
    y_train = np.asarray([r["recommended_strategy"] for r in train_rows])
    y_val = np.asarray([r["recommended_strategy"] for r in val_rows])
    model.fit(x_train, y_train)
    pred_train = model.predict(x_train)
    pred_val = model.predict(x_val)
    train_metrics = {
        "task": "strategy",
        "status": "trained",
        "train_rows": len(train_rows),
        "accuracy": float(accuracy_score(y_train, pred_train)),
        "macro_f1": float(f1_score(y_train, pred_train, average="macro", zero_division=0)),
    }
    val_metrics = {
        "task": "strategy",
        "status": "trained",
        "val_rows": len(val_rows),
        "accuracy": float(accuracy_score(y_val, pred_val)),
        "macro_f1": float(f1_score(y_val, pred_val, average="macro", zero_division=0)),
    }
    labels_all = sorted(set(y_train.tolist()) | set(y_val.tolist()) | set(STRATEGIES))
    cm = confusion_matrix(y_val, pred_val, labels=labels_all)
    cm_rows = []
    for i, actual in enumerate(labels_all):
        row = {"actual": actual}
        for j, predicted in enumerate(labels_all):
            row[predicted] = int(cm[i, j])
        cm_rows.append(row)
    return model, train_metrics, val_metrics, cm_rows


def train_students(output_dir: str, model_type: str = "random_forest") -> Dict[str, object]:
    node_rows = load_csv_rows(os.path.join(output_dir, "distill_node_dataset.csv"))
    edge_rows = load_csv_rows(os.path.join(output_dir, "distill_edge_dataset.csv"))
    strategy_rows = load_csv_rows(os.path.join(output_dir, "distill_strategy_dataset.csv"))
    case_ids = [r["case_id"] for r in strategy_rows]
    train_cases, val_cases, split_mode = split_cases(case_ids)
    os.makedirs(os.path.join(output_dir, "models"), exist_ok=True)
    train_metrics: List[Dict[str, object]] = []
    val_metrics: List[Dict[str, object]] = []
    model_paths: Dict[str, str] = {}

    node_model, node_train, node_val = train_binary_model(node_rows, NODE_FEATURES, "y_llm_probe", train_cases, val_cases, model_type, "node")
    train_metrics.append(node_train)
    val_metrics.append(node_val)
    if node_model is not None:
        path = os.path.join(output_dir, "models", "node_student.pkl")
        with open(path, "wb") as handle:
            pickle.dump({"model": node_model, "features": NODE_FEATURES}, handle)
        model_paths["node"] = path

    edge_model, edge_train, edge_val = train_binary_model(edge_rows, EDGE_FEATURES, "y_llm_edge", train_cases, val_cases, model_type, "edge")
    train_metrics.append(edge_train)
    val_metrics.append(edge_val)
    if edge_model is not None:
        path = os.path.join(output_dir, "models", "edge_student.pkl")
        with open(path, "wb") as handle:
            pickle.dump({"model": edge_model, "features": EDGE_FEATURES}, handle)
        model_paths["edge"] = path

    strategy_model, strategy_train, strategy_val, cm_rows = train_strategy_model(strategy_rows, train_cases, val_cases, model_type)
    train_metrics.append(strategy_train)
    val_metrics.append(strategy_val)
    if strategy_model is not None:
        path = os.path.join(output_dir, "models", "strategy_student.pkl")
        with open(path, "wb") as handle:
            pickle.dump({"model": strategy_model, "features": STRATEGY_FEATURES}, handle)
        model_paths["strategy"] = path

    metric_cols = sorted({k for row in train_metrics + val_metrics for k in row})
    write_csv(os.path.join(output_dir, "student_train_metrics.csv"), train_metrics, metric_cols)
    write_csv(os.path.join(output_dir, "student_val_metrics.csv"), val_metrics, metric_cols)
    cm_cols = ["actual"] + STRATEGIES
    write_csv(os.path.join(output_dir, "student_strategy_confusion.csv"), cm_rows, cm_cols)
    summary = {
        "split_mode": split_mode,
        "train_cases": sorted(train_cases),
        "val_cases": sorted(val_cases),
        "model_paths": model_paths,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
    }
    with open(os.path.join(output_dir, "student_training_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary

