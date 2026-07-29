import csv
import os
import shutil
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import motmetrics as mm
import numpy as np

if not hasattr(np, "asfarray"):
    np.asfarray = lambda value, dtype=float: np.asarray(value, dtype=dtype)


REQUESTED_METRICS = [
    "mota",
    "motp",
    "idf1",
    "idp",
    "idr",
    "mostly_tracked",
    "mostly_lost",
    "num_false_positives",
    "num_misses",
    "num_switches",
    "num_fragmentations",
    "precision",
    "recall",
]


def select_gt_file(mot_root: str, sequence: str) -> str:
    for suffix in ("DPM", "FRCNN", "SDP"):
        path = os.path.join(mot_root, f"{sequence}-{suffix}", "gt", "gt.txt")
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No GT file found for {sequence} under {mot_root}")


def _read_mot_rows(path: str) -> List[List[float]]:
    rows: List[List[float]] = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for raw in reader:
            if not raw:
                continue
            rows.append([float(item) for item in raw])
    return rows


def write_gt_subset(
    source_gt: str,
    output_gt: str,
    evaluated_frames: Sequence[int],
    keep_marked_only: bool = True,
    pedestrian_classes: Sequence[int] = (1,),
) -> Dict[str, object]:
    frames = set(int(frame) for frame in evaluated_frames)
    kept = []
    total_in_frames = 0
    for row in _read_mot_rows(source_gt):
        frame = int(row[0])
        if frame not in frames:
            continue
        total_in_frames += 1
        if keep_marked_only and len(row) > 6 and int(row[6]) != 1:
            continue
        if pedestrian_classes and len(row) > 7 and int(row[7]) not in set(int(item) for item in pedestrian_classes):
            continue
        kept.append(row)
    os.makedirs(os.path.dirname(output_gt), exist_ok=True)
    with open(output_gt, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        for row in kept:
            writer.writerow(_format_row(row))
    return {
        "source_gt": source_gt,
        "output_gt": output_gt,
        "frames": len(frames),
        "total_rows_in_evaluated_frames": total_in_frames,
        "kept_rows": len(kept),
        "filter": f"frames in evaluated set; mark==1; class in {list(pedestrian_classes)}",
    }


def _format_row(row: Sequence[float]) -> List[object]:
    out = []
    for idx, value in enumerate(row):
        if idx in {0, 1, 6, 7}:
            out.append(int(value))
        else:
            out.append(float(value))
    return out


def _rows_by_frame(rows: Sequence[Sequence[float]]) -> Dict[int, List[Sequence[float]]]:
    out: Dict[int, List[Sequence[float]]] = {}
    for row in rows:
        out.setdefault(int(row[0]), []).append(row)
    return out


def evaluate_mot_style(gt_file: str, result_file: str, frames: Optional[Sequence[int]] = None, max_iou: float = 0.5) -> Dict[str, float]:
    gt_rows = _read_mot_rows(gt_file)
    result_rows = _read_mot_rows(result_file)
    gt_by_frame = _rows_by_frame(gt_rows)
    res_by_frame = _rows_by_frame(result_rows)
    if frames is None:
        frame_values = sorted(set(gt_by_frame).union(res_by_frame))
    else:
        frame_values = sorted(set(int(frame) for frame in frames))

    acc = mm.MOTAccumulator(auto_id=True)
    for frame in frame_values:
        gt_items = gt_by_frame.get(frame, [])
        res_items = res_by_frame.get(frame, [])
        gt_ids = [int(row[1]) for row in gt_items]
        res_ids = [int(row[1]) for row in res_items]
        gt_boxes = np.asarray([row[2:6] for row in gt_items], dtype=float)
        res_boxes = np.asarray([row[2:6] for row in res_items], dtype=float)
        if gt_boxes.size == 0 or res_boxes.size == 0:
            distances = np.empty((len(gt_ids), len(res_ids)))
            if len(gt_ids) and not len(res_ids):
                distances = np.empty((len(gt_ids), 0))
            elif len(res_ids) and not len(gt_ids):
                distances = np.empty((0, len(res_ids)))
        else:
            distances = mm.distances.iou_matrix(gt_boxes, res_boxes, max_iou=max_iou)
        acc.update(gt_ids, res_ids, distances)

    mh = mm.metrics.create()
    available = [metric for metric in REQUESTED_METRICS if metric in mh.metrics]
    summary = mh.compute(acc, metrics=available, name="seq")
    row = summary.loc["seq"]
    result: Dict[str, float] = {"frames_evaluated": float(len(frame_values))}
    for metric in REQUESTED_METRICS:
        result[metric] = float(row[metric]) if metric in row and np.isfinite(float(row[metric])) else float("nan")
    return result


def aggregate_metric_rows(rows: Sequence[Dict[str, object]]) -> Dict[str, float]:
    numeric: Dict[str, List[float]] = {metric: [] for metric in REQUESTED_METRICS}
    frames = []
    for row in rows:
        frames.append(float(row.get("frames_evaluated", 0.0)))
        for metric in REQUESTED_METRICS:
            value = row.get(metric)
            if value is not None and np.isfinite(float(value)):
                numeric[metric].append(float(value))
    out = {"frames_evaluated": float(np.sum(frames))}
    for metric, values in numeric.items():
        if metric in {"mostly_tracked", "mostly_lost", "num_false_positives", "num_misses", "num_switches", "num_fragmentations"}:
            out[metric] = float(np.sum(values)) if values else float("nan")
        else:
            out[metric] = float(np.mean(values)) if values else float("nan")
    return out
