from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from experiments.fgap_stage37d.motchallenge_format_converter import SEQUENCES
from experiments.fgap_stage37d.trackeval_feasibility_audit import write_csv, write_text


def _parse_mot(path: Path, is_gt: bool = False) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            if is_gt and len(parts) >= 7 and float(parts[6]) <= 0:
                continue
            rows.append({
                "frame": int(float(parts[0])),
                "id": int(float(parts[1])),
                "x": float(parts[2]),
                "y": float(parts[3]),
                "w": float(parts[4]),
                "h": float(parts[5]),
            })
    return rows


def _iou(a: Dict[str, float], b: Dict[str, float]) -> float:
    ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0.0


def _match_frame(gt_rows: List[Dict[str, float]], pred_rows: List[Dict[str, float]], iou_threshold: float) -> List[Tuple[int, int]]:
    matches: List[Tuple[int, int]] = []
    used_pred = set()
    candidates = []
    for gi, gt in enumerate(gt_rows):
        for pi, pred in enumerate(pred_rows):
            val = _iou(gt, pred)
            if val >= iou_threshold:
                candidates.append((val, gi, pi))
    for _val, gi, pi in sorted(candidates, reverse=True):
        if gi in {m[0] for m in matches} or pi in used_pred:
            continue
        matches.append((gi, pi))
        used_pred.add(pi)
    return matches


def compute_mt_ml_for_pair(gt_path: Path, result_path: Path, iou_threshold: float = 0.5) -> Dict[str, object]:
    gt = _parse_mot(gt_path, is_gt=True)
    pred = _parse_mot(result_path, is_gt=False)
    gt_by_frame: Dict[int, List[Dict[str, float]]] = defaultdict(list)
    pred_by_frame: Dict[int, List[Dict[str, float]]] = defaultdict(list)
    gt_life: Dict[int, int] = defaultdict(int)
    gt_hits: Dict[int, int] = defaultdict(int)
    for row in gt:
        gt_by_frame[row["frame"]].append(row)
        gt_life[row["id"]] += 1
    for row in pred:
        pred_by_frame[row["frame"]].append(row)
    for frame, gt_rows in gt_by_frame.items():
        pred_rows = pred_by_frame.get(frame, [])
        for gi, _pi in _match_frame(gt_rows, pred_rows, iou_threshold):
            gt_hits[gt_rows[gi]["id"]] += 1
    ratios = {gid: (gt_hits.get(gid, 0) / life if life else 0.0) for gid, life in gt_life.items()}
    mt = sum(1 for r in ratios.values() if r >= 0.8)
    ml = sum(1 for r in ratios.values() if r <= 0.2)
    pt = len(ratios) - mt - ml
    return {
        "gt_trajectories": len(ratios),
        "MT": mt,
        "ML": ml,
        "PT": pt,
        "mean_coverage": float(np.mean(list(ratios.values()))) if ratios else 0.0,
        "iou_threshold": iou_threshold,
    }


def compute_mt_ml(output_dir: Path, paths: Dict[str, Dict[str, Path]], convertible: bool) -> Dict[str, object]:
    stage = output_dir / "stage37d_c_mt_ml"
    feas_rows = []
    metric_rows = []
    if not convertible:
        feas_rows.append({
            "mt_ml_feasible": False,
            "reason": "FORMAT_UNAVAILABLE",
            "detail": "At least one core method lacks MOTChallenge-like result or GT rows.",
        })
        write_csv(stage / "mt_ml_feasibility.csv", feas_rows)
        write_text(stage / "mt_ml_report.md", "MT/ML not computed because format conversion is unavailable.\n")
        return {"computed": False, "metrics": [], "reason": "FORMAT_UNAVAILABLE"}

    for method in ["baseline_full_gm_adapter", "Stage33A_FGAP_adaptive_k_affinity_motion_union", "Stage36B_38D_full_fidelity"]:
        info = paths[method]
        totals = {"gt_trajectories": 0, "MT": 0, "ML": 0, "PT": 0}
        coverage_values = []
        for seq in SEQUENCES:
            result_path = info["result_dir"] / f"{seq}.txt"
            gt_path = info["gt_dir"] / seq / "gt" / "gt.txt"
            row = compute_mt_ml_for_pair(gt_path, result_path)
            metric_rows.append({"method": method, "sequence": seq, **row})
            for key in totals:
                totals[key] += int(row[key])
            coverage_values.append(float(row["mean_coverage"]))
        metric_rows.append({
            "method": method,
            "sequence": "OVERALL",
            **totals,
            "mean_coverage": float(np.mean(coverage_values)) if coverage_values else 0.0,
            "iou_threshold": 0.5,
        })
    feas_rows.append({
        "mt_ml_feasible": True,
        "reason": "COMPUTED_FROM_CONTROLLED_GT_AND_TRACK_OUTPUTS",
        "detail": "Greedy per-frame IoU>=0.5 matching over controlled subset; GT used only for metric computation.",
    })
    write_csv(stage / "mt_ml_feasibility.csv", feas_rows)
    write_csv(stage / "mt_ml_metrics.csv", metric_rows)
    write_text(
        stage / "mt_ml_report.md",
        "# MT/ML Computation\n\n"
        "- status: computed\n"
        "- split: MOT17 controlled 4x50 frames\n"
        "- matching: greedy IoU >= 0.5\n"
        "- this is controlled-subset metric computation, not official MOTChallenge evaluation\n",
    )
    return {"computed": True, "metrics": metric_rows, "reason": "COMPUTED_FROM_CONTROLLED_GT_AND_TRACK_OUTPUTS"}

