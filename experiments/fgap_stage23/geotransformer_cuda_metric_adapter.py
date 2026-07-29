from __future__ import annotations

import csv
import json
import math
import pickle
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np


def run_metric_adapter(outputs_pickle: str, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_path = output_dir / "geotransformer_cuda_pair_metrics.csv"
    summary_path = output_dir / "geotransformer_cuda_summary.csv"
    if not outputs_pickle or not Path(outputs_pickle).exists():
        write_empty_metrics(pair_path, summary_path)
        write_report(output_dir, {}, ["FORWARD_OUTPUTS_UNAVAILABLE"])
        return {"metrics": {}, "metric_adapter_ready": False, "blockers": ["FORWARD_OUTPUTS_UNAVAILABLE"]}

    with Path(outputs_pickle).open("rb") as f:
        payload = pickle.load(f)
    metric_rows: List[Dict[str, object]] = []
    for output in payload.get("outputs", []):
        try:
            metric_rows.append(compute_pair_metrics(output))
        except Exception as exc:  # noqa: BLE001
            metric_rows.append({"pair_id": output.get("pair_id", ""), "metric_status": "failed", "error": f"{type(exc).__name__}: {exc}"})

    write_rows(pair_path, metric_rows)
    summary = summarize_metrics([row for row in metric_rows if row.get("metric_status") == "ok"])
    write_rows(summary_path, [summary])
    write_report(output_dir, summary, [])
    return {"metrics": summary, "metric_adapter_ready": bool(metric_rows), "blockers": []}


def rotation_error_deg(gt: np.ndarray, pred: np.ndarray) -> float:
    r_gt = gt[:3, :3]
    r_pr = pred[:3, :3]
    trace = np.trace(r_pr.T @ r_gt)
    value = (trace - 1.0) / 2.0
    value = max(-1.0, min(1.0, float(value)))
    return float(math.degrees(math.acos(value)))


def translation_error(gt: np.ndarray, pred: np.ndarray) -> float:
    return float(np.linalg.norm(gt[:3, 3] - pred[:3, 3]))


def compute_pair_metrics(pair_output: Dict[str, object], acceptance_radius: float = 0.1) -> Dict[str, object]:
    pair_id = str(pair_output.get("pair_id", ""))
    gt = np.asarray(pair_output["transform"], dtype=np.float64)
    est = np.asarray(pair_output["estimated_transform"], dtype=np.float64)
    ref_corr = np.asarray(pair_output.get("ref_corr_points", np.empty((0, 3))), dtype=np.float64)
    src_corr = np.asarray(pair_output.get("src_corr_points", np.empty((0, 3))), dtype=np.float64)

    num_matches = int(min(ref_corr.shape[0], src_corr.shape[0]))
    if num_matches > 0:
        src_h = np.concatenate([src_corr[:num_matches], np.ones((num_matches, 1))], axis=1)
        aligned = (gt @ src_h.T).T[:, :3]
        distances = np.linalg.norm(aligned - ref_corr[:num_matches], axis=1)
        num_inliers = int(np.sum(distances < acceptance_radius))
        ir = float(num_inliers / num_matches)
    else:
        num_inliers = 0
        ir = 0.0

    rre = rotation_error_deg(gt, est)
    rte = translation_error(gt, est)
    return {
        "pair_id": pair_id,
        "PIR": "NA",
        "PIR_proxy": "NA",
        "FMR_pair_success": bool(ir > 0.05),
        "IR": ir,
        "RR_pair_success": bool(rre < 15.0 and rte < 0.3),
        "RRE": rre,
        "RTE": rte,
        "num_matches": num_matches,
        "num_inliers": num_inliers,
        "metric_status": "ok",
        "metric_notes": "GeoTransformer official-extension smoke; exact PIR labels unavailable.",
    }


def summarize_metrics(rows: Iterable[Dict[str, object]]) -> Dict[str, object]:
    rows = list(rows)
    if not rows:
        return {
            "num_pairs": 0,
            "PIR": "NA",
            "PIR_proxy": "NA",
            "FMR": "NA",
            "IR": "NA",
            "RR": "NA",
            "RRE": "NA",
            "RTE": "NA",
        }
    return {
        "num_pairs": len(rows),
        "PIR": "NA",
        "PIR_proxy": "NA",
        "FMR": mean(1.0 if row["FMR_pair_success"] else 0.0 for row in rows),
        "IR": mean(float(row["IR"]) for row in rows),
        "RR": mean(1.0 if row["RR_pair_success"] else 0.0 for row in rows),
        "RRE": mean(float(row["RRE"]) for row in rows),
        "RTE": mean(float(row["RTE"]) for row in rows),
        "num_matches": mean(float(row["num_matches"]) for row in rows),
        "num_inliers": mean(float(row["num_inliers"]) for row in rows),
    }


def mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return float("nan")
    return float(sum(values) / len(values))


def write_empty_metrics(pair_path: Path, summary_path: Path) -> None:
    write_rows(pair_path, [{"pair_id": "", "metric_status": "skipped", "error": "forward outputs unavailable"}])
    write_rows(summary_path, [{"num_pairs": 0, "PIR": "NA", "PIR_proxy": "NA", "FMR": "NA", "IR": "NA", "RR": "NA", "RRE": "NA", "RTE": "NA"}])


def write_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = sorted({key for row in rows for key in row.keys()}) or ["status"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_report(output_dir: Path, summary: Dict[str, object], blockers: List[str]) -> None:
    report = [
        "# Stage 23 Official Extension Metric Adapter",
        "",
        "Exact PIR labels are unavailable, so exact PIR is not reported.",
        f"- Metrics: `{json.dumps(summary) if summary else '{}'}`",
        f"- Blockers: `{', '.join(blockers) or 'none'}`",
    ]
    (output_dir / "metric_adapter_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
