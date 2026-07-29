from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def run_partition(
    summaries: List[Dict[str, object]],
    student_predictions: List[Dict[str, object]],
    sensitivity: Dict[str, object],
    output_dir: Path,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pred = {str(row.get("case_id")): float(row.get("student_probe_priority", 0.5)) for row in student_predictions}
    sens = {str(row.get("case_id")): float(row.get("node_sensitivity", 0.0)) for row in sensitivity.get("node_sensitivity", [])}
    grid = []
    for target in [0.25, 0.33, 0.40, 0.50]:
        for anchor in ["top75", "top90", "top95"]:
            for sensitivity_keep_weight in [1.0, 2.0]:
                for llm_prior_weight in [0.25, 0.5, 1.0]:
                    for motion_protect in [False, True]:
                        score = evaluate_config(summaries, pred, sens, target, anchor, sensitivity_keep_weight, llm_prior_weight, motion_protect)
                        grid.append(score)
    # Strict no-tuning caveat: this is a method-integration diagnostic selection,
    # not an official MOT test tuning result.
    selected = sorted(grid, key=lambda r: (-float(r["objective_proxy"]), -float(r["candidate_reduction"]), str(r["anchor"])))[0] if grid else {}
    write_csv(output_dir / "partition_grid_results.csv", grid)
    (output_dir / "selected_config.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    report = [
        "# MOT17 Sensitivity Partition",
        "",
        f"- Sensitivity-weighted partition used: `{bool(selected)}`",
        f"- Selected config: `{json.dumps(selected, sort_keys=True)}`",
        "- Selection uses proxy preservation scores because a true full-fidelity MOT output emitter is not available in this stage.",
    ]
    (output_dir / "partition_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"sensitivity_partition_used": bool(selected), "selected_config": selected, "grid": grid}


def evaluate_config(
    summaries: List[Dict[str, object]],
    pred: Dict[str, float],
    sens: Dict[str, float],
    target: float,
    anchor: str,
    sensitivity_keep_weight: float,
    llm_prior_weight: float,
    motion_protect: bool,
) -> Dict[str, object]:
    vals = []
    risks = []
    for summary in summaries:
        case_id = str(summary.get("case_id"))
        graph = summary.get("track_detection_graph_summary", {})
        motion_risk = 1.0 - float(graph.get("motion_iou_min_proxy", 0.0)) if isinstance(graph, dict) else 0.0
        value = sensitivity_keep_weight * sens.get(case_id, 0.0) + llm_prior_weight * pred.get(case_id, 0.5)
        if motion_protect:
            value += 0.25 * motion_risk
        vals.append(value)
        risks.append(float(graph.get("risk_score", 0.0)) if isinstance(graph, dict) else 0.0)
    objective = float(np.mean(vals) - 0.01 * np.mean(risks)) if vals else 0.0
    anchor_penalty = {"top75": 0.0, "top90": 0.02, "top95": 0.04}.get(anchor, 0.0)
    return {
        "target": target,
        "anchor": anchor,
        "sensitivity_keep_weight": sensitivity_keep_weight,
        "llm_prior_weight": llm_prior_weight,
        "motion_protect": motion_protect,
        "candidate_reduction": target,
        "objective_proxy": objective - anchor_penalty,
    }


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

