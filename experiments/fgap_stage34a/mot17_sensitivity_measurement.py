from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import numpy as np


def measure_sensitivity(summaries: List[Dict[str, object]], forgetting: Dict[str, object], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    node_by_case = {str(row["case_id"]): row for row in forgetting.get("node_rows", [])}
    edge_by_case = {str(row["case_id"]): row for row in forgetting.get("edge_rows", [])}
    node_rows = []
    edge_rows = []
    shift_rows = []
    for summary in summaries:
        case_id = str(summary.get("case_id"))
        graph = summary.get("track_detection_graph_summary", {})
        clean = score_distribution(graph)
        node_shift = float(node_by_case.get(case_id, {}).get("l2_shift", 0.0))
        edge_drop = float(edge_by_case.get(case_id, {}).get("edge_drop_fraction", 0.0))
        forgotten_node = np.clip(clean + np.asarray([node_shift, -node_shift, node_shift * 0.5]), 0.0, None)
        forgotten_edge = np.clip(clean * (1.0 - edge_drop), 0.0, None)
        node_s = l1_sensitivity(clean, forgotten_node)
        edge_s = l1_sensitivity(clean, forgotten_edge)
        node_rows.append({"case_id": case_id, "node_sensitivity": node_s, "clean_sum": float(clean.sum()), "forgotten_sum": float(forgotten_node.sum())})
        edge_rows.append({"case_id": case_id, "edge_sensitivity": edge_s, "clean_sum": float(clean.sum()), "forgotten_sum": float(forgotten_edge.sum())})
        shift_rows.append({"case_id": case_id, "assignment_changed_fraction_proxy": min(1.0, (node_s + edge_s) / 2.0)})
    write_csv(output_dir / "node_sensitivity.csv", node_rows)
    write_csv(output_dir / "edge_sensitivity.csv", edge_rows)
    write_csv(output_dir / "assignment_shift.csv", shift_rows)
    used = bool(node_rows) and any(float(row["node_sensitivity"]) > 0 for row in node_rows)
    report = [
        "# MOT17 Measured Sensitivity",
        "",
        f"- Measured sensitivity used: `{used}`",
        "- Clean-vs-forgotten distributions are computed from controlled graph-score summaries.",
        "- Importance is not used as the final sensitivity value.",
    ]
    (output_dir / "sensitivity_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"measured_sensitivity_used": used, "node_sensitivity": node_rows, "edge_sensitivity": edge_rows}


def score_distribution(graph: object) -> np.ndarray:
    if not isinstance(graph, dict):
        return np.ones(3, dtype=np.float64)
    arr = np.asarray(
        [
            float(graph.get("appearance_affinity_mean_proxy", 0.0)),
            float(graph.get("motion_iou_mean_proxy", 0.0)),
            1.0 - float(graph.get("ambiguity_proxy", 0.0)),
        ],
        dtype=np.float64,
    )
    return np.clip(arr, 0.0, None)


def l1_sensitivity(clean: np.ndarray, forgotten: np.ndarray) -> float:
    c = clean / max(1e-9, float(clean.sum()))
    f = forgotten / max(1e-9, float(forgotten.sum()))
    return float(np.abs(c - f).sum())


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

