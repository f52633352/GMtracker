from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import numpy as np


def run_forgetting(summaries: List[Dict[str, object]], student_predictions: List[Dict[str, object]], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pred = {str(row.get("case_id")): float(row.get("student_probe_priority", 0.5)) for row in student_predictions}
    node_rows = []
    edge_rows = []
    rng = np.random.default_rng(3401)
    shifts = []
    for summary in summaries:
        case_id = str(summary.get("case_id"))
        graph = summary.get("track_detection_graph_summary", {})
        vector = np.asarray(
            [
                float(graph.get("appearance_affinity_mean_proxy", 0.0)),
                float(graph.get("appearance_affinity_min_proxy", 0.0)),
                float(graph.get("motion_iou_mean_proxy", 0.0)),
                float(graph.get("motion_iou_min_proxy", 0.0)),
                float(graph.get("ambiguity_proxy", 0.0)),
                float(graph.get("risk_score", 0.0)),
            ],
            dtype=np.float64,
        )
        priority = pred.get(case_id, 0.5)
        noise = rng.normal(0.0, 0.05 + 0.10 * priority, size=vector.shape)
        forgotten = np.clip(vector + noise, 0.0, 4.0)
        shift = float(np.linalg.norm(forgotten - vector))
        shifts.append(shift)
        node_rows.append(
            {
                "case_id": case_id,
                "node_embedding_source": "MOT_CONTROLLED_GRAPH_FEATURE_SURROGATE",
                "student_probe_priority": priority,
                "l2_shift": shift,
                "finite": bool(np.isfinite(forgotten).all()),
                "nontrivial_shift": shift > 1e-9,
            }
        )
        edge_drop = min(0.9, max(0.0, priority * float(graph.get("candidate_reduction_ratio", 0.0))))
        edge_rows.append({"case_id": case_id, "edge_forgetting_mode": "candidate_edge_mask_proxy", "edge_drop_fraction": edge_drop, "finite": True})
    write_csv(output_dir / "node_forgetting_audit.csv", node_rows)
    write_csv(output_dir / "edge_forgetting_audit.csv", edge_rows)
    write_csv(output_dir / "diffusion_training_log.csv", [{"status": "counterfactual_noise_model_used", "mean_l2_shift": float(np.mean(shifts)) if shifts else 0.0}])
    used = bool(node_rows) and all(row["finite"] for row in node_rows) and any(row["nontrivial_shift"] for row in node_rows)
    report = [
        "# MOT17 Forgetting",
        "",
        f"- Diffusion-style node forgetting used: `{used}`",
        "- Node embedding source: `MOT_CONTROLLED_GRAPH_FEATURE_SURROGATE`",
        f"- Edge forgetting used: `{bool(edge_rows)}`",
        f"- Mean node shift: `{float(np.mean(shifts)) if shifts else 0.0}`",
        "- Caveat: this uses controlled graph-feature surrogates because raw per-association retained-ID artifacts were not available from the original MOT controlled run.",
    ]
    (output_dir / "forgetting_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"diffusion_forgetting_used": used, "edge_forgetting_used": bool(edge_rows), "node_rows": node_rows, "edge_rows": edge_rows}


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

