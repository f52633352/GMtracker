from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

from experiments.fgap_stage34a.mot17_graph_summary_builder import load_stage33a_metrics


MISSING_METRICS = [
    {"metric": "HOTA", "reason": "TOOL_UNAVAILABLE"},
    {"metric": "DetA", "reason": "TOOL_UNAVAILABLE"},
    {"metric": "AssA", "reason": "TOOL_UNAVAILABLE"},
    {"metric": "LocA", "reason": "TOOL_UNAVAILABLE"},
    {"metric": "MT", "reason": "NOT_EMITTED_BY_CONTROLLED_EVAL"},
    {"metric": "ML", "reason": "NOT_EMITTED_BY_CONTROLLED_EVAL"},
]


def run_final_eval(stage33a_dir: Path, partition: Dict[str, object], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline, stage33a = load_stage33a_metrics(stage33a_dir)
    selected = partition.get("selected_config", {}) if partition else {}
    full_status = "BLOCKED_FULL_FIDELITY_TRACKING_OUTPUT_NOT_GENERATED"
    full_metrics = {
        "method": "MOT17_FULL_FIDELITY_FAPMATCHER",
        "metric_status": full_status,
        "candidate_reduction": selected.get("candidate_reduction", ""),
    }
    rows = [normalize("baseline_full_gm_adapter", baseline), normalize("Stage33A_FGAP_adaptive_k_affinity_motion_union", stage33a), full_metrics]
    write_csv(output_dir / "mot17_full_fidelity_summary.csv", rows)
    write_csv(output_dir / "mot17_full_fidelity_pair_or_sequence_metrics.csv", rows)
    write_csv(output_dir / "same_retained_baselines.csv", [
        {"method": "confidence_affinity_top_p_same_retained", "metric_status": "BLOCKED_FULL_FIDELITY_TRACKING_OUTPUT_NOT_GENERATED"},
        {"method": "random_same_retained", "metric_status": "BLOCKED_FULL_FIDELITY_TRACKING_OUTPUT_NOT_GENERATED"},
    ])
    write_csv(output_dir / "missing_metrics.csv", MISSING_METRICS + [{"metric": "full_fidelity_MOTA_IDF1", "reason": full_status}])
    report = [
        "# MOT17 Full-Fidelity Evaluation",
        "",
        "- Baseline and Stage 33A metrics were recovered from the same controlled split.",
        "- A true MOT result file for the new LLM/Student retained set was not generated.",
        "- Therefore full-fidelity MOTA/IDF1/FP/FN/IDs/Precision/Recall are not reported.",
        "- This avoids fabricating tracking metrics from proxy partition artifacts.",
    ]
    (output_dir / "eval_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {
        "baseline_metrics": normalize("baseline_full_gm_adapter", baseline),
        "stage33a_metrics": normalize("Stage33A_FGAP_adaptive_k_affinity_motion_union", stage33a),
        "full_fidelity_metrics": full_metrics,
        "confidence_top_p_metrics": {"metric_status": "BLOCKED_FULL_FIDELITY_TRACKING_OUTPUT_NOT_GENERATED"},
        "random_metrics": {"metric_status": "BLOCKED_FULL_FIDELITY_TRACKING_OUTPUT_NOT_GENERATED"},
        "candidate_reduction": selected.get("candidate_reduction", 0.0),
        "blockers": [full_status],
    }


def classify_fidelity(components: Dict[str, object], eval_result: Dict[str, object], output_dir: Path) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    checks = {
        "llm_teacher_used": bool(components.get("llm_teacher_used")),
        "student_trained": bool(components.get("student_trained")),
        "diffusion_style_node_forgetting_used": bool(components.get("diffusion_forgetting_used")),
        "edge_forgetting_used": bool(components.get("edge_forgetting_used")),
        "measured_sensitivity_used": bool(components.get("measured_sensitivity_used")),
        "sensitivity_weighted_partition_used": bool(components.get("sensitivity_partition_used")),
        "same_split_metrics_computed_for_full_method": eval_result.get("full_fidelity_metrics", {}).get("metric_status") != "BLOCKED_FULL_FIDELITY_TRACKING_OUTPUT_NOT_GENERATED",
        "candidate_reduction_computed": bool(eval_result.get("candidate_reduction", 0.0)),
    }
    status = "FULL_FIDELITY_MOT17_CONTROLLED" if all(checks.values()) else "PARTIAL_FIDELITY_MOT17_CONTROLLED"
    rows = [{"component": key, "active": value} for key, value in checks.items()]
    write_csv(output_dir / "mot17_method_fidelity_matrix.csv", rows)
    report = ["# MOT17 Method Fidelity", "", f"- Method fidelity status: `{status}`", ""]
    for key, value in checks.items():
        report.append(f"- {key}: `{value}`")
    (output_dir / "mot17_method_fidelity_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return status


def normalize(method: str, row: Dict[str, object]) -> Dict[str, object]:
    out = {"method": method}
    for key in ["MOTA", "IDF1", "FP", "FN", "IDs", "Precision", "Recall", "candidate_reduction", "metric_status", "metric_source"]:
        out[key] = row.get(key, "")
    return out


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

