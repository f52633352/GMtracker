from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

from mot17_calibrated_eval import evaluate_config, ensure_dir, write_csv
from mot17_calibration_split import TUNE_SEQUENCES


GRID = {
    "candidate_reduction_target": [0.25, 0.33, 0.40, 0.50],
    "anchor_policy": ["top90", "top95", "top98"],
    "min_candidates_per_track": [1, 2, 3],
    "min_candidates_per_detection": [1, 2],
    "motion_protect": ["on", "off"],
    "identity_continuity_protect": ["on", "off"],
    "llm_prior_weight": [0.25, 0.5, 1.0],
    "sensitivity_keep_weight": [1.0, 2.0],
    "edge_sensitivity_weight": [1.0, 2.0],
    "patch_or_overlap_protect": [0.0, 0.1, 0.25],
}


def config_iter() -> list[dict[str, Any]]:
    keys = list(GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*(GRID[k] for k in keys))]


def objective_quality(row: dict[str, Any], stage33a: dict[str, float], stage36b: dict[str, float]) -> tuple:
    mota = float(row["MOTA"])
    ids = float(row["IDs"])
    idf1 = float(row["IDF1"])
    red = float(row["candidate_reduction"])
    return (
        ids <= stage36b["IDs"],
        -abs(max(0.0, stage33a["MOTA"] - mota)),
        -ids,
        idf1,
        red,
    )


def objective_balanced(row: dict[str, Any], stage33a: dict[str, float], stage36b: dict[str, float]) -> tuple:
    mota = float(row["MOTA"])
    ids = float(row["IDs"])
    idf1 = float(row["IDF1"])
    red = float(row["candidate_reduction"])
    return (
        red >= 0.33,
        ids <= 30,
        -abs(max(0.0, stage33a["MOTA"] - mota)),
        -ids,
        red,
        idf1,
    )


def run_calibration_grid(repo_root: Path, npy_root: Path, stage34a_dir: Path, stage33a_tune: dict[str, float], stage36b_tune: dict[str, float], output_dir: Path, max_configs: int | None = None) -> dict[str, Any]:
    stage = ensure_dir(output_dir / "stage37b_d_calibration")
    q_path = stage / "selected_quality_preserving_config.json"
    b_path = stage / "selected_balanced_config.json"
    grid_path = stage / "calibration_grid_results.csv"
    if q_path.exists() and b_path.exists() and grid_path.exists():
        selected_q_payload = json.loads(q_path.read_text(encoding="utf-8"))
        selected_b_payload = json.loads(b_path.read_text(encoding="utf-8"))
        import csv

        with grid_path.open("r", encoding="utf-8", newline="") as handle:
            grid_count = sum(1 for _ in csv.DictReader(handle))
        return {
            "calibration_run": True,
            "grid_count": grid_count,
            "selected_quality_preserving_config": {
                "config_id": selected_q_payload["config_id"],
                "config": selected_q_payload["config"],
                "tune_metrics": selected_q_payload["tune_metrics"],
            },
            "selected_balanced_config": {
                "config_id": selected_b_payload["config_id"],
                "config": selected_b_payload["config"],
                "tune_metrics": selected_b_payload["tune_metrics"],
            },
            "cache_reused": True,
        }
    results = []
    configs = config_iter()
    if max_configs:
        configs = configs[:max_configs]
    for idx, config in enumerate(configs):
        method = f"grid_{idx:05d}"
        eval_result = evaluate_config(repo_root, npy_root, stage34a_dir, TUNE_SEQUENCES, config, method, output_tracking_root=None)
        overall = eval_result["overall"]
        row = {
            "config_id": method,
            **config,
            "MOTA": overall["MOTA"],
            "IDF1": overall["IDF1"],
            "FP": overall["FP"],
            "FN": overall["FN"],
            "IDs": overall["IDs"],
            "Precision": overall["Precision"],
            "Recall": overall["Recall"],
            "candidate_reduction": overall["candidate_reduction"],
        }
        results.append(row)
    selected_q = max(results, key=lambda r: objective_quality(r, stage33a_tune, stage36b_tune))
    selected_b = max(results, key=lambda r: objective_balanced(r, stage33a_tune, stage36b_tune))
    q_config = {k: selected_q[k] for k in GRID}
    b_config = {k: selected_b[k] for k in GRID}
    write_csv(stage / "calibration_grid_results.csv", results)
    (stage / "selected_quality_preserving_config.json").write_text(json.dumps({"config_id": selected_q["config_id"], "label": "quality_preserving_config", "config": q_config, "tune_metrics": selected_q}, indent=2), encoding="utf-8")
    (stage / "selected_balanced_config.json").write_text(json.dumps({"config_id": selected_b["config_id"], "label": "balanced_config", "config": b_config, "tune_metrics": selected_b}, indent=2), encoding="utf-8")
    report = [
        "# Calibration Grid Report",
        "",
        f"- Configs evaluated on tune split only: `{len(results)}`",
        f"- Selected quality-preserving config: `{selected_q['config_id']}`",
        f"- Selected balanced config: `{selected_b['config_id']}`",
        "- Full-fidelity components remain active in every config; this grid adjusts weights/protection/retention only.",
        "- Held-out metrics are not used for config selection.",
    ]
    (stage / "calibration_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {
        "calibration_run": True,
        "grid_count": len(results),
        "selected_quality_preserving_config": {"config_id": selected_q["config_id"], "config": q_config, "tune_metrics": selected_q},
        "selected_balanced_config": {"config_id": selected_b["config_id"], "config": b_config, "tune_metrics": selected_b},
    }
