from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List


STAGE33A_REF = {
    "MOTA": 0.7333430548852284,
    "IDF1": 0.7786159089044318,
    "FP": 0.0,
    "FN": 707.0,
    "IDs": 14.0,
    "Precision": 1.0,
    "Recall": 0.7387319108726289,
    "candidate_reduction": 0.33008025653508455,
}

PREVIOUS_STAGE36B_REF = {
    "MOTA": 0.7253153373766115,
    "IDF1": 0.7811231172656364,
    "FP": 0.0,
    "FN": 707.0,
    "IDs": 50.0,
    "Precision": 1.0,
    "Recall": 0.7387319108726289,
    "candidate_reduction": 0.4979337026290337,
}


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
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


def compare_full200(stage38d_metrics: Dict[str, object], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not stage38d_metrics:
        write_csv(output_dir / "full200_comparison.csv", [{"classification": "BLOCKED", "reason": "MISSING_STAGE38D_METRICS"}])
        (output_dir / "full200_comparison_report.md").write_text("# Full-200 Comparison\n\n- Classification: `BLOCKED`\n", encoding="utf-8")
        return {
            "classification": "BLOCKED",
            "migration_caused_quality_drop": None,
            "full_fidelity_tradeoff_confirmed_on_200": False,
            "need_stage37b_grid_rerun": False,
        }
    rows: List[Dict[str, object]] = []
    for metric, ref in STAGE33A_REF.items():
        value = f(stage38d_metrics.get(metric))
        rows.append({"reference": "Stage33A", "metric": metric, "reference_value": ref, "stage38d_value": value, "delta": value - float(ref)})
    for metric, ref in PREVIOUS_STAGE36B_REF.items():
        value = f(stage38d_metrics.get(metric))
        rows.append({"reference": "PreviousStage36B", "metric": metric, "reference_value": ref, "stage38d_value": value, "delta": value - float(ref)})
    write_csv(output_dir / "full200_comparison.csv", rows)
    matches_previous = all(abs(f(stage38d_metrics.get(k)) - v) <= 1e-9 for k, v in PREVIOUS_STAGE36B_REF.items())
    recovers_quality = (
        f(stage38d_metrics.get("MOTA")) >= STAGE33A_REF["MOTA"] - 0.001
        and f(stage38d_metrics.get("IDs")) <= STAGE33A_REF["IDs"] + 2
    )
    if matches_previous:
        classification = "FULL200_REPRODUCES_STAGE36B_QUALITY_COST"
        migration = False
        tradeoff = True
        need_grid = False
    elif recovers_quality:
        classification = "FULL200_RECOVERS_QUALITY_ON_OLD_DEVICE"
        migration = True
        tradeoff = False
        need_grid = False
    else:
        classification = "FULL200_DIFFERS_FROM_BOTH_REFERENCES"
        migration = None
        tradeoff = False
        need_grid = False
    report = [
        "# Stage 38D Full-200 Comparison",
        "",
        f"- Classification: `{classification}`",
        f"- Migration caused quality drop: `{migration}`",
        f"- Full-fidelity trade-off confirmed on 200 frames: `{tradeoff}`",
        f"- Need Stage37B grid rerun: `{need_grid}`",
    ]
    (output_dir / "full200_comparison_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {
        "classification": classification,
        "migration_caused_quality_drop": migration,
        "full_fidelity_tradeoff_confirmed_on_200": tradeoff,
        "need_stage37b_grid_rerun": need_grid,
    }


def f(value: object) -> float:
    try:
        if value in ("", None):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0

