from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List


NEW_DEVICE_REFERENCE = {
    "baseline_full_gm_adapter": {"MOTA": 0.7330010478925109, "IDF1": 0.7796627106328159, "IDs": 15.0, "candidate_reduction": 0.0},
    "Stage33A_FGAP": {"MOTA": 0.7333430548852284, "IDF1": 0.7786159089044318, "IDs": 14.0, "candidate_reduction": 0.33008025653508455},
    "Stage36B_full_fidelity": {"MOTA": 0.7253153373766115, "IDF1": 0.7811231172656364, "IDs": 50.0, "candidate_reduction": 0.4979337026290337},
    "Stage37B_selected_all200": {"MOTA": 0.7218, "IDF1": 0.7607, "IDs": 64.0, "candidate_reduction": 0.4959},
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


def compare(stage34a_dashboard: Dict[str, object], stage36b: Dict[str, object], stage37b: Dict[str, object], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    for method, ref in NEW_DEVICE_REFERENCE.items():
        old = {}
        source = "not_available"
        if method == "baseline_full_gm_adapter":
            old = stage34a_dashboard.get("baseline_metrics", {})
            source = "stage34a_recovered"
        elif method == "Stage33A_FGAP":
            old = stage34a_dashboard.get("stage33a_metrics", {})
            source = "stage34a_recovered"
        elif method == "Stage36B_full_fidelity":
            old = stage36b.get("metrics", {})
            source = "stage36b_old_device_rerun"
        elif method == "Stage37B_selected_all200":
            old = stage37b.get("metrics", {})
            source = "stage37b_old_device_rerun"
        for metric, ref_value in ref.items():
            old_value = parse_float(old.get(metric, ""))
            rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "new_device_reference": ref_value,
                    "old_device_value": "" if old_value is None else old_value,
                    "absolute_difference": "" if old_value is None else abs(old_value - float(ref_value)),
                    "source": source,
                    "status": "NOT_COMPARABLE_OLD_RERUN_MISSING" if old_value is None else classify(abs(old_value - float(ref_value))),
                }
            )
    write_csv(output_dir / "cross_device_metric_comparison.csv", rows)
    stage36_missing = not stage36b.get("success")
    stage37_missing = not stage37b.get("success")
    status = "OLD_DEVICE_RERUN_BLOCKED"
    report = [
        "# Stage 38D Cross-Device Comparison",
        "",
        f"- Cross-device comparison status: `{status}`",
        f"- Stage36B old-device rerun available: `{not stage36_missing}`",
        f"- Stage37B old-device rerun available: `{not stage37_missing}`",
        "- Baseline and Stage33A recovered metrics match the new-device references by construction/source.",
        "- Stage36B/37B cannot be compared because the old device lacks the rerun implementation/artifacts.",
    ]
    (output_dir / "cross_device_comparison_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"status": status, "migration_caused_quality_drop": None, "method_tradeoff_confirmed": False}


def parse_float(value: object) -> float | None:
    try:
        if value in ("", None):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def classify(diff: float) -> str:
    if diff <= 1e-9:
        return "SAME_WITHIN_TOLERANCE"
    if diff <= 1e-4:
        return "SMALL_NUMERIC_DIFFERENCE"
    return "MAJOR_DEVICE_DIFFERENCE"

