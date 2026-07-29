from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List


STAGE33A_ALL200 = {
    "MOTA": 0.7333430548852284,
    "IDF1": 0.7786159089044318,
    "IDs": 14.0,
    "candidate_reduction": 0.33008025653508455,
}

STAGE36B_ALL200 = {
    "MOTA": 0.7253153373766115,
    "IDF1": 0.7811231172656364,
    "IDs": 50.0,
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


def classify_trend(stage33a: Dict[str, object], full: Dict[str, object], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not stage33a or not full:
        rows = [{"status": "BLOCKED", "reason": "MISSING_LIGHTWEIGHT_METRICS"}]
        write_csv(output_dir / "lightweight_trend_classification.csv", rows)
        (output_dir / "lightweight_trend_report.md").write_text("# Lightweight Trend\n\n- Status: `BLOCKED`\n", encoding="utf-8")
        return {"migrated_data_usable": False, "method_tradeoff_likely": False, "need_200_frame_rerun": False, "status": "BLOCKED"}
    stage33a_mota = f(stage33a.get("MOTA"))
    stage33a_ids = f(stage33a.get("IDs"))
    stage33a_red = f(stage33a.get("candidate_reduction"))
    full_mota = f(full.get("MOTA"))
    full_ids = f(full.get("IDs"))
    full_red = f(full.get("candidate_reduction"))
    reduction_stronger = full_red > stage33a_red
    quality_cost = full_mota < stage33a_mota or full_ids > stage33a_ids
    tradeoff = bool(reduction_stronger and quality_cost)
    need_200 = bool(not tradeoff and reduction_stronger)
    status = "FULL_FIDELITY_TRADEOFF_VISIBLE" if tradeoff else "FULL_FIDELITY_TRADEOFF_NOT_VISIBLE_IN_LIGHTWEIGHT_SPLIT"
    rows = [
        {
            "classification": status,
            "migrated_data_usable": True,
            "method_tradeoff_likely": tradeoff,
            "need_200_frame_rerun": need_200,
            "stage33a_lightweight_MOTA": stage33a_mota,
            "stage33a_lightweight_IDs": stage33a_ids,
            "stage33a_lightweight_candidate_reduction": stage33a_red,
            "full_lightweight_MOTA": full_mota,
            "full_lightweight_IDs": full_ids,
            "full_lightweight_candidate_reduction": full_red,
            "stage36b_all200_reference_MOTA": STAGE36B_ALL200["MOTA"],
            "stage36b_all200_reference_IDs": STAGE36B_ALL200["IDs"],
        }
    ]
    write_csv(output_dir / "lightweight_trend_classification.csv", rows)
    report = [
        "# Stage 38C Lightweight Trend",
        "",
        f"- Classification: `{status}`",
        f"- Migrated data usable: `{True}`",
        f"- Method trade-off likely: `{tradeoff}`",
        f"- Need 200-frame fixed rerun: `{need_200}`",
        "- This is a smoke result only, not final MOT17 performance.",
    ]
    (output_dir / "lightweight_trend_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"migrated_data_usable": True, "method_tradeoff_likely": tradeoff, "need_200_frame_rerun": need_200, "status": status}


def f(value: object) -> float:
    try:
        if value in ("", None):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0

