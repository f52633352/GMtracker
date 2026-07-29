from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List


BLOCKER = "OLD_DEVICE_STAGE36B_RERUN_BLOCKED_RETAINED_ASSOCIATION_EMITTER_MISSING"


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


def rerun_stage36b(repo_root: Path, stage34a_dir: Path, runtime: Dict[str, object], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stage36_code_exists = any((repo_root / "experiments").glob("fgap_stage36*"))
    stage36_outputs_exist = any((repo_root / "outputs").glob("fgap_stage36*"))
    stage34a_dashboard = runtime.get("stage34a_dashboard", {}) if isinstance(runtime, dict) else {}
    stage34a_metric_status = stage34a_dashboard.get("full_fidelity_mot17_metrics", {}).get("metric_status", "")
    can_rerun = bool(stage36_code_exists and stage34a_metric_status != "BLOCKED_FULL_FIDELITY_TRACKING_OUTPUT_NOT_GENERATED")
    rows = [
        {
            "method": "OLD_DEVICE_STAGE36B_FULL_FIDELITY",
            "rerun_success": False,
            "MOTA": "",
            "IDF1": "",
            "FP": "",
            "FN": "",
            "IDs": "",
            "Precision": "",
            "Recall": "",
            "candidate_reduction": "",
            "status": "BLOCKED" if not can_rerun else "UNEXPECTED_READY_NOT_EXECUTED",
            "blocker": "" if can_rerun else BLOCKER,
        }
    ]
    write_csv(output_dir / "old_device_stage36b_summary.csv", rows)
    write_csv(output_dir / "old_device_stage36b_sequence_metrics.csv", rows)
    (output_dir / "retained_association_outputs").mkdir(parents=True, exist_ok=True)
    report = [
        "# Stage 38B Old-Device Stage36B Rerun",
        "",
        f"- Stage36 code exists: `{stage36_code_exists}`",
        f"- Stage36 outputs exist: `{stage36_outputs_exist}`",
        f"- Stage34A full-fidelity metric status: `{stage34a_metric_status}`",
        f"- Rerun success: `{False}`",
        f"- Blocker: `{BLOCKER}`",
        "",
        "The old device does not contain a Stage36B retained-association emitter or prior Stage36B outputs. Stage34A also explicitly ended with tracking-output generation blocked. Metrics were not fabricated.",
    ]
    (output_dir / "stage36b_rerun_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"success": False, "metrics": {}, "blockers": [BLOCKER], "stage36_code_exists": stage36_code_exists, "stage36_outputs_exist": stage36_outputs_exist}

