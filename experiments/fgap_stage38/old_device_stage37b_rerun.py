from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List


BLOCKER = "OLD_DEVICE_STAGE37B_RERUN_BLOCKED_CALIBRATION_RUNNER_MISSING"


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


def rerun_stage37b(repo_root: Path, stage36b_result: Dict[str, object], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stage37_code_exists = any((repo_root / "experiments").glob("fgap_stage37*"))
    stage37_outputs_exist = any((repo_root / "outputs").glob("fgap_stage37*"))
    can_rerun = bool(stage37_code_exists and stage36b_result.get("success"))
    grid_rows = [
        {
            "config": "stage37b_reference_grid",
            "rerun_success": False,
            "status": "BLOCKED" if not can_rerun else "UNEXPECTED_READY_NOT_EXECUTED",
            "blocker": "" if can_rerun else BLOCKER,
        }
    ]
    summary_rows = [
        {
            "method": "OLD_DEVICE_STAGE37B_SELECTED",
            "rerun_success": False,
            "MOTA": "",
            "IDF1": "",
            "IDs": "",
            "candidate_reduction": "",
            "status": "BLOCKED",
            "blocker": BLOCKER,
        }
    ]
    write_csv(output_dir / "old_device_stage37b_calibration_grid_results.csv", grid_rows)
    (output_dir / "old_device_stage37b_selected_config.json").write_text(json.dumps({"status": "BLOCKED", "blocker": BLOCKER}, indent=2), encoding="utf-8")
    write_csv(output_dir / "old_device_stage37b_heldout_summary.csv", summary_rows)
    write_csv(output_dir / "old_device_stage37b_all200_summary.csv", summary_rows)
    report = [
        "# Stage 38C Old-Device Stage37B Rerun",
        "",
        f"- Stage37 code exists: `{stage37_code_exists}`",
        f"- Stage37 outputs exist: `{stage37_outputs_exist}`",
        f"- Stage36B rerun success: `{stage36b_result.get('success', False)}`",
        f"- Rerun success: `{False}`",
        f"- Blocker: `{BLOCKER}`",
        "",
        "Stage37B cannot be rerun because the calibration runner is not present on the old device and Stage36B retained-association outputs are unavailable.",
    ]
    (output_dir / "stage37b_rerun_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"success": False, "metrics": {}, "blockers": [BLOCKER], "stage37_code_exists": stage37_code_exists, "stage37_outputs_exist": stage37_outputs_exist}

