from __future__ import annotations

from pathlib import Path
from typing import Dict

from experiments.fgap_stage30.final_experiment_ledger import write_csv


def rerun_mot_if_available(output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "task": "MOT17",
            "status": "MOT_RERUN_NOT_AVAILABLE",
            "status_label": "MOT17_CONTROLLED_SUBSET",
            "reason": "Stage 31 reproducibility package does not include a concrete final MOT controlled-subset rerun command.",
            "official_benchmark": False,
        }
    ]
    write_csv(output_dir / "mot_rerun_summary.csv", rows)
    (output_dir / "mot_rerun_report.md").write_text(
        "# MOT Locked Rerun\n\n- Status: `MOT_RERUN_NOT_AVAILABLE`\n- Label preserved: `MOT17_CONTROLLED_SUBSET`\n- No metrics fabricated.\n",
        encoding="utf-8",
    )
    return rows[0]

