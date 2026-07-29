from __future__ import annotations

from pathlib import Path
from typing import Dict

from experiments.fgap_stage30.final_experiment_ledger import write_csv


def rerun_scannet_if_available(output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "task": "ScanNet",
            "status": "SCANNET_RERUN_NOT_AVAILABLE",
            "status_label": "SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE",
            "reason": "Stage 31 reproducibility package does not include a concrete final ScanNet locked rerun command.",
            "official_or_original_gmatcher": False,
        }
    ]
    write_csv(output_dir / "scannet_rerun_summary.csv", rows)
    (output_dir / "scannet_rerun_report.md").write_text(
        "# ScanNet Locked Rerun\n\n- Status: `SCANNET_RERUN_NOT_AVAILABLE`\n- Label preserved: `SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE`\n- No metrics fabricated.\n",
        encoding="utf-8",
    )
    return rows[0]

