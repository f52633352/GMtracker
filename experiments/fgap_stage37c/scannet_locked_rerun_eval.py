from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict

REPO_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FOR_IMPORTS))

from experiments.fgap_stage19.scannet_metric_aligned_eval import run_scannet_metric_aligned
from experiments.fgap_stage37c.scannet_locked_artifact_discovery import write_csv, write_text


def run_locked_scannet_eval(repo_root: Path, output_dir: Path, locked: Dict[str, object]) -> Dict[str, object]:
    stage_dir = output_dir / "stage37c_c_locked_eval"
    if locked.get("blockers"):
        write_text(stage_dir / "locked_eval_report.md", "Blocked before rerun: " + ", ".join(locked["blockers"]) + "\n")
        return {"attempted": False, "success": False, "blockers": locked["blockers"]}

    paths = locked["paths"]
    args = SimpleNamespace(
        loftr_root=paths["loftr_root"],
        loftr_checkpoint=paths["loftr_checkpoint"],
        scannet_image_root=paths["scannet_image_root"],
        scannet_pair_list=paths["scannet_pair_list"],
        scannet_valid_pairs_dir=paths["scannet_valid_pairs_dir"],
        scannet_metric_convention=paths["scannet_metric_convention"],
        stage16_dir=paths["stage16_dir"],
    )

    old_cwd = Path.cwd()
    os.chdir(repo_root)
    try:
        result = run_scannet_metric_aligned(args, str(stage_dir))
    finally:
        os.chdir(old_cwd)

    baseline = result["baseline_summary"]
    fap = result["fap_summary"]
    write_csv(stage_dir / "scannet_locked_pair_metrics.csv", [*result["eval_baseline_rows"], *result["fap_rows"]])
    write_csv(stage_dir / "scannet_locked_summary.csv", [baseline, fap])
    write_csv(stage_dir / "scannet_valid_pair_split.csv", [
        *[{"pair_id": pid, "split": "tune"} for pid in result["tune_pairs"]],
        *[{"pair_id": pid, "split": "heldout_eval"} for pid in result["eval_pairs"]],
    ])
    write_csv(stage_dir / "same_retained_baseline_summary.csv", [result["confidence_summary"], result["random_summary"]])
    write_csv(stage_dir / "candidate_graph_stats.csv", result["candidate_stats"])
    write_csv(stage_dir / "node_sensitivity.csv", result["node_rows"])
    write_csv(stage_dir / "edge_sensitivity.csv", result["edge_rows"])
    write_text(
        stage_dir / "locked_eval_report.md",
        "# ScanNet Locked Rerun\n\n"
        "- status: SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE\n"
        "- tuning: none\n"
        "- original GMatcher reproduction: false\n"
        f"- held-out pairs: {len(result['eval_pairs'])}\n"
        f"- LoFTR baseline: {baseline}\n"
        f"- FAPMatcher-LoFTR: {fap}\n",
    )
    return {
        "attempted": True,
        "success": True,
        "blockers": [],
        "baseline_summary": baseline,
        "fap_summary": fap,
        "eval_pair_count": len(result["eval_pairs"]),
        "selected_config": result["selected_config"],
    }

