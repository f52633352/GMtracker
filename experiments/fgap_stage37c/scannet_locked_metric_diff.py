from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage37c.scannet_locked_artifact_discovery import write_csv, write_text


def _diff_row(method: str, metric: str, source, rerun, tolerance: float) -> Dict[str, object]:
    if source is None or rerun is None:
        status = "FAIL_MISSING"
        abs_diff = ""
        rel_diff = ""
    else:
        source_f = float(source)
        rerun_f = float(rerun)
        abs_diff_f = abs(source_f - rerun_f)
        abs_diff = abs_diff_f
        rel_diff = abs_diff_f / max(abs(source_f), 1e-12)
        status = "PASS" if abs_diff_f <= tolerance else "FAIL"
    return {
        "method": method,
        "metric": metric,
        "source_value": source,
        "rerun_value": rerun,
        "absolute_difference": abs_diff,
        "relative_difference": rel_diff,
        "tolerance": tolerance,
        "status": status,
    }


def compare_against_final_ledger(output_dir: Path, locked: Dict[str, object], eval_result: Dict[str, object], tolerance: float = 1e-4) -> Dict[str, object]:
    stage_dir = output_dir / "stage37c_d_metric_diff"
    if not eval_result.get("success"):
        blockers = list(eval_result.get("blockers", [])) or ["BLOCKED_SCANNET_LOCKED_RERUN_NOT_SUCCESSFUL"]
        write_csv(stage_dir / "scannet_locked_metric_diff.csv", [])
        write_text(stage_dir / "metric_diff_report.md", "Metric diff not run: " + ", ".join(blockers) + "\n")
        return {"metric_diff_passed": False, "rows": [], "blockers": blockers}

    expected = locked["expected_metrics"]
    baseline = eval_result["baseline_summary"]
    fap = eval_result["fap_summary"]
    rows: List[Dict[str, object]] = []
    for metric in ["AUC@5", "AUC@10", "AUC@20", "P", "MS"]:
        rows.append(_diff_row("LoFTR corrected baseline heldout6", metric, expected["loftr_baseline"].get(metric), baseline.get(metric), tolerance))
    for metric in ["AUC@5", "AUC@10", "AUC@20", "P", "MS", "Cand.Red.LoFTRGraph", "Cand.Red.Full"]:
        rows.append(_diff_row("FAPMatcher-LoFTR heldout6", metric, expected["fapmatcher_loftr"].get(metric), fap.get(metric), tolerance))
    rows.append(_diff_row("split", "heldout_pair_count", expected.get("eval_pair_count"), eval_result.get("eval_pair_count"), 0.0))

    passed = all(r["status"] == "PASS" for r in rows)
    blockers = [] if passed else ["BLOCKED_SCANNET_LOCKED_RERUN_MISMATCH"]
    write_csv(stage_dir / "scannet_locked_metric_diff.csv", rows)
    write_text(
        stage_dir / "metric_diff_report.md",
        "# ScanNet Locked Metric Diff\n\n"
        f"- metric diff passed: {passed}\n"
        f"- tolerance: {tolerance}\n"
        f"- blockers: {', '.join(blockers) if blockers else 'none'}\n",
    )
    return {"metric_diff_passed": passed, "rows": rows, "blockers": blockers}

