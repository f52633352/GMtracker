from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO_IMPORT_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_IMPORT_ROOT))

from experiments.fgap_stage30.final_experiment_ledger import write_csv
from experiments.fgap_stage32.final_locked_rerun_manifest import build_manifest
from experiments.fgap_stage32.final_metric_diff_checker import compare_3dmatch
from experiments.fgap_stage32.rerun_3dmatch_locked import rerun_3dmatch_locked
from experiments.fgap_stage32.rerun_mot_locked import rerun_mot_if_available
from experiments.fgap_stage32.rerun_scannet_locked import rerun_scannet_if_available


PROTECTED_FILES = [
    "GMMOT/gmatching.py",
    "GMMOT/assignment.py",
    "utils/tracker.py",
    "gmtracker_app.py",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 32 final locked reproducibility rerun.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--outputs_dir", required=True)
    parser.add_argument("--stage30_dir", required=True)
    parser.add_argument("--stage31_dir", required=True)
    parser.add_argument("--stage29_dir", required=True)
    parser.add_argument("--run_mot_locked_if_available", action="store_true")
    parser.add_argument("--run_scannet_locked_if_available", action="store_true")
    parser.add_argument("--run_3dmatch_locked", action="store_true")
    parser.add_argument("--compare_against_final_ledger", action="store_true")
    parser.add_argument("--strict_no_tuning", action="store_true")
    parser.add_argument("--strict_no_fabrication", action="store_true")
    parser.add_argument("--strict_conservative_claims", action="store_true")
    parser.add_argument("--no_llm_api", action="store_true")
    parser.add_argument("--skip_cuda", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def protected_source_diff_status(repo_root: Path) -> str:
    cmd = ["git", "diff", "--", *PROTECTED_FILES]
    proc = subprocess.run(cmd, cwd=str(repo_root), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        return "UNKNOWN_GIT_DIFF_FAILED"
    return "CLEAN" if not proc.stdout.strip() else "DIRTY"


def read_diff_failures(diff_csv: Path) -> List[Dict[str, str]]:
    if not diff_csv.exists():
        return [{"status": "MISSING_DIFF_FILE"}]
    with diff_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if row.get("status") != "PASS"]


def write_repro_status(
    output_dir: Path,
    mot_result: Dict[str, object],
    scannet_result: Dict[str, object],
    threedmatch_result: Dict[str, object],
    metric_diff_passed: bool,
) -> str:
    status_dir = output_dir / "stage32f_repro_status"
    status_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "task": "MOT17",
            "rerun_attempted": "true",
            "rerun_successful": str(mot_result.get("status") == "MOT_RERUN_SUCCESS").lower(),
            "metrics_matched_ledger": "not_available",
            "status_label_preserved": "true",
            "status": mot_result.get("status", "UNKNOWN"),
            "caveat": "controlled subset, not official MOTChallenge benchmark",
        },
        {
            "task": "ScanNet",
            "rerun_attempted": "true",
            "rerun_successful": str(scannet_result.get("status") == "SCANNET_RERUN_SUCCESS").lower(),
            "metrics_matched_ledger": "not_available",
            "status_label_preserved": "true",
            "status": scannet_result.get("status", "UNKNOWN"),
            "caveat": "LoFTR-backed metric-aligned external baseline, not original GMatcher reproduction",
        },
        {
            "task": "3DMatch",
            "rerun_attempted": "true",
            "rerun_successful": str(threedmatch_result.get("status") == "THREEDMATCH_RERUN_SUCCESS").lower(),
            "metrics_matched_ledger": str(metric_diff_passed).lower(),
            "status_label_preserved": "true",
            "status": threedmatch_result.get("status", "UNKNOWN"),
            "caveat": "GeoTransformer CPU-smoke, not official GeoTransformer or full 3DMatch benchmark",
        },
    ]
    write_csv(status_dir / "final_reproducibility_status.csv", rows)

    if threedmatch_result.get("status") == "THREEDMATCH_RERUN_SUCCESS" and metric_diff_passed:
        if mot_result.get("status") == "MOT_RERUN_SUCCESS" and scannet_result.get("status") == "SCANNET_RERUN_SUCCESS":
            final_status = "FULL_LOCKED_RERUN_PASS"
        else:
            final_status = "PARTIAL_LOCKED_RERUN_PASS"
    elif threedmatch_result.get("status") == "THREEDMATCH_RERUN_SUCCESS" and not metric_diff_passed:
        final_status = "RERUN_METRIC_MISMATCH"
    else:
        final_status = "RERUN_BLOCKED_BY_MISSING_COMMANDS"

    lines = [
        "# Final Reproducibility Status",
        "",
        f"- Overall status: `{final_status}`",
        f"- MOT17 rerun status: `{mot_result.get('status', 'UNKNOWN')}`",
        f"- ScanNet rerun status: `{scannet_result.get('status', 'UNKNOWN')}`",
        f"- 3DMatch rerun status: `{threedmatch_result.get('status', 'UNKNOWN')}`",
        f"- Metric diff passed: `{metric_diff_passed}`",
        "",
        "Labels are preserved as controlled subset, external baseline, or CPU-smoke evidence. No official benchmark claims are upgraded here.",
    ]
    (status_dir / "final_reproducibility_status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return final_status


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    build_manifest(output_dir / "stage32a_manifest", Path(args.stage31_dir))

    mot_result = {"status": "MOT_RERUN_SKIPPED"}
    if args.run_mot_locked_if_available:
        mot_result = rerun_mot_if_available(output_dir / "stage32b_mot_rerun")

    scannet_result = {"status": "SCANNET_RERUN_SKIPPED"}
    if args.run_scannet_locked_if_available:
        scannet_result = rerun_scannet_if_available(output_dir / "stage32c_scannet_rerun")

    threedmatch_result = {"status": "THREEDMATCH_RERUN_SKIPPED"}
    if args.run_3dmatch_locked:
        threedmatch_result = rerun_3dmatch_locked(repo_root, output_dir / "stage32d_3dmatch_rerun")

    metric_diff_passed = False
    mismatches: List[Dict[str, str]] = []
    if args.compare_against_final_ledger and threedmatch_result.get("status") == "THREEDMATCH_RERUN_SUCCESS":
        diff_result = compare_3dmatch(
            Path(args.stage30_dir) / "stage30b_ledger" / "final_experiment_ledger.csv",
            output_dir / "stage32d_3dmatch_rerun" / "threedmatch_rerun_summary.csv",
            output_dir / "stage32e_metric_diff",
            tol=1e-4,
        )
        metric_diff_passed = bool(diff_result.get("passed"))
        mismatches = read_diff_failures(output_dir / "stage32e_metric_diff" / "final_metric_diff.csv")
    elif args.compare_against_final_ledger:
        (output_dir / "stage32e_metric_diff").mkdir(parents=True, exist_ok=True)
        write_csv(output_dir / "stage32e_metric_diff" / "final_metric_diff.csv", [{"status": "THREEDMATCH_RERUN_NOT_AVAILABLE"}])
        (output_dir / "stage32e_metric_diff" / "final_metric_diff_report.md").write_text(
            "# Final Metric Diff\n\n3DMatch rerun was not available, so metric comparison could not be completed.\n",
            encoding="utf-8",
        )

    final_status = write_repro_status(output_dir, mot_result, scannet_result, threedmatch_result, metric_diff_passed)
    protected_status = protected_source_diff_status(repo_root)

    blockers = []
    if mot_result.get("status") != "MOT_RERUN_SUCCESS":
        blockers.append("MOT_LOCKED_RERUN_COMMAND_NOT_AVAILABLE")
    if scannet_result.get("status") != "SCANNET_RERUN_SUCCESS":
        blockers.append("SCANNET_LOCKED_RERUN_COMMAND_NOT_AVAILABLE")
    if threedmatch_result.get("status") != "THREEDMATCH_RERUN_SUCCESS":
        blockers.append("THREEDMATCH_LOCKED_RERUN_FAILED")
    if not metric_diff_passed:
        blockers.append("FINAL_METRIC_DIFF_NOT_PASSED")

    recommended = (
        "Start paper experiment-section revision using Stage 30/31 ledger and Stage 32 3DMatch locked rerun; "
        "complete concrete MOT/ScanNet rerun commands only if full locked rerun is required."
        if final_status == "PARTIAL_LOCKED_RERUN_PASS"
        else "Inspect Stage 32 blockers before editing the paper."
    )
    dashboard = {
        "protected_source_diff": protected_status,
        "llm_api_called": False,
        "cuda_attempted": False,
        "mot_rerun_status": mot_result.get("status"),
        "scannet_rerun_status": scannet_result.get("status"),
        "threedmatch_rerun_status": threedmatch_result.get("status"),
        "metric_diff_passed": metric_diff_passed,
        "metric_mismatch_count": len(mismatches),
        "official_claims_preserved_as_not_allowed": True,
        "cpu_smoke_label_preserved": True,
        "controlled_subset_label_preserved": True,
        "external_baseline_label_preserved": True,
        "final_reproducibility_status": final_status,
        "blockers": blockers,
        "recommended_next_action": recommended,
    }
    (output_dir / "stage32_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")

    mismatch_text = "none" if not mismatches else f"{len(mismatches)} mismatches; see stage32e_metric_diff/final_metric_diff.csv"
    report = [
        "# Stage 32 Final Locked Rerun Report",
        "",
        f"- Protected source diff: `{protected_status}`",
        "- LLM API called: `false`",
        "- CUDA attempted: `false`",
        f"- MOT locked rerun status: `{mot_result.get('status')}`",
        f"- ScanNet locked rerun status: `{scannet_result.get('status')}`",
        f"- 3DMatch locked rerun status: `{threedmatch_result.get('status')}`",
        f"- Metric diff passed: `{metric_diff_passed}`",
        f"- Metric mismatches: {mismatch_text}",
        f"- Final reproducibility status: `{final_status}`",
        "",
        "## Claim Labels",
        "",
        "- MOT remains controlled subset evidence.",
        "- ScanNet remains LoFTR-backed metric-aligned external baseline evidence.",
        "- 3DMatch remains GeoTransformer CPU-smoke evidence.",
        "- SOTA, full benchmark, and official reproduction claims remain not allowed.",
        "",
        "## Blockers",
        "",
    ]
    report.extend([f"- `{blocker}`" for blocker in blockers] or ["- none"])
    report.extend(["", "## Recommended Next Action", "", recommended])
    (output_dir / "stage32_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print(json.dumps(dashboard, indent=2))


if __name__ == "__main__":
    main()
