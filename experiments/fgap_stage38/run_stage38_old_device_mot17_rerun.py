from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO_IMPORT_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_IMPORT_ROOT))

from experiments.fgap_stage38.cross_device_metric_comparison import compare
from experiments.fgap_stage38.old_device_runtime_check import run_runtime_check
from experiments.fgap_stage38.old_device_stage36b_rerun import rerun_stage36b
from experiments.fgap_stage38.old_device_stage37b_rerun import rerun_stage37b


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 38 old-device MOT17 full-fidelity rerun and comparison.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--mot_root", required=True)
    parser.add_argument("--npy_root", required=True)
    parser.add_argument("--stage33a_dir", required=True)
    parser.add_argument("--stage34a_dir", required=True)
    parser.add_argument("--check_runtime", action="store_true")
    parser.add_argument("--rerun_stage36b", action="store_true")
    parser.add_argument("--rerun_stage37b", action="store_true")
    parser.add_argument("--compare_new_device_reference", action="store_true")
    parser.add_argument("--strict_no_fabrication", action="store_true")
    parser.add_argument("--strict_no_new_llm_api", action="store_true")
    parser.add_argument("--strict_no_component_cut", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stage33a_dir = (repo_root / args.stage33a_dir).resolve()
    stage34a_dir = (repo_root / args.stage34a_dir).resolve()
    mot_root = Path(args.mot_root).resolve()
    npy_root = Path(args.npy_root).resolve()

    blockers: List[str] = []
    runtime: Dict[str, object] = {}
    if args.check_runtime:
        runtime = run_runtime_check(repo_root, mot_root, npy_root, stage33a_dir, stage34a_dir, output_dir / "stage38a_runtime_check")
        blockers.extend(f"missing_runtime:{item}" for item in runtime.get("missing_runtime", []))
        blockers.extend(f"missing_artifact:{item}" for item in runtime.get("missing_artifacts", []))

    stage36b = {"success": False, "metrics": {}, "blockers": ["STAGE36B_NOT_RUN"]}
    if args.rerun_stage36b and not runtime.get("missing_runtime") and not runtime.get("missing_artifacts"):
        stage36b = rerun_stage36b(repo_root, stage34a_dir, runtime, output_dir / "stage38b_stage36b_rerun")
    elif args.rerun_stage36b:
        stage36b = {"success": False, "metrics": {}, "blockers": ["STAGE36B_BLOCKED_RUNTIME_OR_ARTIFACT_CHECK_FAILED"]}
    blockers.extend(str(b) for b in stage36b.get("blockers", []))

    stage37b = {"success": False, "metrics": {}, "blockers": ["STAGE37B_NOT_RUN"]}
    if args.rerun_stage37b and not runtime.get("missing_runtime") and not runtime.get("missing_artifacts"):
        stage37b = rerun_stage37b(repo_root, stage36b, output_dir / "stage38c_stage37b_rerun")
    elif args.rerun_stage37b:
        stage37b = {"success": False, "metrics": {}, "blockers": ["STAGE37B_BLOCKED_RUNTIME_OR_ARTIFACT_CHECK_FAILED"]}
    blockers.extend(str(b) for b in stage37b.get("blockers", []))

    comparison = {"status": "NOT_RUN", "migration_caused_quality_drop": None, "method_tradeoff_confirmed": False}
    if args.compare_new_device_reference:
        comparison = compare(runtime.get("stage34a_dashboard", {}), stage36b, stage37b, output_dir / "stage38d_cross_device_comparison")

    protected = protected_diff_status(repo_root)
    dashboard = {
        "protected_source_diff": protected,
        "old_device_runtime_ready": bool(runtime.get("runtime_ready", False)),
        "stage36b_rerun_success": bool(stage36b.get("success", False)),
        "stage37b_rerun_success": bool(stage37b.get("success", False)),
        "old_device_stage36b_metrics": stage36b.get("metrics", {}),
        "old_device_stage37b_metrics": stage37b.get("metrics", {}),
        "cross_device_comparison_status": comparison.get("status"),
        "migration_caused_quality_drop": comparison.get("migration_caused_quality_drop"),
        "method_tradeoff_confirmed": comparison.get("method_tradeoff_confirmed"),
        "blockers": sorted(set(b for b in blockers if b)),
        "recommended_next_action": recommended_next_action(blockers),
    }
    (output_dir / "stage38_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    write_report(output_dir / "stage38_report.md", dashboard)


def protected_diff_status(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "diff", "--", "GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"],
        cwd=str(repo_root),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        return f"UNKNOWN: {proc.stderr.strip()}"
    return "CLEAN" if not proc.stdout.strip() else "DIRTY"


def recommended_next_action(blockers: List[str]) -> str:
    if any("RETAINED_ASSOCIATION_EMITTER_MISSING" in blocker for blocker in blockers):
        return "Copy or recreate the Stage36B retained-association emitter/calibration code on the old device, then rerun Stage38."
    if blockers:
        return "Resolve runtime/artifact blockers before using old-device rerun for migration diagnosis."
    return "Use Stage38 comparison to decide whether degradation is a method trade-off or migration artifact."


def write_report(path: Path, dashboard: Dict[str, object]) -> None:
    lines = [
        "# Stage 38 Old-Device MOT17 Full-Fidelity Rerun",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- Old-device runtime ready: `{dashboard['old_device_runtime_ready']}`",
        f"- Stage36B rerun success: `{dashboard['stage36b_rerun_success']}`",
        f"- Stage37B rerun success: `{dashboard['stage37b_rerun_success']}`",
        f"- Cross-device comparison status: `{dashboard['cross_device_comparison_status']}`",
        f"- Migration caused quality drop: `{dashboard['migration_caused_quality_drop']}`",
        f"- Method trade-off confirmed: `{dashboard['method_tradeoff_confirmed']}`",
        f"- Blockers: `{', '.join(dashboard['blockers']) if dashboard['blockers'] else 'none'}`",
        f"- Recommended next action: `{dashboard['recommended_next_action']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

