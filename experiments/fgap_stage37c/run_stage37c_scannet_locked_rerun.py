from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FOR_IMPORTS))

from experiments.fgap_stage37c.scannet_locked_artifact_discovery import (
    discover_scannet_artifacts,
    protected_diff_status,
    write_json,
    write_text,
)
from experiments.fgap_stage37c.scannet_locked_metric_diff import compare_against_final_ledger
from experiments.fgap_stage37c.scannet_locked_rerun_eval import run_locked_scannet_eval
from experiments.fgap_stage37c.scannet_locked_rerun_reconstructor import reconstruct_locked_config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--outputs_dir", required=True)
    parser.add_argument("--discover_artifacts", action="store_true")
    parser.add_argument("--reconstruct_locked_command", action="store_true")
    parser.add_argument("--run_locked_eval_if_ready", action="store_true")
    parser.add_argument("--compare_against_final_ledger", action="store_true")
    parser.add_argument("--strict_no_fabrication", action="store_true")
    parser.add_argument("--strict_no_tuning", action="store_true")
    parser.add_argument("--strict_external_baseline_label", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    outputs_dir = (repo_root / args.outputs_dir).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    protected = protected_diff_status(repo_root)
    discovery = discover_scannet_artifacts(repo_root, outputs_dir, output_dir) if args.discover_artifacts else {
        "missing": [{"blocker": "BLOCKED_DISCOVERY_NOT_REQUESTED"}],
        "artifact_discovery_passed": False,
        "dashboard": {},
        "selected": {},
    }
    locked = reconstruct_locked_config(repo_root, output_dir, discovery) if args.reconstruct_locked_command else {
        "locked_config_recovered": False,
        "blockers": ["BLOCKED_RECONSTRUCTION_NOT_REQUESTED"],
        "expected_metrics": {},
        "paths": {},
    }
    eval_result = run_locked_scannet_eval(repo_root, output_dir, locked) if args.run_locked_eval_if_ready else {
        "attempted": False,
        "success": False,
        "blockers": ["LOCKED_RERUN_NOT_REQUESTED"],
    }
    diff = compare_against_final_ledger(output_dir, locked, eval_result) if args.compare_against_final_ledger else {
        "metric_diff_passed": False,
        "blockers": ["METRIC_DIFF_NOT_REQUESTED"],
    }

    blockers = sorted(set(
        [m.get("blocker", "BLOCKED_SCANNET_ARTIFACT_MISSING") for m in discovery.get("missing", [])]
        + list(locked.get("blockers", []))
        + list(eval_result.get("blockers", []))
        + list(diff.get("blockers", []))
    ))
    if blockers == [""]:
        blockers = []

    fap = eval_result.get("fap_summary", {}) if eval_result.get("success") else {}
    baseline = eval_result.get("baseline_summary", {}) if eval_result.get("success") else {}
    status = "SCANNET_LOCKED_RERUN_CONFIRMED_EXTERNAL_BASELINE" if eval_result.get("success") and diff.get("metric_diff_passed") else "BLOCKED_OR_MISMATCHED"
    dashboard = {
        "protected_source_diff_status": protected,
        "artifact_discovery_passed": bool(discovery.get("artifact_discovery_passed")),
        "locked_config_recovered": bool(locked.get("locked_config_recovered")),
        "locked_rerun_attempted": bool(eval_result.get("attempted")),
        "locked_rerun_success": bool(eval_result.get("success")),
        "metric_diff_passed": bool(diff.get("metric_diff_passed")),
        "loftr_baseline_metrics": baseline,
        "fapmatcher_loftr_metrics": fap,
        "candidate_reduction_loftr_graph": fap.get("Cand.Red.LoFTRGraph"),
        "candidate_reduction_full_space": fap.get("Cand.Red.Full"),
        "scannet_status": status,
        "blockers": blockers,
        "recommended_next_action": (
            "Use the confirmed ScanNet locked rerun in the final consistency package."
            if status == "SCANNET_LOCKED_RERUN_CONFIRMED_EXTERNAL_BASELINE"
            else "Restore missing artifacts or inspect metric mismatches before final freeze."
        ),
        "strict_no_fabrication": bool(args.strict_no_fabrication),
        "strict_no_tuning": bool(args.strict_no_tuning),
        "strict_external_baseline_label": bool(args.strict_external_baseline_label),
    }
    write_json(output_dir / "stage37c_dashboard.json", dashboard)
    write_text(output_dir / "stage37c_report.md", json.dumps(dashboard, indent=2))
    return 0 if not blockers else 1


if __name__ == "__main__":
    raise SystemExit(main())

