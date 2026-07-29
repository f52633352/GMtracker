from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.fgap_stage42b_patch.fix_official_metric_parser import (
    parse_eval_lgr_aggregate,
    parse_test_py_summary,
    write_json,
    write_metric_outputs,
)
from experiments.fgap_stage42b_patch.inspect_geotransformer_npz_schema import inspect_schema


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def protected_diff_status(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "diff", "--", *PROTECTED],
            cwd=str(repo_root),
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except Exception as exc:
        return f"UNKNOWN_GIT_DIFF_FAILED:{exc!r}"
    if proc.returncode != 0:
        return f"UNKNOWN_GIT_DIFF_RETURNED_{proc.returncode}:{proc.stderr.strip()}"
    return "CLEAN" if not proc.stdout.strip() else "DIRTY"


def _write_readiness_report(output_dir: Path, dashboard: Mapping[str, object]) -> None:
    lines = [
        "# Stage42C Readiness Report",
        "",
        f"- protected source diff status: `{dashboard.get('protected_source_diff_status')}`",
        f"- baseline route status: `{dashboard.get('baseline_route_status')}`",
        f"- old parser issue detected: `{dashboard.get('old_parser_issue_detected')}`",
        f"- fixed aggregate metrics available: `{dashboard.get('fixed_aggregate_metrics_available')}`",
        f"- test summary preserved: `{dashboard.get('test_summary_preserved')}`",
        f"- npz files found: `{dashboard.get('npz_files_found')}`",
        f"- schema inspected: `{dashboard.get('schema_inspected')}`",
        f"- key mapping verified: `{dashboard.get('key_mapping_verified')}`",
        f"- Stage42C ready: `{dashboard.get('stage42c_ready')}`",
        "",
        "## Candidate Correspondence Keys",
        "",
    ]
    candidates = dashboard.get("candidate_correspondence_keys") or {}
    if isinstance(candidates, Mapping):
        for name, values in candidates.items():
            lines.append(f"- {name}: `{values}`")
    lines.extend(["", "## Blockers", ""])
    blockers = dashboard.get("blockers") or []
    if blockers:
        for blocker in blockers:
            lines.append(f"- {blocker}")
    else:
        lines.append("- none")
    lines.extend(["", "## Recommended Next Action", "", str(dashboard.get("recommended_next_action"))])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage42c_readiness_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_previous_metric_collection(stage42b_dir: Path) -> Dict[str, object]:
    path = stage42b_dir / "metric_collection" / "geotransformer_metric_collection.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _detect_old_parser_issue(previous: Mapping[str, object], aggregate: Mapping[str, object]) -> bool:
    old_metrics = previous.get("metrics") if isinstance(previous, Mapping) else None
    new_metrics = aggregate.get("metrics") if isinstance(aggregate, Mapping) else None
    if not isinstance(old_metrics, Mapping) or not isinstance(new_metrics, Mapping):
        return False
    return any(
        key in old_metrics and key in new_metrics and float(old_metrics[key]) != float(new_metrics[key])
        for key in ["PIR", "IR", "RR"]
    )


def build_dashboard(
    repo_root: Path,
    stage42b_dir: Path,
    aggregate: Mapping[str, object],
    test_summary: Mapping[str, object],
    schema: Mapping[str, object],
    write_stage42c_readiness: bool,
) -> Dict[str, object]:
    blockers: List[str] = []
    fixed_available = aggregate.get("status") == "EVAL_LGR_AGGREGATE_PARSED"
    test_preserved = test_summary.get("status") == "TEST_PY_FINAL_CRIT_SUMMARY_PARSED"
    schema_inspected = schema.get("status") == "NPZ_SCHEMA_INSPECTED"
    key_mapping_verified = bool(schema.get("key_mapping_verified"))
    npz_files_found = int(schema.get("npz_files_found") or 0)

    if not fixed_available:
        blockers.append("BLOCKED_OFFICIAL_EVAL_LGR_AGGREGATE_NOT_PARSED")
    if not test_preserved:
        blockers.append("BLOCKED_TEST_PY_FINAL_SUMMARY_NOT_PRESERVED")
    if npz_files_found == 0:
        blockers.append("BLOCKED_NO_OFFICIAL_GEOTRANSFORMER_NPZ_FILES_FOUND")
    if not schema_inspected:
        blockers.append("BLOCKED_NPZ_SCHEMA_NOT_INSPECTED")
    if not key_mapping_verified:
        blockers.append("BLOCKED_STAGE42C_KEY_MAPPING_UNVERIFIED")

    previous = _load_previous_metric_collection(stage42b_dir)
    old_parser_issue = _detect_old_parser_issue(previous, aggregate)
    dashboard = {
        "protected_source_diff_status": protected_diff_status(repo_root),
        "baseline_route_status": "RESTORED_WITH_EVAL_LGR_AGGREGATE" if fixed_available else "UNKNOWN_OR_BLOCKED",
        "old_parser_issue_detected": old_parser_issue,
        "fixed_aggregate_metrics_available": fixed_available,
        "test_summary_preserved": test_preserved,
        "npz_files_found": npz_files_found,
        "schema_inspected": schema_inspected,
        "candidate_correspondence_keys": schema.get("candidate_correspondence_keys", {}),
        "key_mapping_verified": "yes" if key_mapping_verified else "no",
        "stage42c_ready": "yes" if fixed_available and schema_inspected and key_mapping_verified else "no",
        "blockers": blockers,
        "recommended_next_action": (
            "Proceed to Stage42C adapter implementation with a small no-metric dry run."
            if fixed_available and schema_inspected and key_mapping_verified
            else "Verify official NPZ key mapping against GeoTransformer output schema before computing FAPMatcher official metrics."
        ),
        "source_paths": {
            "stage42b_dir": str(stage42b_dir),
            "eval_lgr_log": str(
                stage42b_dir
                / "official_geotransformer_baseline"
                / "raw_logs"
                / "geotransformer_eval_lgr.log"
            ),
            "test_log": str(
                stage42b_dir / "official_geotransformer_baseline" / "raw_logs" / "geotransformer_test.log"
            ),
        },
        "readiness_report_requested": write_stage42c_readiness,
    }
    return dashboard


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--stage42b_dir", required=True)
    parser.add_argument("--geotransformer_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--fix_metric_parser", action="store_true")
    parser.add_argument("--parse_test_summary", action="store_true")
    parser.add_argument("--inspect_npz_schema", action="store_true")
    parser.add_argument("--write_stage42c_readiness", action="store_true")
    parser.add_argument("--strict_no_fabrication", action="store_true")
    parser.add_argument("--strict_eval_lgr_aggregate_only", action="store_true")
    parser.add_argument("--strict_no_cpu_smoke_as_official", action="store_true")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    stage42b_dir = Path(args.stage42b_dir).resolve()
    geotransformer_root = Path(args.geotransformer_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_log = stage42b_dir / "official_geotransformer_baseline" / "raw_logs" / "geotransformer_eval_lgr.log"
    test_log = stage42b_dir / "official_geotransformer_baseline" / "raw_logs" / "geotransformer_test.log"

    aggregate = parse_eval_lgr_aggregate(eval_log) if args.fix_metric_parser else {"status": "NOT_REQUESTED", "metrics": {}}
    test_summary = (
        parse_test_py_summary(test_log)
        if args.parse_test_summary
        else {"status": "NOT_REQUESTED", "source_kind": "test_py_pair_generation_summary", "metrics": {}}
    )
    if args.fix_metric_parser or args.parse_test_summary:
        write_metric_outputs(output_dir, aggregate, test_summary)

    schema = (
        inspect_schema(geotransformer_root, output_dir)
        if args.inspect_npz_schema
        else {"status": "NOT_REQUESTED", "npz_files_found": 0, "candidate_correspondence_keys": {}}
    )

    dashboard = build_dashboard(repo_root, stage42b_dir, aggregate, test_summary, schema, args.write_stage42c_readiness)
    write_json(output_dir / "stage42b_patch_dashboard.json", dashboard)
    if args.write_stage42c_readiness:
        _write_readiness_report(output_dir, dashboard)

    print(json.dumps(dashboard, indent=2, sort_keys=True))
    return 0 if not dashboard["blockers"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
