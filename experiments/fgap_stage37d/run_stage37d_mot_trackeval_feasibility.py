from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FOR_IMPORTS))

from experiments.fgap_stage37d.mot_hota_metric_runner import check_hota, write_install_plan
from experiments.fgap_stage37d.mot_mt_ml_computer import compute_mt_ml
from experiments.fgap_stage37d.motchallenge_format_converter import audit_output_format
from experiments.fgap_stage37d.trackeval_feasibility_audit import (
    discover_tools,
    protected_diff_status,
    read_csv,
    write_csv,
    write_json,
    write_text,
)


def _overall_rows(rows):
    return [r for r in rows if r.get("sequence") == "OVERALL"]


def _summary_metrics(path: Path):
    return _overall_rows(read_csv(path))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--mot_root", required=True)
    parser.add_argument("--stage33a_dir", required=True)
    parser.add_argument("--stage36b_dir", required=True)
    parser.add_argument("--stage38d_dir", required=True)
    parser.add_argument("--stage37b_dir", required=True)
    parser.add_argument("--discover_tools", action="store_true")
    parser.add_argument("--audit_output_format", action="store_true")
    parser.add_argument("--check_mt_ml", action="store_true")
    parser.add_argument("--check_hota", action="store_true")
    parser.add_argument("--write_install_plan_if_needed", action="store_true")
    parser.add_argument("--update_metric_status", action="store_true")
    parser.add_argument("--strict_no_fabrication", action="store_true")
    parser.add_argument("--strict_no_install", action="store_true")
    parser.add_argument("--strict_no_official_benchmark_claim", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stage33a_dir = (repo_root / args.stage33a_dir).resolve()
    stage38d_dir = (repo_root / args.stage38d_dir).resolve()

    protected = protected_diff_status(repo_root)
    tool_info = discover_tools(repo_root, output_dir) if args.discover_tools else {}
    format_info = audit_output_format(repo_root, output_dir, stage38d_dir) if args.audit_output_format else {"core_convertible": False, "paths": {}}
    mtml = compute_mt_ml(output_dir, format_info.get("paths", {}), bool(format_info.get("core_convertible"))) if args.check_mt_ml else {"computed": False, "metrics": []}
    hota = check_hota(output_dir, tool_info, format_info) if args.check_hota else {"computed": False, "rows": [], "reason": "NOT_REQUESTED"}
    install_plan = write_install_plan(output_dir, tool_info) if args.write_install_plan_if_needed else {"approval_needed": False}

    mtml_rows = mtml.get("metrics", [])
    baseline_ext = {}
    stage33a_ext = {}
    full_ext = {}
    for row in _overall_rows(mtml_rows):
        if row.get("method") == "baseline_full_gm_adapter":
            baseline_ext = row
        elif row.get("method") == "Stage33A_FGAP_adaptive_k_affinity_motion_union":
            stage33a_ext = row
        elif row.get("method") == "Stage36B_38D_full_fidelity":
            full_ext = row

    missing_reasons = {
        "HOTA": hota.get("reason", "TOOL_UNAVAILABLE"),
        "DetA": hota.get("reason", "TOOL_UNAVAILABLE"),
        "AssA": hota.get("reason", "TOOL_UNAVAILABLE"),
        "LocA": hota.get("reason", "TOOL_UNAVAILABLE"),
        "MT": "COMPUTED" if mtml.get("computed") else mtml.get("reason", "FORMAT_UNAVAILABLE"),
        "ML": "COMPUTED" if mtml.get("computed") else mtml.get("reason", "FORMAT_UNAVAILABLE"),
    }
    if hota.get("computed") and mtml.get("computed"):
        status = "MOT_CONTROLLED_METRIC_ALIGNED_EXTENDED"
    elif mtml.get("computed"):
        status = "MOT_CONTROLLED_METRIC_ALIGNED_CORE_PLUS_MTML"
    elif not hota.get("computed"):
        status = "MOT_CONTROLLED_METRIC_ALIGNED_CORE_WITH_HARD_BLOCKED_HOTA"
    else:
        status = "MOT_CONTROLLED_METRIC_ALIGNED_CORE_ONLY"

    stage_f = output_dir / "stage37d_f_metric_status"
    status_payload = {
        "mot_metric_alignment_status": status,
        "missing_metric_reasons": missing_reasons,
        "controlled_subset_only": True,
        "official_motchallenge_claim": False,
    }
    write_json(stage_f / "mot_metric_alignment_update.json", status_payload)
    write_text(
        stage_f / "mot_metric_alignment_update.md",
        "# MOT Metric Alignment Update\n\n"
        f"- status: {status}\n"
        f"- MT/ML computed: {mtml.get('computed')}\n"
        f"- HOTA computed: {hota.get('computed')}\n"
        f"- missing reasons: {json.dumps(missing_reasons, indent=2)}\n",
    )

    blockers = []
    if not hota.get("computed"):
        blockers.append("HOTA_DETA_ASSA_LOCA_" + str(hota.get("reason", "TOOL_UNAVAILABLE")))
    if not mtml.get("computed"):
        blockers.append("MT_ML_" + str(mtml.get("reason", "FORMAT_UNAVAILABLE")))

    baseline_core = _summary_metrics(stage33a_dir / "stage33a_c_metrics" / "mot17_metric_summary.csv")
    full_core = _summary_metrics(stage38d_dir / "stage38d_b_full200_rerun" / "full200_stage36b_summary.csv")
    dashboard = {
        "protected_source_diff_status": protected,
        "trackeval_found": bool(tool_info.get("trackeval_found")),
        "trackeval_importable": bool(tool_info.get("trackeval_importable")),
        "motchallenge_format_convertible": bool(format_info.get("core_convertible")),
        "mt_ml_computed": bool(mtml.get("computed")),
        "hota_computed": bool(hota.get("computed")),
        "baseline_extended_metrics": baseline_ext,
        "stage33a_extended_metrics": stage33a_ext,
        "full_fidelity_extended_metrics": full_ext,
        "baseline_core_metrics": baseline_core,
        "full_fidelity_core_metrics": full_core,
        "missing_metric_reasons": missing_reasons,
        "mot_metric_alignment_status": status,
        "blockers": blockers,
        "install_or_clone_approval_needed": bool(install_plan.get("approval_needed")),
        "recommended_next_action": (
            "Apply MOT metric extension patch and rerun consistency locks; keep HOTA/DetA/AssA/LocA missing with documented TrackEval blocker."
            if mtml.get("computed") and not hota.get("computed")
            else "Ask for TrackEval install/clone approval or keep missing metrics with documented reasons."
        ),
        "strict_no_fabrication": bool(args.strict_no_fabrication),
        "strict_no_install": bool(args.strict_no_install),
        "strict_no_official_benchmark_claim": bool(args.strict_no_official_benchmark_claim),
    }
    write_json(output_dir / "stage37d_dashboard.json", dashboard)
    write_text(output_dir / "stage37d_report.md", json.dumps(dashboard, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

