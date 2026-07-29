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

from experiments.fgap_stage38c.lightweight_cross_device_comparison import classify_trend
from experiments.fgap_stage38c.lightweight_mot17_full_fidelity_smoke import (
    build_lightweight_split,
    run_baseline_stage33a,
    run_stage36b_fixed_smoke,
)
from experiments.fgap_stage38c.migrated_data_sanity import run_data_sanity


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--mot_root", required=True)
    parser.add_argument("--npy_root", required=True)
    parser.add_argument("--stage33a_dir", required=True)
    parser.add_argument("--stage34a_dir", required=True)
    parser.add_argument("--stage36b_dir", required=True)
    parser.add_argument("--check_migrated_data", action="store_true")
    parser.add_argument("--build_lightweight_split", action="store_true")
    parser.add_argument("--run_baseline_stage33a_sanity", action="store_true")
    parser.add_argument("--run_stage36b_fixed_smoke", action="store_true")
    parser.add_argument("--classify_lightweight_trend", action="store_true")
    parser.add_argument("--frames_per_sequence", type=int, default=20)
    parser.add_argument("--strict_no_fabrication", action="store_true")
    parser.add_argument("--strict_no_new_llm_api", action="store_true")
    parser.add_argument("--strict_no_tuning", action="store_true")
    parser.add_argument("--strict_no_full_dataset", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    mot_root = Path(args.mot_root).resolve()
    npy_root = Path(args.npy_root).resolve()
    stage33a_dir = (repo_root / args.stage33a_dir).resolve()
    stage34a_dir = (repo_root / args.stage34a_dir).resolve()
    blockers: List[str] = []

    if args.strict_no_full_dataset and int(args.frames_per_sequence) >= 50:
        raise RuntimeError("strict_no_full_dataset forbids frames_per_sequence >= 50")

    data = {"passed": False, "missing": []}
    if args.check_migrated_data:
        data = run_data_sanity(mot_root, npy_root, stage33a_dir, stage34a_dir, output_dir / "stage38c_a_data_sanity")
        if not data["passed"]:
            blockers.append("BLOCKED_MIGRATED_DATA_MISSING")

    split = {}
    if args.build_lightweight_split:
        split = build_lightweight_split(args.frames_per_sequence, output_dir / "stage38c_b_lightweight_split")

    sanity = {"passed": False, "baseline": {}, "stage33a": {}, "blockers": []}
    if args.run_baseline_stage33a_sanity and data.get("passed", False):
        sanity = run_baseline_stage33a(repo_root, mot_root, npy_root, args.frames_per_sequence, output_dir / "stage38c_c_baseline_stage33a_sanity")
        blockers.extend(sanity.get("blockers", []))
    elif args.run_baseline_stage33a_sanity:
        blockers.append("BASELINE_STAGE33A_SKIPPED_DATA_SANITY_FAILED")

    smoke = {"success": False, "metrics": {}, "candidate_reduction": "", "blockers": []}
    if args.run_stage36b_fixed_smoke and sanity.get("passed", False):
        smoke = run_stage36b_fixed_smoke(repo_root, npy_root, stage33a_dir, stage34a_dir, args.frames_per_sequence, output_dir / "stage38c_d_full_fidelity_smoke")
        blockers.extend(smoke.get("blockers", []))
    elif args.run_stage36b_fixed_smoke:
        blockers.append("STAGE36B_FIXED_SMOKE_SKIPPED_BASELINE_SANITY_FAILED")

    trend = {"migrated_data_usable": False, "method_tradeoff_likely": False, "need_200_frame_rerun": False, "status": "NOT_RUN"}
    if args.classify_lightweight_trend:
        trend = classify_trend(sanity.get("stage33a", {}), smoke.get("metrics", {}), output_dir / "stage38c_e_trend_classification")

    protected = protected_status(repo_root)
    dashboard: Dict[str, object] = {
        "protected_source_diff": protected,
        "data_sanity_passed": bool(data.get("passed")),
        "lightweight_split_frame_count": split.get("total_frames", int(args.frames_per_sequence) * 4),
        "baseline_stage33a_sanity_passed": bool(sanity.get("passed")),
        "full_fidelity_smoke_success": bool(smoke.get("success")),
        "lightweight_baseline_metrics": sanity.get("baseline", {}),
        "lightweight_stage33a_metrics": sanity.get("stage33a", {}),
        "lightweight_full_fidelity_metrics": smoke.get("metrics", {}),
        "candidate_reduction": smoke.get("candidate_reduction", ""),
        "migrated_data_usable": bool(trend.get("migrated_data_usable")),
        "method_tradeoff_likely": bool(trend.get("method_tradeoff_likely")),
        "need_200_frame_rerun": bool(trend.get("need_200_frame_rerun")),
        "blockers": sorted(set(str(b) for b in blockers if b)),
        "recommended_next_action": recommended_next_action(trend, blockers),
    }
    (output_dir / "stage38c_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    write_report(output_dir / "stage38c_report.md", dashboard)
    return 0


def protected_status(repo_root: Path) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo_root), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        return "UNKNOWN"
    return "CLEAN" if not proc.stdout.strip() else "DIRTY"


def recommended_next_action(trend: Dict[str, object], blockers: List[str]) -> str:
    if blockers:
        return "Fix migrated-data or lightweight evaluator blockers before drawing MOT conclusions."
    if trend.get("migrated_data_usable") and trend.get("method_tradeoff_likely"):
        return "Do not rerun the full calibration grid; proceed to ScanNet locked rerun or MOT HOTA feasibility."
    if trend.get("migrated_data_usable"):
        return "Run only the 200-frame fixed Stage36B rerun before drawing conclusions; do not run the 10,368-config grid."
    return "Fix data migration first."


def write_report(path: Path, dashboard: Dict[str, object]) -> None:
    lines = [
        "# Stage 38C Lightweight MOT17 Smoke",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- Data sanity passed: `{dashboard['data_sanity_passed']}`",
        f"- Lightweight split frames: `{dashboard['lightweight_split_frame_count']}`",
        f"- Baseline/Stage33A sanity passed: `{dashboard['baseline_stage33a_sanity_passed']}`",
        f"- Full-fidelity smoke success: `{dashboard['full_fidelity_smoke_success']}`",
        f"- Candidate reduction: `{dashboard['candidate_reduction']}`",
        f"- Migrated data usable: `{dashboard['migrated_data_usable']}`",
        f"- Method trade-off likely: `{dashboard['method_tradeoff_likely']}`",
        f"- Need 200-frame fixed rerun: `{dashboard['need_200_frame_rerun']}`",
        f"- Blockers: `{', '.join(dashboard['blockers']) if dashboard['blockers'] else 'none'}`",
        f"- Recommended next action: `{dashboard['recommended_next_action']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

