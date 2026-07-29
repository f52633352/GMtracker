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

from experiments.fgap_stage38d.full200_metric_compare import PREVIOUS_STAGE36B_REF, STAGE33A_REF, compare_full200
from experiments.fgap_stage38d.full200_stage36b_fixed_rerun import rerun_fixed_full200, validate_full200_split


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--mot_root", required=True)
    parser.add_argument("--npy_root", required=True)
    parser.add_argument("--stage33a_dir", required=True)
    parser.add_argument("--stage34a_dir", required=True)
    parser.add_argument("--stage38c_dir", required=True)
    parser.add_argument("--validate_full200_split", action="store_true")
    parser.add_argument("--rerun_stage36b_fixed_full200", action="store_true")
    parser.add_argument("--compare_references", action="store_true")
    parser.add_argument("--strict_no_fabrication", action="store_true")
    parser.add_argument("--strict_no_new_llm_api", action="store_true")
    parser.add_argument("--strict_no_tuning", action="store_true")
    parser.add_argument("--strict_no_stage37b_grid", action="store_true")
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
    stage38c_dir = (repo_root / args.stage38c_dir).resolve()
    blockers: List[str] = []

    validation = {"passed": False, "missing": []}
    if args.validate_full200_split:
        validation = validate_full200_split(mot_root, npy_root, stage33a_dir, stage34a_dir, stage38c_dir, output_dir / "stage38d_a_split_validation")
        if not validation["passed"]:
            blockers.append("BLOCKED_FULL200_SPLIT_VALIDATION_FAILED")
            blockers.extend(str(item) for item in validation.get("missing", []))

    rerun = {"success": False, "metrics": {}, "candidate_reduction": "", "blockers": []}
    if args.rerun_stage36b_fixed_full200 and validation.get("passed", False):
        rerun = rerun_fixed_full200(repo_root, npy_root, stage33a_dir, stage34a_dir, output_dir / "stage38d_b_full200_rerun")
        blockers.extend(str(b) for b in rerun.get("blockers", []))
    elif args.rerun_stage36b_fixed_full200:
        blockers.append("STAGE36B_FULL200_SKIPPED_SPLIT_VALIDATION_FAILED")

    comparison = {
        "classification": "NOT_RUN",
        "migration_caused_quality_drop": None,
        "full_fidelity_tradeoff_confirmed_on_200": False,
        "need_stage37b_grid_rerun": False,
    }
    if args.compare_references:
        comparison = compare_full200(rerun.get("metrics", {}), output_dir / "stage38d_c_comparison")

    protected = protected_status(repo_root)
    dashboard: Dict[str, object] = {
        "protected_source_diff": protected,
        "split_validated": bool(validation.get("passed")),
        "full200_rerun_success": bool(rerun.get("success")),
        "stage38d_metrics": rerun.get("metrics", {}),
        "stage33a_reference_metrics": STAGE33A_REF,
        "previous_stage36b_reference_metrics": PREVIOUS_STAGE36B_REF,
        "candidate_reduction": rerun.get("candidate_reduction", ""),
        "comparison_classification": comparison.get("classification"),
        "migration_caused_quality_drop": comparison.get("migration_caused_quality_drop"),
        "full_fidelity_tradeoff_confirmed_on_200": comparison.get("full_fidelity_tradeoff_confirmed_on_200"),
        "need_stage37b_grid_rerun": comparison.get("need_stage37b_grid_rerun"),
        "blockers": sorted(set(str(b) for b in blockers if b)),
        "recommended_next_action": recommended_next_action(comparison, blockers),
    }
    (output_dir / "stage38d_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    write_report(output_dir / "stage38d_report.md", dashboard)
    return 0


def protected_status(repo_root: Path) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo_root), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        return "UNKNOWN"
    return "CLEAN" if not proc.stdout.strip() else "DIRTY"


def recommended_next_action(comparison: Dict[str, object], blockers: List[str]) -> str:
    if blockers:
        return "Resolve full-200 rerun blockers before drawing conclusions."
    if comparison.get("full_fidelity_tradeoff_confirmed_on_200"):
        return "Do not rerun Stage37B grid; keep Stage33A as practical MOT row and full-fidelity as caveated method-chain evidence."
    if comparison.get("migration_caused_quality_drop"):
        return "Use Stage38D as corrected full-200 result and rerun final consistency locks."
    return "Inspect retained association generation and artifacts before drawing conclusions."


def write_report(path: Path, dashboard: Dict[str, object]) -> None:
    lines = [
        "# Stage 38D Full-200 Fixed Stage36B Rerun",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- Split validated: `{dashboard['split_validated']}`",
        f"- Full-200 rerun success: `{dashboard['full200_rerun_success']}`",
        f"- Candidate reduction: `{dashboard['candidate_reduction']}`",
        f"- Classification: `{dashboard['comparison_classification']}`",
        f"- Migration caused quality drop: `{dashboard['migration_caused_quality_drop']}`",
        f"- Full-fidelity trade-off confirmed on 200: `{dashboard['full_fidelity_tradeoff_confirmed_on_200']}`",
        f"- Need Stage37B grid rerun: `{dashboard['need_stage37b_grid_rerun']}`",
        f"- Blockers: `{', '.join(dashboard['blockers']) if dashboard['blockers'] else 'none'}`",
        f"- Recommended next action: `{dashboard['recommended_next_action']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

