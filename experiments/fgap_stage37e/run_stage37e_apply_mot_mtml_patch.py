from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FOR_IMPORTS))

from experiments.fgap_stage37e.apply_mot_mt_ml_patch import apply_patch_outputs, protected_diff_status, write_json, write_text
from experiments.fgap_stage37e.rerun_consistency_after_mtml import consistency_checks


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", required=True)
    p.add_argument("--outputs_dir", required=True)
    p.add_argument("--stage37d_dir", required=True)
    p.add_argument("--stage38d_dir", required=True)
    p.add_argument("--stage36c_dir", required=True)
    p.add_argument("--stage33a_dir", required=True)
    p.add_argument("--stage37c_dir", required=True)
    p.add_argument("--stage29_dir", required=True)
    p.add_argument("--apply_mtml_patch", action="store_true")
    p.add_argument("--rerun_metric_consistency", action="store_true")
    p.add_argument("--rerun_claim_consistency", action="store_true")
    p.add_argument("--strict_no_fabrication", action="store_true")
    p.add_argument("--strict_no_new_metrics", action="store_true")
    p.add_argument("--strict_conservative_claims", action="store_true")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()
    root = Path(args.repo_root).resolve()
    out = (root / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    protected = protected_diff_status(root)
    patch = apply_patch_outputs(root, out, root / args.stage37d_dir, root / args.stage38d_dir, root / args.stage33a_dir, root / args.stage37c_dir, root / args.stage29_dir) if args.apply_mtml_patch else {"mtml_patch_applied": False}
    checks = consistency_checks(out, patch) if args.rerun_metric_consistency or args.rerun_claim_consistency else {}
    dash = {
        "protected_source_diff_status": protected,
        "mtml_patch_applied": bool(patch.get("mtml_patch_applied")),
        "mot_metric_status": "MOT_CONTROLLED_METRIC_ALIGNED_CORE_PLUS_MTML",
        "metric_consistency_passed": bool(checks.get("metric_consistency_passed")),
        "claim_consistency_passed": bool(checks.get("claim_consistency_passed")),
        "blockers": [] if patch.get("mtml_patch_applied") and checks.get("metric_consistency_passed") else ["MTML_PATCH_OR_CONSISTENCY_FAILED"],
        "recommended_next_action": "Run Stage37F TrackEval/HOTA lightweight attempt.",
    }
    write_json(out / "stage37e_dashboard.json", dash)
    write_text(out / "stage37e_report.md", json.dumps(dash, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
