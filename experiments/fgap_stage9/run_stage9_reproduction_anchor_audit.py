import argparse
import csv
import json
import os
import subprocess
import sys
from typing import Dict, Iterable, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage9.baseline_reproduction_check import baseline_reproduction_check, check_markdown
from experiments.fgap_stage9.current_result_classifier import classification_markdown, classify_existing_results
from experiments.fgap_stage9.original_experiment_inventory import build_inventory, inventory_markdown
from experiments.fgap_stage9.reproduction_gap_analysis import (
    dashboard_from,
    recommended_next_path_markdown,
    scannet_gap_markdown,
)


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_json(path: str, obj: Dict[str, object]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or ["empty"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def protected_diff(repo_root: str) -> str:
    result = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=repo_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return result.stdout.strip()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", default=".")
    p.add_argument("--superglue_root", default="external/SuperGluePretrainedNetwork")
    p.add_argument("--mot_root", default="")
    p.add_argument("--scannet_roots", nargs="*", default=[])
    p.add_argument("--threedmatch_roots", nargs="*", default=[])
    p.add_argument("--stage_outputs", default="outputs")
    p.add_argument("--output_dir", default="outputs/fgap_stage9_reproduction_anchor_audit")
    return p.parse_args()


def final_report(dashboard: Dict[str, object], inv: Dict[str, object], check: Dict[str, object]) -> str:
    lines = ["# Stage 9 Reproduction Anchor Audit Report", ""]
    lines.append("## Dashboard")
    for key, value in dashboard.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Dataset Conclusions")
    lines.append(f"- MOT17: {check['MOT17']['reproduction_status']} ({check['MOT17']['reason']})")
    lines.append(f"- ScanNet: {check['ScanNet']['reproduction_status']} ({check['ScanNet']['reason']})")
    lines.append(f"- 3DMatch: {check['3DMatch']['reproduction_status']} ({check['3DMatch']['reason']})")
    lines.append("")
    lines.append("## Claim Safety")
    lines.append("- Original experiment reproduced: false")
    lines.append("- ScanNet improvement over original: false")
    lines.append("- Full ScanNet benchmark: false")
    lines.append("- Full 3DMatch benchmark: false")
    lines.append("")
    lines.append("## Recommendation")
    lines.append(str(dashboard["recommended_next_action"]))
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    repo_root = os.path.abspath(args.repo_root)
    ensure_dir(args.output_dir)

    diff = protected_diff(repo_root)
    write_text(os.path.join(args.output_dir, "protected_source_diff_stage9.txt"), diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    protected_status = "DIRTY" if diff else "CLEAN"

    inventory = build_inventory(args)
    write_json(os.path.join(args.output_dir, "original_experiment_inventory.json"), inventory)
    write_text(os.path.join(args.output_dir, "original_experiment_inventory.md"), inventory_markdown(inventory))

    classifications = classify_existing_results()
    write_csv(os.path.join(args.output_dir, "current_result_classification.csv"), classifications)
    write_text(os.path.join(args.output_dir, "current_result_classification.md"), classification_markdown(classifications))

    check = baseline_reproduction_check(inventory)
    write_json(os.path.join(args.output_dir, "baseline_reproduction_check.json"), check)
    write_text(os.path.join(args.output_dir, "baseline_reproduction_check.md"), check_markdown(check))

    write_text(os.path.join(args.output_dir, "scannet_gap_analysis.md"), scannet_gap_markdown())
    write_text(os.path.join(args.output_dir, "recommended_next_path.md"), recommended_next_path_markdown())

    dashboard = dashboard_from(check)
    dashboard["protected_source_diff"] = protected_status
    if protected_status != "CLEAN":
        dashboard["can_claim_original_experiment_reproduced"] = False
        dashboard["recommended_next_action"] = "Stop: protected source diff is non-empty."
    write_json(os.path.join(args.output_dir, "stage9_reproduction_dashboard.json"), dashboard)
    write_text(os.path.join(args.output_dir, "stage9_reproduction_report.md"), final_report(dashboard, inventory, check))

    print("STAGE9_REPRODUCTION_AUDIT_STATUS: COMPLETE")
    print(f"protected source diff: {protected_status}")
    print(f"MOT17 reproduction: {dashboard['mot_reproduction_status']}")
    print(f"ScanNet reproduction: {dashboard['scannet_reproduction_status']}")
    print(f"3DMatch reproduction: {dashboard['threedmatch_reproduction_status']}")
    print(f"can_claim_original_experiment_reproduced: {dashboard['can_claim_original_experiment_reproduced']}")
    print(f"can_claim_scannet_improvement_over_original: {dashboard['can_claim_scannet_improvement_over_original']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
