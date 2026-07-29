import argparse
import json
import os
import subprocess
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage14.baseline_smoke_planner import (
    readiness_rows,
    write_dependency_blockers,
    write_smoke_plans,
)
from experiments.fgap_stage14.external_asset_search import ensure_dir, write_csv, write_text
from experiments.fgap_stage14.scannet_asset_acquisition import acquire_scannet
from experiments.fgap_stage14.threedmatch_asset_acquisition import acquire_3dmatch


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def write_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def protected_diff(repo_root: str) -> str:
    r = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=repo_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return r.stdout.strip()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", default=".")
    p.add_argument("--scannet_roots", nargs="*", default=["external/SuperGluePretrainedNetwork", "data", "datasets", "D:/coding/C", "."])
    p.add_argument("--threedmatch_roots", nargs="*", default=["D:/coding/C/3dmatch_registration", ".", "data", "datasets"])
    p.add_argument("--stage13b_dir", default="outputs/fgap_stage13b_scannet_3dmatch_recovery")
    p.add_argument("--allow_code_clone", action="store_true")
    p.add_argument("--no_large_downloads_without_approval", action="store_true")
    p.add_argument("--max_checkpoint_size_gb_without_approval", type=float, default=1.0)
    p.add_argument("--output_dir", default="outputs/fgap_stage14_asset_acquisition")
    return p.parse_args()


def main():
    args = parse_args()
    args.repo_root = os.path.abspath(args.repo_root)
    ensure_dir(args.output_dir)
    diff = protected_diff(args.repo_root)
    protected_status = "DIRTY" if diff else "CLEAN"
    write_text(os.path.join(args.output_dir, "protected_source_diff_stage14.txt"), diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    if diff:
        raise SystemExit("Protected source diff is non-empty; stopping.")

    scannet_dir = os.path.join(args.output_dir, "stage14a_scannet_assets")
    scannet_report, scannet_candidates, scannet_cloned, _scan_missing = acquire_scannet(args, scannet_dir)

    td_dir = os.path.join(args.output_dir, "stage14b_3dmatch_assets")
    td_report, td_candidates, td_cloned, _td_missing = acquire_3dmatch(args, td_dir)

    readiness_dir = os.path.join(args.output_dir, "stage14c_smoke_readiness")
    scan_ready = readiness_rows(scannet_cloned, "ScanNet")
    td_ready = readiness_rows(td_cloned, "3DMatch")
    write_csv(os.path.join(readiness_dir, "scannet_smoke_readiness.csv"), scan_ready)
    write_csv(os.path.join(readiness_dir, "threedmatch_smoke_readiness.csv"), td_ready)
    write_dependency_blockers(os.path.join(readiness_dir, "dependency_blockers.md"), scannet_report, td_report)
    write_text(
        os.path.join(readiness_dir, "smoke_readiness_report.md"),
        "\n".join(
            [
                "# Smoke Readiness Report",
                "",
                f"- ScanNet cloned repos: {sum(1 for r in scannet_cloned if r['clone_status'] in {'cloned', 'already_present'})}",
                f"- 3DMatch cloned repos: {sum(1 for r in td_cloned if r['clone_status'] in {'cloned', 'already_present'})}",
                "- No full benchmark, training, or heavy install was run.",
                "",
            ]
        ),
    )

    plan_dir = os.path.join(args.output_dir, "stage14d_smoke_plan")
    scannet_cmd, threed_cmd, approval_file = write_smoke_plans(plan_dir, scannet_report, td_report)

    dashboard = {
        "protected_source_diff": protected_status,
        "scannet_assets_status": scannet_report["status"],
        "scannet_candidate_repo_count": len(scannet_candidates),
        "scannet_cloned_repo_count": sum(1 for r in scannet_cloned if r["clone_status"] in {"cloned", "already_present"}),
        "scannet_checkpoint_needed": scannet_report["checkpoint_needed"],
        "scannet_checkpoint_approval_needed": scannet_report["checkpoint_approval_needed"],
        "scannet_dataset_approval_needed": scannet_report["dataset_approval_needed"],
        "scannet_minimal_smoke_ready": scannet_report["minimal_smoke_ready"],
        "threedmatch_assets_status": td_report["status"],
        "threedmatch_candidate_repo_count": len(td_candidates),
        "threedmatch_cloned_repo_count": sum(1 for r in td_cloned if r["clone_status"] in {"cloned", "already_present"}),
        "threedmatch_checkpoint_needed": td_report["checkpoint_needed"],
        "threedmatch_checkpoint_approval_needed": td_report["checkpoint_approval_needed"],
        "threedmatch_dataset_approval_needed": td_report["dataset_approval_needed"],
        "threedmatch_minimal_smoke_ready": td_report["minimal_smoke_ready"],
        "next_recommended_stage": "Stage 14B minimal baseline smoke after user approves required checkpoints/data/dependencies.",
        "user_approval_needed": approval_file,
        "scannet_next_command": scannet_cmd,
        "threedmatch_next_command": threed_cmd,
    }
    write_json(os.path.join(args.output_dir, "stage14_dashboard.json"), dashboard)
    report = ["# Stage 14 Asset Acquisition Report", ""]
    for key, value in dashboard.items():
        report.append(f"- {key}: {value}")
    write_text(os.path.join(args.output_dir, "stage14_report.md"), "\n".join(report) + "\n")
    print("STAGE14_STATUS: COMPLETE")
    print(f"protected source diff: {protected_status}")
    print(f"ScanNet status: {dashboard['scannet_assets_status']}")
    print(f"3DMatch status: {dashboard['threedmatch_assets_status']}")
    print(f"user approval needed: {approval_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
