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

from experiments.fgap_stage13b.scannet_baseline_recovery import (
    classify_scannet,
    inventory_scannet_assets,
    missing_scannet_assets,
    scannet_inventory_markdown,
)
from experiments.fgap_stage13b.scannet_fapmatcher_integration_next import scannet_plan, scannet_plan_markdown
from experiments.fgap_stage13b.threedmatch_baseline_recovery import (
    classify_3dmatch,
    inventory_3dmatch_assets,
    missing_3dmatch_assets,
    threedmatch_inventory_markdown,
)
from experiments.fgap_stage13b.threedmatch_fapmatcher_integration_next import threedmatch_plan, threedmatch_plan_markdown


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_csv(path: str, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    ensure_dir(os.path.dirname(path))
    fields, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or ["empty"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def protected_diff(repo_root: str) -> str:
    r = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=repo_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return r.stdout.strip()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", default=".")
    p.add_argument("--scannet_roots", nargs="*", default=["external/SuperGluePretrainedNetwork", "data", "datasets", "D:/coding/C", "."])
    p.add_argument("--threedmatch_roots", nargs="*", default=["D:/coding/C/3dmatch_registration", ".", "data", "datasets"])
    p.add_argument("--stage_outputs", default="outputs")
    p.add_argument("--stage11d_dir", default="outputs/fgap_stage11d_anchor_preserving_sg")
    p.add_argument("--stage12_dir", default="outputs/fgap_stage12_reproduction_first")
    p.add_argument("--skip_mot17", action="store_true")
    p.add_argument("--no_large_downloads_without_approval", action="store_true")
    p.add_argument("--output_dir", default="outputs/fgap_stage13b_scannet_3dmatch_recovery")
    return p.parse_args()


def main():
    args = parse_args()
    args.repo_root = os.path.abspath(args.repo_root)
    ensure_dir(args.output_dir)
    diff = protected_diff(args.repo_root)
    protected_status = "DIRTY" if diff else "CLEAN"
    write_text(os.path.join(args.output_dir, "protected_source_diff_stage13b.txt"), diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    if diff:
        raise SystemExit("Protected source diff is non-empty; stopping.")

    scannet_dir = os.path.join(args.output_dir, "scannet_baseline_recovery")
    scannet_roots = [os.path.abspath(r) if r == "." else r for r in args.scannet_roots]
    scannet_assets = inventory_scannet_assets(scannet_roots)
    scannet_status = classify_scannet(scannet_assets)
    write_json(os.path.join(scannet_dir, "scannet_asset_inventory.json"), {"roots": scannet_roots, "classification": scannet_status, "assets": scannet_assets})
    write_text(os.path.join(scannet_dir, "scannet_asset_inventory.md"), scannet_inventory_markdown(scannet_assets, scannet_status))
    write_csv(os.path.join(scannet_dir, "scannet_missing_assets.csv"), missing_scannet_assets(scannet_status))
    write_text(
        os.path.join(scannet_dir, "scannet_recovery_status.md"),
        "\n".join(
            [
                "# ScanNet Recovery Status",
                "",
                f"- status: {scannet_status['status']}",
                f"- original assets found: {scannet_status['original_assets_found']}",
                f"- checkpoint found: {scannet_status['checkpoint_found']}",
                f"- eval found: {scannet_status['eval_found']}",
                f"- minimal smoke run: {scannet_status['minimal_smoke_run']}",
                f"- smoke reason: {scannet_status['smoke_reason']}",
                "",
            ]
        ),
    )
    sp = scannet_plan(scannet_status)
    sp_dir = os.path.join(args.output_dir, "scannet_fapmatcher_plan")
    write_json(os.path.join(sp_dir, "scannet_next_integration_plan.json"), sp)
    write_text(os.path.join(sp_dir, "scannet_next_integration_plan.md"), scannet_plan_markdown(sp))

    td_dir = os.path.join(args.output_dir, "threedmatch_baseline_recovery")
    threedmatch_roots = [os.path.abspath(r) if r == "." else r for r in args.threedmatch_roots]
    td_assets = inventory_3dmatch_assets(threedmatch_roots)
    td_status = classify_3dmatch(td_assets)
    write_json(os.path.join(td_dir, "threedmatch_asset_inventory.json"), {"roots": threedmatch_roots, "classification": td_status, "assets": td_assets})
    write_text(os.path.join(td_dir, "threedmatch_asset_inventory.md"), threedmatch_inventory_markdown(td_assets, td_status))
    write_csv(os.path.join(td_dir, "threedmatch_missing_assets.csv"), missing_3dmatch_assets(td_status))
    write_text(
        os.path.join(td_dir, "threedmatch_recovery_status.md"),
        "\n".join(
            [
                "# 3DMatch Recovery Status",
                "",
                f"- status: {td_status['status']}",
                f"- original assets found: {td_status['original_assets_found']}",
                f"- checkpoint found: {td_status['checkpoint_found']}",
                f"- official eval found: {td_status['official_eval_found']}",
                f"- overlap labels found: {td_status['overlap_labels_found']}",
                f"- minimal smoke run: {td_status['minimal_smoke_run']}",
                f"- smoke reason: {td_status['smoke_reason']}",
                "",
            ]
        ),
    )
    tp = threedmatch_plan(td_status)
    tp_dir = os.path.join(args.output_dir, "threedmatch_fapmatcher_plan")
    write_json(os.path.join(tp_dir, "threedmatch_next_integration_plan.json"), tp)
    write_text(os.path.join(tp_dir, "threedmatch_next_integration_plan.md"), threedmatch_plan_markdown(tp))

    dashboard = {
        "protected_source_diff": protected_status,
        "mot_skipped_by_user_request": bool(args.skip_mot17),
        "scannet_baseline_status": scannet_status["status"],
        "scannet_original_assets_found": scannet_status["original_assets_found"],
        "scannet_checkpoint_found": scannet_status["checkpoint_found"],
        "scannet_minimal_smoke_run": scannet_status["minimal_smoke_run"],
        "scannet_next_action": sp["next_action"],
        "threedmatch_baseline_status": td_status["status"],
        "threedmatch_original_assets_found": td_status["original_assets_found"],
        "threedmatch_checkpoint_found": td_status["checkpoint_found"],
        "threedmatch_official_eval_found": td_status["official_eval_found"],
        "threedmatch_minimal_smoke_run": td_status["minimal_smoke_run"],
        "threedmatch_next_action": tp["next_action"],
        "can_make_scannet_original_reproduction_claim": bool(scannet_status["status"] == "ORIGINAL_SCANNET_BASELINE_AVAILABLE" and scannet_status["minimal_smoke_run"]),
        "can_make_3dmatch_original_reproduction_claim": bool(td_status["status"] == "ORIGINAL_3DMATCH_BASELINE_AVAILABLE" and td_status["minimal_smoke_run"]),
        "strongest_scannet_path": sp["route"],
        "strongest_3dmatch_path": tp["route"],
        "user_approval_needed": sorted(set([sp["user_approval_needed"], tp["user_approval_needed"]])),
    }
    write_json(os.path.join(args.output_dir, "stage13b_dashboard.json"), dashboard)
    report = ["# Stage 13B ScanNet / 3DMatch Recovery Report", ""]
    for key, value in dashboard.items():
        report.append(f"- {key}: {value}")
    write_text(os.path.join(args.output_dir, "stage13b_report.md"), "\n".join(report) + "\n")
    print("STAGE13B_STATUS: COMPLETE")
    print(f"protected source diff: {protected_status}")
    print(f"MOT17 skipped: {bool(args.skip_mot17)}")
    print(f"ScanNet status: {scannet_status['status']}")
    print(f"3DMatch status: {td_status['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
