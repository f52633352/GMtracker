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

from experiments.fgap_stage10.fapmatcher_integration_plan import (
    integration_decision,
    integration_options_markdown,
    recommended_next_step,
)
from experiments.fgap_stage10.scannet_gmatcher_asset_resolver import asset_inventory_markdown, resolve_scannet_assets
from experiments.fgap_stage10.scannet_original_baseline_reproduction import baseline_report, run_available_scannet_baseline
from experiments.fgap_stage10.scannet_reproduction_runner import build_gap_rows, gap_report, read_stage8l_summary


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
    fields: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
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
    p.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    p.add_argument("--image_root", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_images")
    p.add_argument("--superglue_npz_dir", default="outputs/fgap_stage4c_scannet_mini/superglue_npz")
    p.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    p.add_argument("--stage8ij_dir", default="outputs/fgap_stage8ij_scannet_recovery")
    p.add_argument("--stage8l_dir", default="outputs/fgap_stage8l_scannet_adapter_recovery")
    p.add_argument("--stage9_dir", default="outputs/fgap_stage9_reproduction_anchor_audit")
    p.add_argument("--output_dir", default="outputs/fgap_stage10_original_baseline_reproduction")
    return p.parse_args()


def final_report(dashboard: Dict[str, object]) -> str:
    lines = ["# Stage 10 Original Baseline Reproduction Report", ""]
    for key, value in dashboard.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Conclusion")
    if dashboard["scannet_original_baseline_reproduced"]:
        lines.append("The original ScanNet baseline is reproduced and can be used as the anchor for FAPMatcher integration.")
    else:
        lines.append("The original ScanNet baseline is not reproduced. The strongest available baseline is local SuperGlue sanity on recovered valid ScanNet-mini pairs.")
    lines.append("")
    lines.append("Do not claim ScanNet improvement over the original paper until the original baseline is reproduced and FAPMatcher is integrated into that same pipeline.")
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    repo_root = os.path.abspath(args.repo_root)
    ensure_dir(args.output_dir)

    diff = protected_diff(repo_root)
    protected_status = "DIRTY" if diff else "CLEAN"
    write_text(os.path.join(args.output_dir, "protected_source_diff_stage10.txt"), diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")

    # Part A.
    stage_a = os.path.join(args.output_dir, "stage10a_scannet_assets")
    roots = [repo_root, args.superglue_root, os.path.dirname(args.pair_list), os.path.dirname(args.image_root), args.stage9_dir]
    assets = resolve_scannet_assets(roots)
    write_json(os.path.join(stage_a, "scannet_asset_inventory.json"), assets)
    write_text(os.path.join(stage_a, "scannet_asset_inventory.md"), asset_inventory_markdown(assets))

    # Part B.
    stage_b = os.path.join(args.output_dir, "stage10b_scannet_baseline")
    baseline_rows, baseline_summary, baseline_type = run_available_scannet_baseline(args, assets)
    write_csv(os.path.join(stage_b, "scannet_baseline_pair_metrics.csv"), baseline_rows)
    write_csv(os.path.join(stage_b, "scannet_baseline_summary.csv"), [baseline_summary])
    write_text(os.path.join(stage_b, "scannet_baseline_reproduction_report.md"), baseline_report(baseline_summary, baseline_type, assets["asset_status"]))

    # Part C.
    stage_c = os.path.join(args.output_dir, "stage10c_gap_analysis")
    fap_summary = read_stage8l_summary(args.stage8l_dir)
    gap_rows = build_gap_rows(baseline_summary, fap_summary)
    write_csv(os.path.join(stage_c, "baseline_vs_stage8_fapmatcher.csv"), gap_rows)
    write_text(os.path.join(stage_c, "scannet_reproduction_gap_report.md"), gap_report(baseline_summary, fap_summary))

    # Part D/E.
    stage_d = os.path.join(args.output_dir, "stage10d_integration_plan")
    decision = integration_decision(assets, baseline_type)
    write_text(os.path.join(stage_d, "fapmatcher_scannet_integration_options.md"), integration_options_markdown(assets))
    write_json(os.path.join(stage_d, "fapmatcher_scannet_integration_decision.json"), decision)
    write_text(os.path.join(stage_d, "recommended_scannet_next_step.md"), recommended_next_step(decision))

    stage_e = os.path.join(args.output_dir, "stage10e_optional_pilot")
    pilot_reason = "Skipped: original ScanNet baseline assets are incomplete, so there is no reproduced baseline to integrate FAPMatcher into."
    write_csv(os.path.join(stage_e, "baseline_plus_fapmatcher_pair_metrics.csv"), [])
    write_csv(os.path.join(stage_e, "baseline_plus_fapmatcher_summary.csv"), [])
    write_text(os.path.join(stage_e, "optional_pilot_report.md"), f"# Optional Pilot\n\n{pilot_reason}\n")

    dashboard = {
        "protected_source_diff": protected_status,
        "scannet_original_assets_available": bool(assets["scannet_original_assets_available"]),
        "scannet_original_checkpoint_available": bool(assets["scannet_original_checkpoint_available"]),
        "scannet_original_eval_available": bool(assets["scannet_original_eval_available"]),
        "scannet_original_baseline_reproduced": False,
        "strongest_available_scannet_baseline": baseline_summary.get("baseline"),
        "strongest_available_baseline_type": baseline_type,
        "baseline_auc5": baseline_summary.get("AUC@5"),
        "baseline_auc10": baseline_summary.get("AUC@10"),
        "baseline_auc20": baseline_summary.get("AUC@20"),
        "baseline_P": baseline_summary.get("P"),
        "baseline_MS": baseline_summary.get("MS"),
        "stage8_fapmatcher_auc5": fap_summary.get("AUC@5"),
        "stage8_fapmatcher_auc10": fap_summary.get("AUC@10"),
        "stage8_fapmatcher_auc20": fap_summary.get("AUC@20"),
        "stage8_fapmatcher_P": fap_summary.get("P"),
        "stage8_fapmatcher_MS": fap_summary.get("MS"),
        "gap_explained": "The available baseline is stronger because Stage 8 FAPMatcher is attached to a frozen MOT-style GraphNet adapter, not a reproduced ScanNet image-matching backbone.",
        "can_claim_scannet_original_reproduction": False,
        "can_apply_fapmatcher_to_reproduced_baseline_now": bool(decision["can_integrate_fapmatcher_into_reproduced_baseline_now"]),
        "recommended_next_action": recommended_next_step(decision).split("Immediate next work:", 1)[-1].strip(),
    }
    if protected_status != "CLEAN":
        dashboard["recommended_next_action"] = "Stop: protected source diff is non-empty."
    write_json(os.path.join(args.output_dir, "stage10_dashboard.json"), dashboard)
    write_text(os.path.join(args.output_dir, "stage10_report.md"), final_report(dashboard))

    print("STAGE10_STATUS: COMPLETE")
    print(f"protected source diff: {protected_status}")
    print(f"scannet original assets available: {dashboard['scannet_original_assets_available']}")
    print(f"scannet original baseline reproduced: {dashboard['scannet_original_baseline_reproduced']}")
    print(f"strongest available baseline: {dashboard['strongest_available_scannet_baseline']} ({baseline_type})")
    print(f"can_apply_fapmatcher_to_reproduced_baseline_now: {dashboard['can_apply_fapmatcher_to_reproduced_baseline_now']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
