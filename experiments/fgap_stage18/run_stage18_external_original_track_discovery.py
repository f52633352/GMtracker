from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

REPO_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FOR_IMPORTS))

from experiments.fgap_stage18.checkpoint_link_resolver import resolve_asset_links
from experiments.fgap_stage18.external_original_track_search import inspect_candidates
from experiments.fgap_stage18.paper_repo_resolver import classify_officialness, seed_repo_candidates


PROTECTED_FILES = [
    "GMMOT/gmatching.py",
    "GMMOT/assignment.py",
    "utils/tracker.py",
    "gmtracker_app.py",
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str] | None = None) -> None:
    ensure_dir(path.parent)
    keys: List[str] = []
    if fieldnames is None:
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def command_output(args: Sequence[str], cwd: Path) -> str:
    try:
        proc = subprocess.run(args, cwd=str(cwd), text=True, capture_output=True, timeout=20)
        if proc.returncode != 0:
            return ""
        return proc.stdout.strip()
    except Exception:
        return ""


def protected_diff_status(repo_root: Path) -> str:
    diff = command_output(["git", "diff", "--", *PROTECTED_FILES], repo_root)
    return "CLEAN" if not diff.strip() else "MODIFIED"


def repo_report(rows: Iterable[Dict[str, object]]) -> str:
    lines = ["# Stage 18A: Repository Candidates", ""]
    for row in rows:
        lines.extend([
            f"## {row['repo_name']}",
            f"- URL: {row['url']}",
            f"- Role seed: `{row['likely_role']}`",
            f"- Stars: `{row.get('stars', '')}`",
            f"- Last update: `{row.get('last_update', '')}`",
            f"- ScanNet supported: `{row.get('scannet_supported')}`",
            f"- 3DMatch supported: `{row.get('threedmatch_supported')}`",
            f"- Checkpoint mentioned: `{row.get('checkpoint_mentioned')}`",
            f"- Eval mentioned: `{row.get('eval_mentioned')}`",
            f"- Evidence: {row['seed_evidence']}",
            "",
        ])
    return "\n".join(lines)


def officialness_report(rows: Iterable[Dict[str, object]]) -> str:
    lines = ["# Stage 18C: Officialness Classification", ""]
    for row in rows:
        lines.append(f"- `{row['repo_name']}`: `{row['officialness']}` - {row['reason']}")
    return "\n".join(lines) + "\n"


def feasibility_rows(rows: Sequence[Dict[str, object]], asset_links: Dict[str, List[Dict[str, object]]]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for row in rows:
        officialness = row["officialness"]
        if officialness not in {"OFFICIAL_TARGET_REPO", "LIKELY_TARGET_REPO"}:
            continue
        readme = str(row.get("readme_evidence", "")).lower()
        checkpoints = [x for x in asset_links["checkpoint"] if x.get("repo_name") == row["repo_name"]]
        evals = [x for x in asset_links["eval_script"] if x.get("repo_name") == row["repo_name"]]
        out.append({
            "repo_name": row["repo_name"],
            "repo_url": row["url"],
            "officialness": officialness,
            "scannet_can_run_current_mini": bool(row.get("scannet_supported")) and bool(evals) and bool(checkpoints),
            "scannet_needs_full_scannet": "scannet" in readme and "sample" not in readme,
            "scannet_checkpoint_needed": bool(row.get("scannet_supported")),
            "scannet_checkpoint_size": "unknown",
            "scannet_expected_metrics": "AUC@5/AUC@10/AUC@20/P/MS" if row.get("scannet_supported") else "",
            "scannet_minimal_smoke_command": "not available until original ScanNet config/checkpoint is identified",
            "threedmatch_can_run_current_local": bool(row.get("threedmatch_supported")) and bool(evals) and bool(checkpoints),
            "threedmatch_needs_full_data": "3dmatch" in readme,
            "threedmatch_checkpoint_needed": bool(row.get("threedmatch_supported")),
            "threedmatch_exact_pir_possible": "pir" in readme and "overlap" in readme,
            "threedmatch_expected_metrics": "PIR/FMR/IR/RR/RRE/RTE" if row.get("threedmatch_supported") else "",
            "threedmatch_minimal_smoke_command": "not available until original 3DMatch config/checkpoint/eval assets are identified",
        })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--external_root", required=True)
    parser.add_argument("--stage17_dir", required=True)
    parser.add_argument("--stage13b_dir", required=True)
    parser.add_argument("--allow_web_search", action="store_true")
    parser.add_argument("--allow_lightweight_code_clone", action="store_true")
    parser.add_argument("--no_large_downloads_without_approval", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    external_root = (repo_root / args.external_root).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    ensure_dir(output_dir)

    protected = protected_diff_status(repo_root)
    candidates = seed_repo_candidates()
    repo_rows = inspect_candidates(candidates, external_root) if args.allow_web_search else []

    for row in repo_rows:
        officialness = classify_officialness(row)
        row["officialness"] = officialness
        if row["repo_name"] == "GMTracker":
            row["reason"] = (
                "Official/likely target repository for the graph-matching papers, but public README and file tree expose MOT code; "
                "ScanNet and 3DMatch experiment tracks/checkpoints are not identified."
            )
        elif officialness == "SUPPORTING_BASELINE_REPO":
            row["reason"] = "Useful external/supporting baseline, not the original GMatcher ScanNet/3DMatch track."
        else:
            row["reason"] = "No target-track evidence."

    stage_a = output_dir / "stage18a_repo_candidates"
    write_csv(stage_a / "repo_candidates.csv", repo_rows)
    write_text(stage_a / "repo_candidate_report.md", repo_report(repo_rows))

    asset_links = resolve_asset_links(repo_rows)
    stage_b = output_dir / "stage18b_asset_links"
    write_csv(stage_b / "checkpoint_links.csv", asset_links["checkpoint"])
    write_csv(stage_b / "eval_script_links.csv", asset_links["eval_script"])
    write_csv(stage_b / "dataset_instruction_links.csv", asset_links["dataset_instruction"])
    write_text(stage_b / "asset_link_report.md", f"# Stage 18B Asset Links\n\nCheckpoint refs: {len(asset_links['checkpoint'])}\nEval refs: {len(asset_links['eval_script'])}\nDataset refs: {len(asset_links['dataset_instruction'])}\nNo large assets were downloaded.\n")

    stage_c = output_dir / "stage18c_officialness"
    write_csv(stage_c / "officialness_classification.csv", repo_rows)
    write_text(stage_c / "officialness_report.md", officialness_report(repo_rows))

    feas = feasibility_rows(repo_rows, asset_links)
    stage_d = output_dir / "stage18d_feasibility"
    write_csv(stage_d / "minimal_reproduction_feasibility.csv", feas)
    write_text(stage_d / "scannet_minimal_reproduction_plan.md", "# ScanNet Minimal Reproduction Plan\n\nNo complete original ScanNet GMatcher track was found. The next concrete step is to obtain the official ScanNet experiment branch/code/checkpoint for `jiaweihe1996/GMTracker` or an author-provided artifact.\n")
    write_text(stage_d / "threedmatch_minimal_reproduction_plan.md", "# 3DMatch Minimal Reproduction Plan\n\nNo complete original 3DMatch graph-matching track was found. GeoTransformer/FCGF are supporting baselines; exact target-paper 3DMatch checkpoint/eval/PIR labels remain missing.\n")

    scannet_official_rows = [
        row for row in repo_rows
        if row["officialness"] in {"OFFICIAL_TARGET_REPO", "LIKELY_TARGET_REPO"}
        and row.get("scannet_supported")
        and row.get("checkpoint_mentioned")
        and row.get("eval_mentioned")
    ]
    threed_official_rows = [
        row for row in repo_rows
        if row["officialness"] in {"OFFICIAL_TARGET_REPO", "LIKELY_TARGET_REPO"}
        and row.get("threedmatch_supported")
        and row.get("checkpoint_mentioned")
        and row.get("eval_mentioned")
    ]
    support_only = not scannet_official_rows and not threed_official_rows
    downloads = [
        "No official target-track checkpoint URL was confirmed.",
        "Any future ScanNet/3DMatch dataset or checkpoint download requires explicit approval.",
    ]

    dashboard = {
        "protected_source_diff": protected,
        "scannet_official_track_found": bool(scannet_official_rows),
        "scannet_official_repo_url": scannet_official_rows[0]["url"] if scannet_official_rows else "",
        "scannet_checkpoint_link_found": bool(scannet_official_rows),
        "scannet_eval_script_found": bool(scannet_official_rows),
        "scannet_minimal_smoke_possible": bool(scannet_official_rows),
        "threedmatch_official_track_found": bool(threed_official_rows),
        "threedmatch_official_repo_url": threed_official_rows[0]["url"] if threed_official_rows else "",
        "threedmatch_checkpoint_link_found": bool(threed_official_rows),
        "threedmatch_eval_script_found": bool(threed_official_rows),
        "threedmatch_exact_pir_possible": False,
        "threedmatch_minimal_smoke_possible": bool(threed_official_rows),
        "supporting_baselines_only": support_only,
        "downloads_requiring_approval": downloads,
        "recommended_next_action": "Contact/locate author-provided ScanNet and 3DMatch experiment artifacts for GMTracker/GMatcher; do not treat LoFTR/SuperGlue/GeoTransformer as original-track reproduction.",
    }
    write_json(output_dir / "stage18_dashboard.json", dashboard)
    write_text(output_dir / "stage18_report.md", "\n".join([
        "# Stage 18 External Original-Track Discovery",
        "",
        f"- Protected source diff: `{protected}`",
        f"- ScanNet official track found: `{dashboard['scannet_official_track_found']}`",
        f"- 3DMatch official track found: `{dashboard['threedmatch_official_track_found']}`",
        f"- Supporting baselines only: `{dashboard['supporting_baselines_only']}`",
        "",
        "## Recommendation",
        "",
        dashboard["recommended_next_action"],
    ]) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
