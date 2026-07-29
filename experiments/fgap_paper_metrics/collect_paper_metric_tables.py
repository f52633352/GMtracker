import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Sequence

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_paper_metrics.compute_3dmatch_paper_metrics import compute_3dmatch_paper_metrics
from experiments.fgap_paper_metrics.compute_mot_paper_metrics import compute_mot_paper_metrics
from experiments.fgap_paper_metrics.compute_scannet_paper_metrics import compute_scannet_paper_metrics


MANIFEST_COLUMNS = [
    "task",
    "original_paper_metric_entries",
    "our_metric_entries_available",
    "missing_entries",
    "reason_for_missing",
    "data_scale",
    "controlled_or_official",
    "recommended_use",
]

COMBINED_COLUMNS = [
    "task",
    "method",
    "primary_metric_1",
    "primary_metric_1_value",
    "primary_metric_2",
    "primary_metric_2_value",
    "candidate_reduction",
    "status",
    "caveat",
]


def write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([{key: csv_safe(value) for key, value in row.items()} for row in rows])


def write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def as_float(value: object) -> float:
    try:
        if value in ("", "NA", None):
            return float("nan")
        return float(value)
    except Exception:
        return float("nan")


def csv_safe(value: object) -> object:
    if isinstance(value, float) and not np.isfinite(value):
        return "NA"
    return value


def mean(values: Sequence[object]) -> float:
    clean = [as_float(v) for v in values]
    clean = [v for v in clean if np.isfinite(v)]
    return float(np.mean(clean)) if clean else float("nan")


def fmt(value: object) -> str:
    f = as_float(value)
    return f"{f:.4f}" if np.isfinite(f) else "NA"


def method_rows(rows: Sequence[Dict[str, object]], method: str) -> List[Dict[str, object]]:
    return [row for row in rows if str(row.get("method")) == method]


def build_manifest(mot_rows, scannet_rows, threed_rows) -> List[Dict[str, object]]:
    return [
        {
            "task": "MOT",
            "original_paper_metric_entries": "MOTA; IDF1; HOTA; FP; FN/misses; IDs; MT; ML; Precision; Recall; Frag",
            "our_metric_entries_available": "MOTA; IDF1; FP; FN/misses; IDs; Precision; Recall; Frag; candidate reduction; component cost reduction; repair rate; invariant pass rate",
            "missing_entries": "HOTA; MT; ML",
            "reason_for_missing": "Controlled evaluator output is motmetrics-style and does not emit HOTA or mostly-tracked/lost trajectory counts.",
            "data_scale": f"{len(mot_rows)} method-sequence rows from controlled MOT-style outputs",
            "controlled_or_official": "controlled internal subset",
            "recommended_use": "Use for paper-metric-structured internal comparison only; not official MOTChallenge.",
        },
        {
            "task": "ScanNet",
            "original_paper_metric_entries": "AUC@5; AUC@10; AUC@20; Match Precision; Matching Score",
            "our_metric_entries_available": "AUC@5/10/20 best-effort when OpenCV pose estimation succeeds; Match Precision; Matching Score; candidate reduction; retention; accuracy",
            "missing_entries": "Official ScanNet/SuperGlue benchmark protocol",
            "reason_for_missing": "Small SuperGlue ScanNet sample pairs only; pose AUC is best-effort from sample metadata and retained descriptor matches.",
            "data_scale": "15 ScanNet sample pairs; descriptor-based controlled mini grid",
            "controlled_or_official": "controlled internal subset",
            "recommended_use": "Use as metric-structured ScanNet-mini evidence only; not official ScanNet benchmark.",
        },
        {
            "task": "3DMatch",
            "original_paper_metric_entries": "Registration Recall/RR; RRE; RTE; IR; FMR",
            "our_metric_entries_available": "RR; RRE; RTE; IR; FMR proxy; candidate reduction; correspondence retention; match accuracy",
            "missing_entries": "Official 3DMatch FMR/RR protocol",
            "reason_for_missing": "Stage 6 uses controlled mini pairs and simple SVD registration-style diagnostics, not official full benchmark protocol.",
            "data_scale": "10 controlled 3DMatch-mini pairs",
            "controlled_or_official": "controlled internal subset",
            "recommended_use": "Use as 3DMatch-mini diagnostic evidence only; not official 3DMatch benchmark.",
        },
    ]


def build_combined(mot_rows, scannet_rows, threed_rows) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for label, method in [("MOT baseline", "baseline_full_gm_adapter"), ("MOT FGAP", "FGAP_adaptive_k_affinity_motion_union")]:
        group = method_rows(mot_rows, method)
        rows.append(
            {
                "task": "MOT",
                "method": label,
                "primary_metric_1": "MOTA",
                "primary_metric_1_value": mean([row.get("MOTA") for row in group]),
                "primary_metric_2": "IDF1",
                "primary_metric_2_value": mean([row.get("IDF1") for row in group]),
                "candidate_reduction": mean([row.get("candidate_reduction") for row in group]),
                "status": "partial_paper_aligned",
                "caveat": "controlled internal subset, not official benchmark",
            }
        )
    scannet_default = [
        row
        for row in scannet_rows
        if int(row.get("max_keypoints", 0)) == 128 and int(row.get("k", -1)) in (0, 2) and int(row.get("probe_budget_nodes", 0)) == 8
    ]
    for label, method in [
        ("ScanNet full", "full_matching"),
        ("ScanNet random", "random_topk"),
        ("ScanNet affinity", "affinity_topk"),
        ("ScanNet sensitivity", "sensitivity_topk"),
    ]:
        group = method_rows(scannet_default, method)
        rows.append(
            {
                "task": "ScanNet",
                "method": label,
                "primary_metric_1": "AUC@20",
                "primary_metric_1_value": mean([row.get("AUC_20") for row in group]),
                "primary_metric_2": "MatchPrecision",
                "primary_metric_2_value": mean([row.get("MatchPrecision") for row in group]),
                "candidate_reduction": mean([row.get("candidate_reduction") for row in group]),
                "status": "partial_paper_aligned",
                "caveat": "controlled internal subset, not official benchmark",
            }
        )
    for label, method in [
        ("3DMatch full", "full_matching"),
        ("3DMatch random", "random_topk"),
        ("3DMatch affinity", "affinity_topk"),
        ("3DMatch sensitivity", "sensitivity_topk"),
    ]:
        group = method_rows(threed_rows, method)
        rows.append(
            {
                "task": "3DMatch",
                "method": label,
                "primary_metric_1": "RR",
                "primary_metric_1_value": mean([row.get("RR") for row in group]),
                "primary_metric_2": "RRE",
                "primary_metric_2_value": mean([row.get("RRE") for row in group]),
                "candidate_reduction": mean([row.get("candidate_reduction") for row in group]),
                "status": "partial_paper_aligned",
                "caveat": "controlled internal subset, not official benchmark",
            }
        )
    return rows


def write_final_report(path: str, command: str, mot_rows, scannet_rows, threed_rows, manifest, combined) -> None:
    missing = [f"{row['task']}: {row['missing_entries']} ({row['reason_for_missing']})" for row in manifest]
    lines = [
        "# Paper-Metric-Aligned Controlled FGAP Report",
        "",
        "These are small controlled internal subsets, not official benchmarks.",
        "",
        f"Exact command run: `{command}`",
        "",
        "Original GMTracker source files modified: no.",
        "",
        "## MOT Paper Metric Table",
        "",
        "| method | sequence | MOTA | IDF1 | HOTA | FP | FN | IDs | MT | ML | Frag | Precision | Recall | reduction |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in mot_rows:
        lines.append(
            f"| {row['method']} | {row['sequence']} | {fmt(row['MOTA'])} | {fmt(row['IDF1'])} | {row['HOTA']} | "
            f"{fmt(row['FP'])} | {fmt(row['FN'])} | {fmt(row['IDs'])} | {row['MT']} | {row['ML']} | "
            f"{fmt(row['Frag'])} | {fmt(row['Precision'])} | {fmt(row['Recall'])} | {fmt(row['candidate_reduction'])} |"
        )
    lines.extend(
        [
            "",
            "## ScanNet Paper Metric Table",
            "",
            "| method | max keypoints | k | probe | AUC@5 | AUC@10 | AUC@20 | MatchPrecision | MatchingScore | reduction | retention | accuracy |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in scannet_rows:
        if int(row.get("max_keypoints", 0)) == 128 and int(row.get("k", -1)) in (0, 2) and int(row.get("probe_budget_nodes", 0)) == 8:
            lines.append(
                f"| {row['method']} | {row['max_keypoints']} | {row['k']} | {row['probe_budget_nodes']} | "
                f"{fmt(row['AUC_5'])} | {fmt(row['AUC_10'])} | {fmt(row['AUC_20'])} | {fmt(row['MatchPrecision'])} | "
                f"{fmt(row['MatchingScore'])} | {fmt(row['candidate_reduction'])} | {fmt(row['match_retention'])} | {fmt(row['match_accuracy'])} |"
            )
    lines.extend(
        [
            "",
            "## 3DMatch Paper Metric Table",
            "",
            "| method | RR | RRE | RTE | IR | FMR | reduction | retention | accuracy |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in threed_rows:
        lines.append(
            f"| {row['method']} | {fmt(row['RR'])} | {fmt(row['RRE'])} | {fmt(row['RTE'])} | {fmt(row['IR'])} | "
            f"{fmt(row['FMR'])} | {fmt(row['candidate_reduction'])} | {fmt(row['correspondence_retention'])} | {fmt(row['match_accuracy'])} |"
        )
    lines.extend(
        [
            "",
            "## Missing Original-Paper Metric Entries",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in missing)
    lines.extend(
        [
            "",
            "## Alignment Status",
            "",
            "- Fully aligned tasks: none, because all three are controlled mini/internal subsets rather than official benchmark protocols.",
            "- Partially aligned tasks: MOT, ScanNet, 3DMatch.",
            "",
            "## Official Direct Comparison Requirements",
            "",
            "- MOT: run official MOTChallenge/TrackEval protocol with full submitted tracker outputs to get HOTA, MT, ML, and official leaderboard-style metrics.",
            "- ScanNet: run the full SuperGlue/ScanNet evaluation protocol with official pose AUC and matching definitions.",
            "- 3DMatch: run the official 3DMatch registration/FMR/RR protocol at benchmark scale.",
            "",
            "## Caveat",
            "",
            "- small controlled subsets, not official benchmarks.",
        ]
    )
    write_text(path, "\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_root", default="outputs")
    parser.add_argument("--superglue_root", default=os.path.join("external", "SuperGluePretrainedNetwork"))
    parser.add_argument("--output_dir", default=os.path.join("outputs", "fgap_paper_metric_aligned"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    command = "python " + " ".join(sys.argv)
    mot_rows = compute_mot_paper_metrics(args.outputs_root, args.output_dir)
    scannet_rows = compute_scannet_paper_metrics(args.outputs_root, args.superglue_root, args.output_dir)
    threed_rows = compute_3dmatch_paper_metrics(args.outputs_root, args.output_dir)
    manifest = build_manifest(mot_rows, scannet_rows, threed_rows)
    combined = build_combined(mot_rows, scannet_rows, threed_rows)
    write_csv(os.path.join(args.output_dir, "paper_metric_manifest.csv"), MANIFEST_COLUMNS, manifest)
    write_csv(os.path.join(args.output_dir, "combined_paper_metric_summary.csv"), COMBINED_COLUMNS, combined)
    write_final_report(
        os.path.join(args.output_dir, "paper_metric_aligned_report.md"),
        command,
        mot_rows,
        scannet_rows,
        threed_rows,
        manifest,
        combined,
    )
    dashboard = {
        "command": command,
        "original_gmtracker_source_files_modified": False,
        "mot_rows": len(mot_rows),
        "scannet_rows": len(scannet_rows),
        "threedmatch_rows": len(threed_rows),
        "output_dir": args.output_dir,
        "caveat": "small controlled subsets, not official benchmarks",
    }
    with open(os.path.join(args.output_dir, "paper_metric_aligned_dashboard.json"), "w", encoding="utf-8") as handle:
        json.dump(dashboard, handle, indent=2)
    print(json.dumps(dashboard, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
