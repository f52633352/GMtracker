import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage4.superglue_npz_adapter import load_superglue_case, run_superglue_case_methods
from experiments.fgap_stage4.superpoint_descriptor_extractor import extract_descriptor_pairs


RESULT_COLUMNS = [
    "pair_id", "source_file", "method", "k", "n_src", "n_tgt", "candidate_before", "candidate_after",
    "candidate_reduction", "gt_available", "gt_retention", "match_accuracy", "precision_at_matched",
    "gt_correct", "gt_total", "assignment_agreement_with_full", "runtime_ms", "sensitivity_mode",
    "feature_mode", "has_nan", "has_inf",
]

SUMMARY_COLUMNS = [
    "method", "k", "feature_mode", "sensitivity_mode", "pairs", "mean_candidate_reduction",
    "mean_gt_retention", "mean_match_accuracy", "mean_precision_at_matched",
    "mean_assignment_agreement_with_full", "mean_runtime_ms", "nan_count", "inf_count",
]

AUDIT_COLUMNS = [
    "pair_id", "image0", "image1", "n_keypoints0", "n_keypoints1", "descriptor_shape0",
    "descriptor_shape1", "has_matches", "used_previous_matches", "has_nan", "has_inf",
    "runtime_ms", "status",
]

COMPARISON_COLUMNS = [
    "method", "k", "stage4c_feature_mode", "stage4d_feature_mode", "stage4c_candidate_reduction",
    "stage4d_candidate_reduction", "delta_candidate_reduction", "stage4c_gt_retention",
    "stage4d_gt_retention", "delta_gt_retention", "stage4c_match_accuracy", "stage4d_match_accuracy",
    "delta_match_accuracy", "stage4c_agreement_with_full", "stage4d_agreement_with_full",
    "delta_agreement_with_full", "descriptor_improved_retention", "descriptor_improved_accuracy",
]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def mean(values: Iterable[object]) -> float:
    clean = []
    for value in values:
        try:
            f = float(value)
        except Exception:
            continue
        if np.isfinite(f):
            clean.append(f)
    return float(np.mean(clean)) if clean else float("nan")


def fmt(value: object) -> str:
    try:
        f = float(value)
    except Exception:
        return "NA"
    return f"{f:.4f}" if np.isfinite(f) else "NA"


def summarize(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["k"], row["feature_mode"], row["sensitivity_mode"])].append(row)
    out = []
    for (method, k, feature_mode, sensitivity_mode), group in sorted(groups.items()):
        out.append(
            {
                "method": method,
                "k": k,
                "feature_mode": feature_mode,
                "sensitivity_mode": sensitivity_mode,
                "pairs": len(group),
                "mean_candidate_reduction": mean(row["candidate_reduction"] for row in group),
                "mean_gt_retention": mean(row["gt_retention"] for row in group),
                "mean_match_accuracy": mean(row["match_accuracy"] for row in group),
                "mean_precision_at_matched": mean(row["precision_at_matched"] for row in group),
                "mean_assignment_agreement_with_full": mean(row["assignment_agreement_with_full"] for row in group),
                "mean_runtime_ms": mean(row["runtime_ms"] for row in group),
                "nan_count": int(sum(bool(row["has_nan"]) for row in group)),
                "inf_count": int(sum(bool(row["has_inf"]) for row in group)),
            }
        )
    return out


def load_stage4c_summary(path: str) -> List[Dict[str, object]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def index_summary(rows: Sequence[Dict[str, object]]) -> Dict[tuple, Dict[str, object]]:
    indexed = {}
    for row in rows:
        indexed[(str(row.get("method")), str(row.get("k")))] = row
    return indexed


def compare_with_stage4c(stage4c_rows: Sequence[Dict[str, object]], stage4d_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    c_idx = index_summary(stage4c_rows)
    out = []
    for row in stage4d_rows:
        key = (str(row["method"]), str(row["k"]))
        old = c_idx.get(key)
        if old is None:
            continue
        c_red = float(old.get("mean_candidate_reduction", "nan"))
        d_red = float(row["mean_candidate_reduction"])
        c_ret = float(old.get("mean_gt_retention", "nan"))
        d_ret = float(row["mean_gt_retention"])
        c_acc = float(old.get("mean_match_accuracy", "nan"))
        d_acc = float(row["mean_match_accuracy"])
        c_agr = float(old.get("mean_assignment_agreement_with_full", "nan"))
        d_agr = float(row["mean_assignment_agreement_with_full"])
        out.append(
            {
                "method": row["method"],
                "k": row["k"],
                "stage4c_feature_mode": old.get("feature_mode", ""),
                "stage4d_feature_mode": row["feature_mode"],
                "stage4c_candidate_reduction": c_red,
                "stage4d_candidate_reduction": d_red,
                "delta_candidate_reduction": d_red - c_red,
                "stage4c_gt_retention": c_ret,
                "stage4d_gt_retention": d_ret,
                "delta_gt_retention": d_ret - c_ret,
                "stage4c_match_accuracy": c_acc,
                "stage4d_match_accuracy": d_acc,
                "delta_match_accuracy": d_acc - c_acc,
                "stage4c_agreement_with_full": c_agr,
                "stage4d_agreement_with_full": d_agr,
                "delta_agreement_with_full": d_agr - c_agr,
                "descriptor_improved_retention": bool(np.isfinite(d_ret - c_ret) and d_ret > c_ret),
                "descriptor_improved_accuracy": bool(np.isfinite(d_acc - c_acc) and d_acc > c_acc),
            }
        )
    return out


def write_report(path: str, command: str, audit_rows: Sequence[Dict[str, object]], meta: Dict[str, object], summary_rows: Sequence[Dict[str, object]], comparison_rows: Sequence[Dict[str, object]]) -> None:
    pairs_ok = [row for row in audit_rows if row.get("status") == "ok"]
    feature_modes = sorted(set(str(row["feature_mode"]) for row in summary_rows))
    lines = [
        "# Stage 4D Descriptor-Based ScanNet-mini FGAP",
        "",
        "This is a descriptor-based controlled ScanNet-mini image-pair experiment, not a full ScanNet benchmark.",
        "",
        f"Command: `{command}`",
        "",
        "Original GMTracker source files modified: no.",
        "",
        "## Descriptor Extraction",
        "",
        f"- Device: {meta.get('device')}",
        f"- Pairs requested: {meta.get('pairs_requested')}",
        f"- Descriptor pairs written: {meta.get('pairs_written')}",
        f"- Max keypoints: {meta.get('max_keypoints')}",
        f"- Resize: {meta.get('resize')}",
        f"- Runtime seconds: {fmt(meta.get('total_runtime_sec'))}",
        f"- Model load seconds: {fmt(meta.get('model_load_sec'))}",
        f"- Any NaN: {str(any(bool(row.get('has_nan')) for row in audit_rows)).lower()}",
        f"- Any Inf: {str(any(bool(row.get('has_inf')) for row in audit_rows)).lower()}",
        "",
    ]
    if pairs_ok:
        shapes0 = sorted(set(str(row.get("descriptor_shape0")) for row in pairs_ok))
        shapes1 = sorted(set(str(row.get("descriptor_shape1")) for row in pairs_ok))
        lines.extend(
            [
                f"- Descriptor shapes image0: {', '.join(shapes0)}",
                f"- Descriptor shapes image1: {', '.join(shapes1)}",
                f"- SuperGlue matches preserved/available: {str(any(bool(row.get('has_matches')) for row in pairs_ok)).lower()}",
                "",
            ]
        )
    lines.extend(
        [
            "## FGAP Mini Results",
            "",
            f"- Feature modes: {', '.join(feature_modes) if feature_modes else 'none'}",
            "",
            "| method | k | feature | sensitivity | pairs | candidate reduction | match retention | match accuracy | agreement with full |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['method']} | {row['k']} | {row['feature_mode']} | {row['sensitivity_mode']} | {row['pairs']} | "
            f"{fmt(row['mean_candidate_reduction'])} | {fmt(row['mean_gt_retention'])} | "
            f"{fmt(row['mean_match_accuracy'])} | {fmt(row['mean_assignment_agreement_with_full'])} |"
        )
    if comparison_rows:
        lines.extend(
            [
                "",
                "## Stage 4C Coordinate Fallback vs Stage 4D Descriptors",
                "",
                "| method | k | d candidate reduction | d retention | d accuracy | d agreement |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in comparison_rows:
            lines.append(
                f"| {row['method']} | {row['k']} | {fmt(row['delta_candidate_reduction'])} | "
                f"{fmt(row['delta_gt_retention'])} | {fmt(row['delta_match_accuracy'])} | "
                f"{fmt(row['delta_agreement_with_full'])} |"
            )
    lines.extend(
        [
            "",
            "## Caveat",
            "",
            "- The labels are SuperGlue matches on the sample ScanNet pairs, not official ScanNet benchmark ground truth.",
            "- No SuperPoint, SuperGlue, GMatcher, or FGAP model was trained.",
            "- This is suitable only as a small supplementary descriptor-based ScanNet-mini sanity check.",
        ]
    )
    write_text(path, "\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--superglue_root", default=os.path.join("external", "SuperGluePretrainedNetwork"))
    parser.add_argument("--image_root", default=os.path.join("external", "SuperGluePretrainedNetwork", "assets", "scannet_sample_images"))
    parser.add_argument("--pair_list", default=os.path.join("external", "SuperGluePretrainedNetwork", "assets", "scannet_sample_pairs_with_gt.txt"))
    parser.add_argument("--previous_npz_dir", default=os.path.join("outputs", "fgap_stage4c_scannet_mini", "superglue_npz"))
    parser.add_argument("--max_pairs", type=int, default=15)
    parser.add_argument("--max_keypoints", type=int, default=128)
    parser.add_argument("--methods", nargs="+", default=["full_matching", "random_topk", "affinity_topk", "sensitivity_topk"])
    parser.add_argument("--k_values", nargs="+", type=int, default=[2])
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--output_dir", default=os.path.join("outputs", "fgap_stage4d_scannet_descriptor_mini"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    command = "python " + " ".join(sys.argv)
    if args.max_pairs > 20:
        args.max_pairs = 20

    descriptor_dir = os.path.join(args.output_dir, "descriptor_npz")
    audit_rows, meta = extract_descriptor_pairs(
        superglue_root=args.superglue_root,
        image_root=args.image_root,
        pair_list=args.pair_list,
        output_dir=descriptor_dir,
        previous_npz_dir=args.previous_npz_dir,
        max_pairs=args.max_pairs,
        max_keypoints=args.max_keypoints,
        resize=(640, 480),
        keypoint_threshold=0.005,
        nms_radius=4,
        match_threshold=0.2,
        force_cpu=True,
    )
    write_csv(os.path.join(args.output_dir, "descriptor_npz_audit.csv"), AUDIT_COLUMNS, audit_rows)
    with open(os.path.join(args.output_dir, "descriptor_extraction_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe(meta), handle, indent=2)

    ok_count = int(sum(row.get("status") == "ok" for row in audit_rows))
    if ok_count < 10:
        write_report(os.path.join(args.output_dir, "stage4d_descriptor_mini_report.md"), command, audit_rows, meta, [], [])
        print(json.dumps({"error": "too_few_descriptor_pairs", "descriptor_pairs": ok_count, "output_dir": args.output_dir}, indent=2))
        return 1

    npz_files = sorted(os.path.join(descriptor_dir, name) for name in os.listdir(descriptor_dir) if name.endswith("_matches.npz"))
    rows: List[Dict[str, object]] = []
    for npz_path in npz_files[: args.max_pairs]:
        try:
            case = load_superglue_case(npz_path, max_keypoints=args.max_keypoints)
            rows.extend(run_superglue_case_methods(case, args.methods, args.k_values, probe_budget_nodes=args.probe_budget_nodes))
        except Exception as exc:
            rows.append(
                {
                    "pair_id": os.path.splitext(os.path.basename(npz_path))[0],
                    "source_file": npz_path,
                    "method": "load_failed",
                    "k": 0,
                    "n_src": 0,
                    "n_tgt": 0,
                    "candidate_before": 0,
                    "candidate_after": 0,
                    "candidate_reduction": float("nan"),
                    "gt_available": False,
                    "gt_retention": float("nan"),
                    "match_accuracy": float("nan"),
                    "precision_at_matched": float("nan"),
                    "gt_correct": float("nan"),
                    "gt_total": float("nan"),
                    "assignment_agreement_with_full": float("nan"),
                    "runtime_ms": 0.0,
                    "sensitivity_mode": repr(exc)[:120],
                    "feature_mode": "load_failed",
                    "has_nan": False,
                    "has_inf": False,
                }
            )
    clean_rows = [row for row in rows if row["method"] != "load_failed"]
    summary_rows = summarize(clean_rows)
    write_csv(os.path.join(args.output_dir, "scannet_descriptor_mini_results.csv"), RESULT_COLUMNS, rows)
    write_csv(os.path.join(args.output_dir, "scannet_descriptor_mini_method_summary.csv"), SUMMARY_COLUMNS, summary_rows)

    stage4c_summary = load_stage4c_summary(os.path.join("outputs", "fgap_stage4c_scannet_mini", "scannet_mini_method_summary.csv"))
    comparison_rows = compare_with_stage4c(stage4c_summary, summary_rows)
    write_csv(os.path.join(args.output_dir, "stage4c_vs_stage4d_comparison.csv"), COMPARISON_COLUMNS, comparison_rows)

    payload = {
        "command": command,
        "data_source": "SuperGlue ScanNet sample assets",
        "descriptor_pairs": ok_count,
        "pairs_evaluated": len(set(row["pair_id"] for row in clean_rows)),
        "feature_modes": sorted(set(str(row["feature_mode"]) for row in clean_rows)),
        "superglue_matches_available": any(bool(row["gt_available"]) for row in clean_rows),
        "summary_rows": summary_rows,
        "stage4c_vs_stage4d": comparison_rows,
        "descriptor_extraction": meta,
        "caveat": "descriptor-based controlled ScanNet-mini experiment; not full ScanNet benchmark",
    }
    with open(os.path.join(args.output_dir, "scannet_descriptor_mini_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, indent=2)
    write_report(os.path.join(args.output_dir, "stage4d_descriptor_mini_report.md"), command, audit_rows, meta, summary_rows, comparison_rows)

    print(
        json.dumps(
            json_safe(
                {
                    "descriptor_pairs": ok_count,
                    "pairs_evaluated": payload["pairs_evaluated"],
                    "feature_modes": payload["feature_modes"],
                    "output_dir": args.output_dir,
                }
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
