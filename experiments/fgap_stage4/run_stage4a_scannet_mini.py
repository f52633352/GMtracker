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

from experiments.fgap_stage4.scannet_mini_adapter import load_image_match_case, run_case_methods
from experiments.fgap_stage4.scannet_mini_audit import audit_scannet_mini, write_audit_outputs


RESULT_COLUMNS = [
    "pair_id",
    "source_file",
    "method",
    "k",
    "n_src",
    "n_tgt",
    "candidate_before",
    "candidate_after",
    "candidate_reduction",
    "gt_available",
    "gt_retention",
    "match_accuracy",
    "precision_at_matched",
    "gt_correct",
    "gt_total",
    "assignment_agreement_with_full",
    "runtime_ms",
    "sensitivity_mode",
    "has_nan",
    "has_inf",
]


def _write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _finite(values: Iterable[object]) -> List[float]:
    out = []
    for value in values:
        try:
            f = float(value)
        except Exception:
            continue
        if np.isfinite(f):
            out.append(f)
    return out


def _mean(values: Iterable[object]) -> float:
    clean = _finite(values)
    return float(np.mean(clean)) if clean else float("nan")


def summarize_results(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["k"], row["sensitivity_mode"])].append(row)
    summary = []
    for (method, k, sensitivity_mode), group in sorted(groups.items()):
        summary.append(
            {
                "method": method,
                "k": k,
                "sensitivity_mode": sensitivity_mode,
                "pairs": len(group),
                "mean_candidate_reduction": _mean(row["candidate_reduction"] for row in group),
                "mean_gt_retention": _mean(row["gt_retention"] for row in group),
                "mean_match_accuracy": _mean(row["match_accuracy"] for row in group),
                "mean_precision_at_matched": _mean(row["precision_at_matched"] for row in group),
                "mean_assignment_agreement_with_full": _mean(row["assignment_agreement_with_full"] for row in group),
                "mean_runtime_ms": _mean(row["runtime_ms"] for row in group),
                "nan_count": int(sum(bool(row["has_nan"]) for row in group)),
                "inf_count": int(sum(bool(row["has_inf"]) for row in group)),
            }
        )
    return summary


def write_report(path: str, command: str, audit, result_rows: Sequence[Dict[str, object]], summary_rows: Sequence[Dict[str, object]], reductions: List[str]) -> None:
    lines = [
        "# Stage 4A-mini ScanNet Image Matching",
        "",
        "This is a small controlled ScanNet subset experiment, not a full ScanNet benchmark.",
        "",
        f"Command: `{command}`",
        "",
        "Original GMTracker source files modified: no.",
        "",
        "## Data Found",
        "",
        f"- Detected roots: {len(audit.detected_data_roots)}",
        f"- RGB images: {audit.rgb_images}",
        f"- Depth maps: {audit.depth_maps}",
        f"- Pose files: {audit.pose_files}",
        f"- Intrinsics files: {audit.intrinsics_files}",
        f"- Pair-list files: {audit.pair_list_files}",
        f"- .npz files: {audit.npz_files}",
        f"- keypoint/descriptor .npz files: {audit.npz_keypoint_files}",
        "",
    ]
    if reductions:
        lines.extend(["## Runtime Reductions", ""])
        lines.extend(f"- {item}" for item in reductions)
        lines.append("")
    if not result_rows:
        lines.extend(
            [
                "## Result",
                "",
                "Mini experiment did not run because no usable SuperPoint/SuperGlue-style keypoint/descriptor `.npz` files were found.",
                "",
                "Required data: `.npz` files with `keypoints0`, `keypoints1`, `descriptors0`, `descriptors1`, and preferably `matches0` or `matches` for labeled evaluation.",
            ]
        )
    else:
        gt_available = any(bool(row["gt_available"]) for row in result_rows)
        lines.extend(
            [
                "## Result",
                "",
                f"- Pairs evaluated: {len(set(row['pair_id'] for row in result_rows))}",
                f"- GT matches available: {str(gt_available).lower()}",
                "",
                "| method | k | mode | pairs | cand red | GT retention | accuracy | agreement full |",
                "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in summary_rows:
            lines.append(
                f"| {row['method']} | {row['k']} | {row['sensitivity_mode']} | {row['pairs']} | "
                f"{_fmt(row['mean_candidate_reduction'])} | {_fmt(row['mean_gt_retention'])} | "
                f"{_fmt(row['mean_match_accuracy'])} | {_fmt(row['mean_assignment_agreement_with_full'])} |"
            )
        lines.extend(
            [
                "",
                "## Conclusion",
                "",
                "Use this only as supplementary evidence if the evaluated subset is non-empty and the pruning methods preserve assignment/GT quality while reducing candidates. Do not describe it as a ScanNet benchmark.",
            ]
        )
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))


def _fmt(value: object) -> str:
    try:
        f = float(value)
    except Exception:
        return "NA"
    return f"{f:.4f}" if np.isfinite(f) else "NA"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 4A-mini controlled ScanNet image matching.")
    parser.add_argument("--search_roots", nargs="+", default=[".", "data", "datasets", r"D:\coding\C"])
    parser.add_argument("--max_pairs", type=int, default=30)
    parser.add_argument("--max_keypoints", type=int, default=128)
    parser.add_argument("--methods", nargs="+", default=["full_matching", "random_topk", "affinity_topk", "sensitivity_topk"])
    parser.add_argument("--k_values", nargs="+", type=int, default=[2])
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--output_dir", default=os.path.join("outputs", "fgap_stage4a_scannet_mini"))
    parser.add_argument("--audit_max_depth", type=int, default=6)
    parser.add_argument("--audit_max_files_per_root", type=int, default=30000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    command = "python " + " ".join(sys.argv)
    reductions: List[str] = []
    if args.max_pairs > 50:
        args.max_pairs = 50
        reductions.append("max_pairs capped at 50 by Stage 4A-mini constraint")
    audit, inventory, keypoint_npz = audit_scannet_mini(
        args.search_roots,
        args.output_dir,
        max_depth=args.audit_max_depth,
        max_files_per_root=args.audit_max_files_per_root,
    )
    write_audit_outputs(args.output_dir, audit, inventory)

    result_rows: List[Dict[str, object]] = []
    if audit.direct_mini_experiment_can_run:
        for idx, path in enumerate(sorted(keypoint_npz)[: args.max_pairs]):
            try:
                case = load_image_match_case(path, max_keypoints=args.max_keypoints, seed=idx)
                result_rows.extend(run_case_methods(case, args.methods, args.k_values, probe_budget_nodes=args.probe_budget_nodes))
            except Exception as exc:
                result_rows.append(
                    {
                        "pair_id": os.path.splitext(os.path.basename(path))[0],
                        "source_file": path,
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
                        "sensitivity_mode": f"error:{repr(exc)[:120]}",
                        "has_nan": False,
                        "has_inf": False,
                    }
                )

    summary_rows = summarize_results([row for row in result_rows if row["method"] != "load_failed"])
    _write_csv(os.path.join(args.output_dir, "scannet_mini_results.csv"), RESULT_COLUMNS, result_rows)
    _write_csv(
        os.path.join(args.output_dir, "scannet_mini_method_summary.csv"),
        [
            "method",
            "k",
            "sensitivity_mode",
            "pairs",
            "mean_candidate_reduction",
            "mean_gt_retention",
            "mean_match_accuracy",
            "mean_precision_at_matched",
            "mean_assignment_agreement_with_full",
            "mean_runtime_ms",
            "nan_count",
            "inf_count",
        ],
        summary_rows,
    )
    payload = {
        "command": command,
        "data_found": {
            "detected_data_roots": audit.detected_data_roots,
            "npz_keypoint_files": audit.npz_keypoint_files,
            "direct_mini_experiment_can_run": audit.direct_mini_experiment_can_run,
        },
        "pairs_evaluated": len(set(row["pair_id"] for row in result_rows if row["method"] != "load_failed")),
        "gt_matches_available": any(bool(row["gt_available"]) for row in result_rows),
        "summary_rows": summary_rows,
        "reductions": reductions,
        "caveat": "small controlled ScanNet subset; not full ScanNet benchmark",
    }
    with open(os.path.join(args.output_dir, "scannet_mini_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2)
    write_report(os.path.join(args.output_dir, "scannet_mini_report.md"), command, audit, result_rows, summary_rows, reductions)
    print(json.dumps(_json_safe({"pairs_evaluated": payload["pairs_evaluated"], "can_run": audit.direct_mini_experiment_can_run, "output_dir": args.output_dir}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
