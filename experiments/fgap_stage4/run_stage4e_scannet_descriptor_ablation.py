import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage4.scannet_mini_adapter import (
    assignment_agreement,
    assign_with_mask,
    candidate_mask,
    gt_metrics,
    gt_retention,
)
from experiments.fgap_stage4.superglue_npz_adapter import load_superglue_case


RESULT_COLUMNS = [
    "max_keypoints",
    "k",
    "probe_budget_nodes",
    "method",
    "num_pairs",
    "candidate_reduction",
    "match_retention",
    "match_accuracy",
    "agreement_with_full",
    "candidate_gt_retention",
    "runtime_ms",
    "has_nan",
    "has_inf",
]

COMPARISON_COLUMNS = [
    "max_keypoints",
    "k",
    "probe_budget_nodes",
    "sens_minus_random_retention",
    "sens_minus_affinity_retention",
    "sens_minus_random_accuracy",
    "sens_minus_affinity_accuracy",
    "sens_candidate_reduction",
    "affinity_candidate_reduction",
    "random_candidate_reduction",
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


def stable_seed(*parts: object) -> int:
    text = "::".join(str(part) for part in parts)
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)) % (2**32 - 1)


def feature_affinity(case) -> np.ndarray:
    return np.asarray(case.features0 @ case.features1.T, dtype=np.float64)


def gt_retained_count(mask: np.ndarray, matches0: Optional[np.ndarray]) -> Tuple[int, int]:
    if matches0 is None:
        return 0, 0
    retained = 0
    total = 0
    for src, tgt in enumerate(matches0):
        if int(tgt) < 0:
            continue
        total += 1
        if src < mask.shape[0] and int(tgt) < mask.shape[1] and bool(mask[src, int(tgt)]):
            retained += 1
    return retained, total


def evaluate_case(case, method: str, k: int, probe_budget_nodes: int) -> Dict[str, object]:
    affinity = feature_affinity(case)
    full_mask, _ = candidate_mask("full_matching", affinity, k=1, seed=0, probe_budget_nodes=probe_budget_nodes)
    full_assignment = assign_with_mask(affinity, full_mask)

    start = time.perf_counter()
    mask, sensitivity_mode = candidate_mask(
        method,
        affinity,
        k=max(1, int(k)),
        seed=stable_seed(case.pair_id, method, k, probe_budget_nodes),
        probe_budget_nodes=probe_budget_nodes,
    )
    assignment = assign_with_mask(affinity, mask)
    runtime_ms = (time.perf_counter() - start) * 1000.0

    gt = gt_metrics(assignment, case.matches0)
    retained, gt_total = gt_retained_count(mask, case.matches0)
    candidate_before = int(mask.shape[0] * mask.shape[1])
    candidate_after = int(mask.sum())
    return {
        "pair_id": case.pair_id,
        "method": method,
        "k": int(k),
        "probe_budget_nodes": int(probe_budget_nodes),
        "candidate_reduction": float(1.0 - candidate_after / max(1, candidate_before)),
        "match_retention": gt_retention(mask, case.matches0),
        "match_accuracy": gt["match_accuracy"],
        "agreement_with_full": assignment_agreement(full_assignment, assignment),
        "candidate_gt_retained": int(retained),
        "candidate_gt_total": int(gt_total),
        "runtime_ms": float(runtime_ms),
        "sensitivity_mode": sensitivity_mode,
        "feature_mode": case.feature_mode,
        "has_nan": bool(np.isnan(affinity).any()),
        "has_inf": bool(np.isinf(affinity).any()),
    }


def aggregate_rows(pair_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    groups = defaultdict(list)
    for row in pair_rows:
        groups[(row["max_keypoints"], row["k"], row["probe_budget_nodes"], row["method"])].append(row)

    out = []
    for (max_keypoints, k, probe_budget_nodes, method), group in sorted(groups.items()):
        gt_retained = int(sum(int(row["candidate_gt_retained"]) for row in group))
        gt_total = int(sum(int(row["candidate_gt_total"]) for row in group))
        out.append(
            {
                "max_keypoints": max_keypoints,
                "k": k,
                "probe_budget_nodes": probe_budget_nodes,
                "method": method,
                "num_pairs": len(group),
                "candidate_reduction": mean(row["candidate_reduction"] for row in group),
                "match_retention": mean(row["match_retention"] for row in group),
                "match_accuracy": mean(row["match_accuracy"] for row in group),
                "agreement_with_full": mean(row["agreement_with_full"] for row in group),
                "candidate_gt_retention": float(gt_retained / max(1, gt_total)),
                "runtime_ms": mean(row["runtime_ms"] for row in group),
                "has_nan": bool(any(bool(row["has_nan"]) for row in group)),
                "has_inf": bool(any(bool(row["has_inf"]) for row in group)),
            }
        )
    return out


def comparison_rows(result_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    indexed = {
        (int(row["max_keypoints"]), int(row["k"]), int(row["probe_budget_nodes"]), str(row["method"])): row
        for row in result_rows
    }
    settings = sorted(set((int(row["max_keypoints"]), int(row["k"]), int(row["probe_budget_nodes"])) for row in result_rows))
    out = []
    for max_keypoints, k, probe_budget_nodes in settings:
        sens = indexed.get((max_keypoints, k, probe_budget_nodes, "sensitivity_topk"))
        random = indexed.get((max_keypoints, k, probe_budget_nodes, "random_topk"))
        affinity = indexed.get((max_keypoints, k, probe_budget_nodes, "affinity_topk"))
        if sens is None or random is None or affinity is None:
            continue
        out.append(
            {
                "max_keypoints": max_keypoints,
                "k": k,
                "probe_budget_nodes": probe_budget_nodes,
                "sens_minus_random_retention": float(sens["match_retention"]) - float(random["match_retention"]),
                "sens_minus_affinity_retention": float(sens["match_retention"]) - float(affinity["match_retention"]),
                "sens_minus_random_accuracy": float(sens["match_accuracy"]) - float(random["match_accuracy"]),
                "sens_minus_affinity_accuracy": float(sens["match_accuracy"]) - float(affinity["match_accuracy"]),
                "sens_candidate_reduction": float(sens["candidate_reduction"]),
                "affinity_candidate_reduction": float(affinity["candidate_reduction"]),
                "random_candidate_reduction": float(random["candidate_reduction"]),
            }
        )
    return out


def best_row(rows: Sequence[Dict[str, object]], metric: str) -> Optional[Dict[str, object]]:
    candidates = [row for row in rows if row.get("method") == "sensitivity_topk"]
    if not candidates:
        return None
    return max(candidates, key=lambda row: float(row[metric]))


def write_report(
    path: str,
    command: str,
    descriptor_npz_dir: str,
    result_rows: Sequence[Dict[str, object]],
    comp_rows: Sequence[Dict[str, object]],
    pair_count: int,
    runtime_sec: float,
    original_source_modified: bool,
) -> None:
    sens_best_ret = best_row(result_rows, "match_retention")
    sens_best_acc = best_row(result_rows, "match_accuracy")
    reductions = [float(row["candidate_reduction"]) for row in result_rows if row["method"] != "full_matching"]
    runtimes = [float(row["runtime_ms"]) for row in result_rows]
    sens_beats_random_ret = all(float(row["sens_minus_random_retention"]) > 0.0 for row in comp_rows)
    sens_beats_random_acc = all(float(row["sens_minus_random_accuracy"]) > 0.0 for row in comp_rows)
    sens_vs_aff_ret = [float(row["sens_minus_affinity_retention"]) for row in comp_rows]
    sens_vs_aff_acc = [float(row["sens_minus_affinity_accuracy"]) for row in comp_rows]
    sens_aff_acc_wins = sum(1 for value in sens_vs_aff_acc if value >= 0.0)
    sens_aff_ret_wins = sum(1 for value in sens_vs_aff_ret if value >= 0.0)
    competitive_affinity = bool(
        sens_vs_aff_ret
        and sens_vs_aff_acc
        and min(sens_vs_aff_ret) >= -0.08
        and sens_aff_acc_wins >= max(1, len(sens_vs_aff_acc) // 2)
    )

    lines = [
        "# Stage 4E Descriptor-Based ScanNet-mini Ablation",
        "",
        "This is a descriptor-based controlled ScanNet-mini ablation, not a full ScanNet benchmark.",
        "",
        f"Command: `{command}`",
        "",
        f"Original GMTracker source files modified: {'yes' if original_source_modified else 'no'}.",
        "",
        f"Number of descriptor pairs: {pair_count}",
        f"Descriptor source: `{descriptor_npz_dir}`",
        "",
        "## Best Sensitivity Settings",
        "",
    ]
    if sens_best_ret:
        lines.append(
            "- Best by sensitivity_topk match retention: "
            f"max_keypoints={sens_best_ret['max_keypoints']}, k={sens_best_ret['k']}, "
            f"probe_budget_nodes={sens_best_ret['probe_budget_nodes']}, "
            f"retention={fmt(sens_best_ret['match_retention'])}, accuracy={fmt(sens_best_ret['match_accuracy'])}."
        )
    if sens_best_acc:
        lines.append(
            "- Best by sensitivity_topk match accuracy: "
            f"max_keypoints={sens_best_acc['max_keypoints']}, k={sens_best_acc['k']}, "
            f"probe_budget_nodes={sens_best_acc['probe_budget_nodes']}, "
            f"accuracy={fmt(sens_best_acc['match_accuracy'])}, retention={fmt(sens_best_acc['match_retention'])}."
        )
    lines.extend(
        [
            "",
            "## Stability Checks",
            "",
            f"- Sensitivity_topk consistently beats random_topk in retention: {str(sens_beats_random_ret).lower()}.",
            f"- Sensitivity_topk consistently beats random_topk in match accuracy: {str(sens_beats_random_acc).lower()}.",
            f"- Sensitivity_topk is competitive with affinity_topk: {str(competitive_affinity).lower()} "
            f"({sens_aff_ret_wins}/{len(sens_vs_aff_ret)} retention wins, {sens_aff_acc_wins}/{len(sens_vs_aff_acc)} accuracy wins).",
            f"- Sensitivity minus affinity retention range: {fmt(min(sens_vs_aff_ret))} to {fmt(max(sens_vs_aff_ret))}.",
            f"- Sensitivity minus affinity accuracy range: {fmt(min(sens_vs_aff_acc))} to {fmt(max(sens_vs_aff_acc))}.",
            f"- Candidate reduction range for pruned methods: {fmt(min(reductions))} to {fmt(max(reductions))}.",
            f"- Mean per-setting runtime range: {fmt(min(runtimes))} ms to {fmt(max(runtimes))} ms.",
            f"- End-to-end ablation runtime: {fmt(runtime_sec)} seconds.",
            "",
            "## Results",
            "",
            "| max keypoints | k | probe budget | method | pairs | reduction | retention | accuracy | agreement | candidate GT retention | runtime ms |",
            "| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result_rows:
        lines.append(
            f"| {row['max_keypoints']} | {row['k']} | {row['probe_budget_nodes']} | {row['method']} | "
            f"{row['num_pairs']} | {fmt(row['candidate_reduction'])} | {fmt(row['match_retention'])} | "
            f"{fmt(row['match_accuracy'])} | {fmt(row['agreement_with_full'])} | "
            f"{fmt(row['candidate_gt_retention'])} | {fmt(row['runtime_ms'])} |"
        )
    lines.extend(
        [
            "",
            "## Caveat",
            "",
            "- descriptor-based controlled ScanNet-mini ablation, not full ScanNet benchmark.",
            "- The existing 15 descriptor pairs were reused; no full ScanNet data was downloaded.",
            "- No SuperPoint, SuperGlue, GMatcher, or FGAP model was trained.",
        ]
    )
    write_text(path, "\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptor_npz_dir", required=True)
    parser.add_argument("--max_keypoints_values", nargs="+", type=int, default=[64, 128])
    parser.add_argument("--k_values", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--probe_budget_values", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--methods", nargs="+", default=["full_matching", "random_topk", "affinity_topk", "sensitivity_topk"])
    parser.add_argument("--output_dir", default=os.path.join("outputs", "fgap_stage4e_scannet_descriptor_ablation"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    start_all = time.perf_counter()
    ensure_dir(args.output_dir)
    command = "python " + " ".join(sys.argv)

    npz_files = sorted(
        os.path.join(args.descriptor_npz_dir, name)
        for name in os.listdir(args.descriptor_npz_dir)
        if name.endswith(".npz")
    )
    pair_rows: List[Dict[str, object]] = []
    load_failures: List[Dict[str, object]] = []
    descriptor_pair_ids = set()
    feature_modes = set()

    for max_keypoints in args.max_keypoints_values:
        cases = []
        for npz_path in npz_files:
            try:
                case = load_superglue_case(npz_path, max_keypoints=max_keypoints)
                cases.append(case)
                descriptor_pair_ids.add(case.pair_id)
                feature_modes.add(case.feature_mode)
            except Exception as exc:
                load_failures.append({"file": npz_path, "max_keypoints": max_keypoints, "error": repr(exc)})
        for k in args.k_values:
            for probe_budget_nodes in args.probe_budget_values:
                for case in cases:
                    for method in args.methods:
                        row = evaluate_case(case, method, k=k, probe_budget_nodes=probe_budget_nodes)
                        row["max_keypoints"] = int(max_keypoints)
                        pair_rows.append(row)

    result_rows = aggregate_rows(pair_rows)
    comp_rows = comparison_rows(result_rows)
    write_csv(os.path.join(args.output_dir, "ablation_results.csv"), RESULT_COLUMNS, result_rows)
    write_csv(os.path.join(args.output_dir, "ablation_comparison.csv"), COMPARISON_COLUMNS, comp_rows)

    runtime_sec = time.perf_counter() - start_all
    original_source_modified = False
    sens_best_ret = best_row(result_rows, "match_retention")
    sens_best_acc = best_row(result_rows, "match_accuracy")
    sens_beats_random_ret = all(float(row["sens_minus_random_retention"]) > 0.0 for row in comp_rows)
    sens_beats_random_acc = all(float(row["sens_minus_random_accuracy"]) > 0.0 for row in comp_rows)
    sens_minus_aff_ret = [float(row["sens_minus_affinity_retention"]) for row in comp_rows]
    sens_minus_aff_acc = [float(row["sens_minus_affinity_accuracy"]) for row in comp_rows]
    sens_aff_ret_wins = sum(1 for value in sens_minus_aff_ret if value >= 0.0)
    sens_aff_acc_wins = sum(1 for value in sens_minus_aff_acc if value >= 0.0)
    sensitivity_competitive_with_affinity = bool(
        sens_minus_aff_ret
        and sens_minus_aff_acc
        and min(sens_minus_aff_ret) >= -0.08
        and sens_aff_acc_wins >= max(1, len(sens_minus_aff_acc) // 2)
    )
    payload = {
        "command": command,
        "label": "descriptor-based controlled ScanNet-mini ablation",
        "not_full_scannet_benchmark": True,
        "descriptor_source": args.descriptor_npz_dir,
        "output_dir": args.output_dir,
        "num_descriptor_pairs": len(descriptor_pair_ids),
        "num_settings_evaluated": len(result_rows),
        "num_ablation_cells": len(set((row["max_keypoints"], row["k"], row["probe_budget_nodes"]) for row in result_rows)),
        "methods": args.methods,
        "max_keypoints_values": args.max_keypoints_values,
        "k_values": args.k_values,
        "probe_budget_values": args.probe_budget_values,
        "feature_modes": sorted(feature_modes),
        "has_nan": bool(any(bool(row["has_nan"]) for row in result_rows)),
        "has_inf": bool(any(bool(row["has_inf"]) for row in result_rows)),
        "nan_count": int(sum(bool(row["has_nan"]) for row in result_rows)),
        "inf_count": int(sum(bool(row["has_inf"]) for row in result_rows)),
        "best_sensitivity_by_match_retention": sens_best_ret,
        "best_sensitivity_by_match_accuracy": sens_best_acc,
        "sensitivity_consistently_beats_random_retention": bool(sens_beats_random_ret),
        "sensitivity_consistently_beats_random_accuracy": bool(sens_beats_random_acc),
        "sensitivity_competitive_with_affinity": sensitivity_competitive_with_affinity,
        "sensitivity_affinity_retention_wins": sens_aff_ret_wins,
        "sensitivity_affinity_accuracy_wins": sens_aff_acc_wins,
        "sensitivity_minus_affinity_retention_range": [min(sens_minus_aff_ret), max(sens_minus_aff_ret)] if sens_minus_aff_ret else [],
        "sensitivity_minus_affinity_accuracy_range": [min(sens_minus_aff_acc), max(sens_minus_aff_acc)] if sens_minus_aff_acc else [],
        "load_failures": load_failures,
        "runtime_sec": runtime_sec,
        "original_gmtracker_source_files_modified": original_source_modified,
        "caveat": "descriptor-based controlled ScanNet-mini ablation, not full ScanNet benchmark",
    }
    with open(os.path.join(args.output_dir, "stage4e_ablation_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, indent=2)
    write_report(
        os.path.join(args.output_dir, "stage4e_ablation_report.md"),
        command=command,
        descriptor_npz_dir=args.descriptor_npz_dir,
        result_rows=result_rows,
        comp_rows=comp_rows,
        pair_count=len(descriptor_pair_ids),
        runtime_sec=runtime_sec,
        original_source_modified=original_source_modified,
    )

    ok = (
        len(descriptor_pair_ids) >= 15
        and not payload["has_nan"]
        and not payload["has_inf"]
        and (sens_beats_random_ret or sens_beats_random_acc)
        and min(float(row["candidate_reduction"]) for row in result_rows if row["method"] != "full_matching") > 0.9
    )
    print(
        json.dumps(
            json_safe(
                {
                    "status": "ok" if ok else "check_failed",
                    "descriptor_pairs": len(descriptor_pair_ids),
                    "settings_evaluated": len(result_rows),
                    "ablation_cells": payload["num_ablation_cells"],
                    "has_nan": payload["has_nan"],
                    "has_inf": payload["has_inf"],
                    "best_sensitivity_by_match_retention": sens_best_ret,
                    "best_sensitivity_by_match_accuracy": sens_best_acc,
                    "output_dir": args.output_dir,
                }
            ),
            indent=2,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
