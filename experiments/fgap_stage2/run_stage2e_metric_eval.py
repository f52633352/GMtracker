import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage1.candidate_pruning import assignment_subset_of_candidates
from experiments.fgap_stage2.fgap_tracking_adapter import (
    SmokeTrackManager,
    baseline_full_gm_matches,
    identity_purity_and_switches,
)
from experiments.fgap_stage2.mot_style_metrics import (
    REQUESTED_METRICS,
    aggregate_metric_rows,
    evaluate_mot_style,
    select_gt_file,
    write_gt_subset,
)
from experiments.fgap_stage2.repair_diagnostics import (
    assign_with_feasibility_aware_mask,
    build_strategy_mask,
    prepare_fgap_context,
    source_to_track_matches,
)
from experiments.fgap_stage2.run_stage2a_pairwise import (
    MOVING_SEQUENCES,
    STATIC_SEQUENCES,
    _checkpoint_has_params,
    _default_moving_checkpoint,
    _default_static_checkpoint,
    _json_safe,
)
from experiments.fgap_stage2.tracking_smoke_dataset import SmokeDetection, load_sequence_detections


METRIC_COLUMNS = [
    "method",
    "sequence",
    "frames_evaluated",
    "MOTA",
    "MOTP",
    "IDF1",
    "IDP",
    "IDR",
    "mostly_tracked",
    "mostly_lost",
    "false_positives",
    "misses",
    "id_switches",
    "fragmentations",
    "precision",
    "recall",
]

PRUNING_COLUMNS = [
    "method",
    "sequence",
    "frames_processed",
    "mean_candidate_reduction_ratio",
    "mean_component_cost_reduction_ratio",
    "invariant_pass_rate",
    "strict_assignment_subset_rate",
    "repair_frame_rate",
    "nan_count",
    "inf_count",
    "baseline_agreement",
    "total_tracks_created",
    "total_output_rows",
    "mean_track_identity_purity",
    "approximate_id_switch_count",
]


def _write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: Iterable[float]) -> float:
    values = [float(value) for value in values]
    return float(np.mean(values)) if values else 0.0


def _select_checkpoint(args: argparse.Namespace, sequence: str) -> Optional[str]:
    if args.checkpoint_policy != "sequence_aware":
        return args.checkpoint_dir
    if sequence in STATIC_SEQUENCES:
        return args.static_checkpoint_dir or _default_static_checkpoint()
    if sequence in MOVING_SEQUENCES:
        return args.moving_checkpoint_dir or _default_moving_checkpoint()
    return args.checkpoint_dir


def _write_mot_like(path: str, rows: Sequence[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                f"{int(row['frame'])},{int(row['track_id'])},{float(row['bbox_x']):.2f},{float(row['bbox_y']):.2f},"
                f"{float(row['bbox_w']):.2f},{float(row['bbox_h']):.2f},1,-1,-1,-1\n"
            )


def _track_rows(sequence: str, method: str, frame: int, manager: SmokeTrackManager) -> List[Dict[str, object]]:
    rows = []
    for track in manager.active_tracks():
        if track.time_since_update != 0:
            continue
        x, y, w, h = [float(v) for v in track.tlwh]
        rows.append(
            {
                "sequence": sequence,
                "method": method,
                "frame": frame,
                "track_id": track.track_id,
                "bbox_x": x,
                "bbox_y": y,
                "bbox_w": w,
                "bbox_h": h,
                "assigned_gt_id": track.last_gt_id,
                "time_since_update": track.time_since_update,
                "track_age": track.age,
                "track_hits": track.hits,
            }
        )
    return rows


def _agreement(a: Sequence[Tuple[int, int]], b: Sequence[Tuple[int, int]]) -> float:
    set_a = set((int(x), int(y)) for x, y in a)
    set_b = set((int(x), int(y)) for x, y in b)
    denom = max(1, len(set_a | set_b))
    return float(len(set_a & set_b) / denom)


def _run_sequence_method(
    sequence: str,
    method: str,
    frames: Sequence[int],
    detections_by_frame: Dict[int, List[SmokeDetection]],
    checkpoint_dir: str,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    manager = SmokeTrackManager(max_age=args.max_age, n_init=args.n_init)
    output_rows: List[Dict[str, object]] = []
    frame_stats: List[Dict[str, object]] = []

    for frame in frames:
        detections = detections_by_frame.get(frame, [])
        manager.predict()
        tracks = manager.active_tracks()
        baseline_matches, _ = baseline_full_gm_matches(tracks, detections, checkpoint_dir, reid_thr=args.reid_thr)

        stats = {
            "candidate_reduction_ratio": 0.0,
            "component_cost_reduction_ratio": 0.0,
            "invariant_passed": True,
            "assignment_subset_of_candidates": True,
            "repair_used": False,
            "has_nan": False,
            "has_inf": False,
            "baseline_agreement": 1.0,
        }
        matches = baseline_matches

        if method == "fgap_strict_sensitivity_topk_fixed":
            context = prepare_fgap_context(tracks, detections, checkpoint_dir, args.operator, args.reid_thr)
            if context is not None:
                mask, _ = build_strategy_mask(args.strategy, context, args.fgap_k, min_degree=2, max_k=args.fgap_k)
                source_assignments, component_rows, repair_count, _ = assign_with_feasibility_aware_mask(context, mask)
                matches = source_to_track_matches(source_assignments, context.swapped, len(tracks), len(detections))
                baseline_source = [(int(src), int(tgt)) for src, tgt in context.baseline_result.assignment]
                subset = assignment_subset_of_candidates(np.asarray(source_assignments, dtype=np.int64), mask)
                full_cost = float((mask.shape[0] ** 3) * (mask.shape[1] ** 3)) if mask.size else 1.0
                comp_cost = 0.0
                for row in component_rows:
                    comp_cost += float((int(row["n_tracks_component"]) ** 3) * (int(row["n_detections_component"]) ** 3))
                stats.update(
                    {
                        "candidate_reduction_ratio": float(1.0 - int(mask.sum()) / max(1, mask.shape[0] * mask.shape[1])),
                        "component_cost_reduction_ratio": float(1.0 - comp_cost / full_cost) if full_cost > 0 else 0.0,
                        "invariant_passed": bool(subset and not context.has_nan and not context.has_inf),
                        "assignment_subset_of_candidates": bool(subset),
                        "repair_used": bool(repair_count),
                        "has_nan": bool(context.has_nan),
                        "has_inf": bool(context.has_inf),
                        "baseline_agreement": _agreement(matches, context.baseline_matches),
                    }
                )

        unmatched_tracks, unmatched_dets = manager.apply_matches(detections, matches)
        frame_stats.append(stats)
        output_rows.extend(_track_rows(sequence, method, int(frame), manager))

    purity, switches = identity_purity_and_switches(manager.all_tracks)
    summary = {
        "method": method,
        "sequence": sequence,
        "frames_processed": len(frames),
        "mean_candidate_reduction_ratio": _mean(row["candidate_reduction_ratio"] for row in frame_stats),
        "mean_component_cost_reduction_ratio": _mean(row["component_cost_reduction_ratio"] for row in frame_stats),
        "invariant_pass_rate": _mean(1.0 if row["invariant_passed"] else 0.0 for row in frame_stats),
        "strict_assignment_subset_rate": _mean(1.0 if row["assignment_subset_of_candidates"] else 0.0 for row in frame_stats),
        "repair_frame_rate": _mean(1.0 if row["repair_used"] else 0.0 for row in frame_stats),
        "nan_count": int(sum(bool(row["has_nan"]) for row in frame_stats)),
        "inf_count": int(sum(bool(row["has_inf"]) for row in frame_stats)),
        "baseline_agreement": _mean(row["baseline_agreement"] for row in frame_stats),
        "total_tracks_created": manager.total_created,
        "total_output_rows": len(output_rows),
        "mean_track_identity_purity": purity,
        "approximate_id_switch_count": switches,
    }
    return output_rows, summary


def _metric_row(method: str, sequence: str, metrics: Dict[str, float]) -> Dict[str, object]:
    return {
        "method": method,
        "sequence": sequence,
        "frames_evaluated": metrics["frames_evaluated"],
        "MOTA": metrics["mota"],
        "MOTP": metrics["motp"],
        "IDF1": metrics["idf1"],
        "IDP": metrics["idp"],
        "IDR": metrics["idr"],
        "mostly_tracked": metrics["mostly_tracked"],
        "mostly_lost": metrics["mostly_lost"],
        "false_positives": metrics["num_false_positives"],
        "misses": metrics["num_misses"],
        "id_switches": metrics["num_switches"],
        "fragmentations": metrics["num_fragmentations"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
    }


def _comparison_rows(metric_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    by_seq = defaultdict(dict)
    for row in metric_rows:
        by_seq[row["sequence"]][row["method"]] = row
    rows = []
    for sequence, methods in sorted(by_seq.items()):
        base = methods.get("baseline_full_gm_adapter")
        fgap = methods.get("fgap_strict_sensitivity_topk_fixed")
        if not base or not fgap:
            continue
        for metric in METRIC_COLUMNS[2:]:
            baseline_value = float(base[metric])
            fgap_value = float(fgap[metric])
            delta = fgap_value - baseline_value
            if metric in {"MOTP", "false_positives", "misses", "id_switches", "fragmentations", "mostly_lost"}:
                interpretation = "lower_is_better"
            else:
                interpretation = "higher_is_better"
            rows.append(
                {
                    "sequence": sequence,
                    "metric": metric,
                    "baseline_value": baseline_value,
                    "fgap_value": fgap_value,
                    "delta_fgap_minus_baseline": delta,
                    "interpretation": interpretation,
                }
            )
    return rows


def _comparison_delta(comparison_rows: Sequence[Dict[str, object]], sequence: str, metric: str) -> Optional[float]:
    for row in comparison_rows:
        if row["sequence"] == sequence and row["metric"] == metric:
            return float(row["delta_fgap_minus_baseline"])
    return None


def _comparison_baseline(comparison_rows: Sequence[Dict[str, object]], sequence: str, metric: str) -> Optional[float]:
    for row in comparison_rows:
        if row["sequence"] == sequence and row["metric"] == metric:
            return float(row["baseline_value"])
    return None


def _metric_direction(delta: float, higher_is_better: bool, eps: float = 1e-9) -> str:
    if abs(delta) <= eps:
        return "tied"
    improved = delta > 0 if higher_is_better else delta < 0
    return "improved" if improved else "worsened"


def _weighted_mean(rows: Sequence[Dict[str, object]], field: str) -> float:
    total_weight = float(sum(float(row.get("frames_processed", 0.0)) for row in rows))
    if total_weight <= 0:
        return 0.0
    return float(
        sum(float(row.get(field, 0.0)) * float(row.get("frames_processed", 0.0)) for row in rows) / total_weight
    )


def _aggregate_pruning_rows(pruning_rows: Sequence[Dict[str, object]], methods: Sequence[str]) -> List[Dict[str, object]]:
    rows = list(pruning_rows)
    for method in methods:
        method_rows = [row for row in pruning_rows if row["method"] == method and row["sequence"] != "OVERALL"]
        if not method_rows:
            continue
        rows.append(
            {
                "method": method,
                "sequence": "OVERALL",
                "frames_processed": int(sum(int(row["frames_processed"]) for row in method_rows)),
                "mean_candidate_reduction_ratio": _weighted_mean(method_rows, "mean_candidate_reduction_ratio"),
                "mean_component_cost_reduction_ratio": _weighted_mean(method_rows, "mean_component_cost_reduction_ratio"),
                "invariant_pass_rate": _weighted_mean(method_rows, "invariant_pass_rate"),
                "strict_assignment_subset_rate": _weighted_mean(method_rows, "strict_assignment_subset_rate"),
                "repair_frame_rate": _weighted_mean(method_rows, "repair_frame_rate"),
                "nan_count": int(sum(int(row["nan_count"]) for row in method_rows)),
                "inf_count": int(sum(int(row["inf_count"]) for row in method_rows)),
                "baseline_agreement": _weighted_mean(method_rows, "baseline_agreement"),
                "total_tracks_created": int(sum(int(row["total_tracks_created"]) for row in method_rows)),
                "total_output_rows": int(sum(int(row["total_output_rows"]) for row in method_rows)),
                "mean_track_identity_purity": _weighted_mean(method_rows, "mean_track_identity_purity"),
                "approximate_id_switch_count": int(sum(int(row["approximate_id_switch_count"]) for row in method_rows)),
            }
        )
    return rows


def _write_report(
    path: str,
    args: argparse.Namespace,
    command: str,
    gt_infos: Dict[str, Dict[str, object]],
    checkpoint_dirs: Dict[str, str],
    metric_rows: Sequence[Dict[str, object]],
    comparison_rows: Sequence[Dict[str, object]],
    pruning_rows: Sequence[Dict[str, object]],
) -> None:
    stage2f = "stage2f" in os.path.basename(os.path.normpath(args.output_dir)).lower()
    fgap_pruning = [
        row
        for row in pruning_rows
        if row["method"] == "fgap_strict_sensitivity_topk_fixed" and row["sequence"] != "OVERALL"
    ]
    ready = (
        all(float(row["invariant_pass_rate"]) == 1.0 for row in fgap_pruning)
        and all(float(row["strict_assignment_subset_rate"]) == 1.0 for row in fgap_pruning)
        and all(int(row["nan_count"]) == 0 and int(row["inf_count"]) == 0 for row in fgap_pruning)
        and all(float(row["repair_frame_rate"]) <= 0.05 for row in fgap_pruning)
        and _mean(row["mean_candidate_reduction_ratio"] for row in fgap_pruning) > 0.30
    )
    overall_mota_delta = _comparison_delta(comparison_rows, "OVERALL", "MOTA")
    overall_idf1_delta = _comparison_delta(comparison_rows, "OVERALL", "IDF1")
    overall_switch_delta = _comparison_delta(comparison_rows, "OVERALL", "id_switches")
    baseline_switches = _comparison_baseline(comparison_rows, "OVERALL", "id_switches")
    if stage2f and overall_mota_delta is not None and overall_idf1_delta is not None and overall_switch_delta is not None:
        switch_bound = max(5.0, 0.5 * float(baseline_switches or 0.0))
        ready = ready and overall_mota_delta >= -0.02 and overall_idf1_delta >= -0.03 and overall_switch_delta <= switch_bound
    title = (
        "# Stage 2F Larger Controlled MOT-Style Metric Evaluation"
        if stage2f
        else "# Stage 2E Controlled MOT-Style Metric Evaluation"
    )
    ready_label = "ready_for_stage3_paper_tables" if stage2f else "ready_for_stage2F_larger_metric_eval"
    lines = [
        title,
        "",
        f"Command: `{command}`",
        f"Runtime reduction: {args.runtime_reduction_note}.",
        "Original GMTracker source files modified: no.",
        "Tracker backend: `minimal_experimental_track_manager` with `baseline_full_gm_adapter` and feasibility-aware FGAP strict assignment.",
        "",
        "## Data",
        "",
        f"- MOT root: `{args.mot_root}`",
        f"- NPY root: `{args.npy_root}`",
        f"- Sequences: `{', '.join(args.sequences)}`",
    ]
    for sequence, info in gt_infos.items():
        lines.append(f"- `{sequence}` GT: `{info['source_gt']}`; filter: {info['filter']}; kept rows: {info['kept_rows']}")
    lines.extend(["", "## Checkpoints", ""])
    for sequence, checkpoint_dir in checkpoint_dirs.items():
        lines.append(f"- `{sequence}`: `{checkpoint_dir}`")
    lines.extend(["", "## Metric Results", ""])
    lines.append("| method | sequence | frames | MOTA | MOTP | IDF1 | IDP | IDR | FP | misses | switches | precision | recall |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in metric_rows:
        lines.append(
            f"| {row['method']} | {row['sequence']} | {float(row['frames_evaluated']):.0f} | {float(row['MOTA']):.4f} | "
            f"{float(row['MOTP']):.4f} | {float(row['IDF1']):.4f} | {float(row['IDP']):.4f} | "
            f"{float(row['IDR']):.4f} | {float(row['false_positives']):.0f} | {float(row['misses']):.0f} | "
            f"{float(row['id_switches']):.0f} | {float(row['precision']):.4f} | {float(row['recall']):.4f} |"
        )
    lines.extend(["", "## FGAP Minus Baseline", ""])
    lines.append("| sequence | metric | baseline | fgap | delta | interpretation |")
    lines.append("| --- | --- | ---: | ---: | ---: | --- |")
    for row in comparison_rows:
        lines.append(
            f"| {row['sequence']} | {row['metric']} | {float(row['baseline_value']):.4f} | "
            f"{float(row['fgap_value']):.4f} | {float(row['delta_fgap_minus_baseline']):.4f} | {row['interpretation']} |"
        )
    lines.extend(["", "## Per-Sequence Conclusion", ""])
    lines.append("| sequence | MOTA | IDF1 | switches |")
    lines.append("| --- | --- | --- | --- |")
    sequences = sorted({row["sequence"] for row in comparison_rows if row["sequence"] != "OVERALL"})
    for sequence in sequences + (["OVERALL"] if any(row["sequence"] == "OVERALL" for row in comparison_rows) else []):
        mota_delta = _comparison_delta(comparison_rows, sequence, "MOTA") or 0.0
        idf1_delta = _comparison_delta(comparison_rows, sequence, "IDF1") or 0.0
        switch_delta = _comparison_delta(comparison_rows, sequence, "id_switches") or 0.0
        lines.append(
            f"| {sequence} | {_metric_direction(mota_delta, True)} ({mota_delta:+.4f}) | "
            f"{_metric_direction(idf1_delta, True)} ({idf1_delta:+.4f}) | "
            f"{_metric_direction(switch_delta, False)} ({switch_delta:+.0f}) |"
        )
    lines.extend(["", "## Pruning Stats", ""])
    lines.append("| method | sequence | frames | cand red | cost red | invariant | subset | repair rate | NaN/Inf | agreement | outputs |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |")
    for row in pruning_rows:
        lines.append(
            f"| {row['method']} | {row['sequence']} | {row['frames_processed']} | "
            f"{float(row['mean_candidate_reduction_ratio']):.4f} | {float(row['mean_component_cost_reduction_ratio']):.4f} | "
            f"{float(row['invariant_pass_rate']):.4f} | {float(row['strict_assignment_subset_rate']):.4f} | "
            f"{float(row['repair_frame_rate']):.4f} | {row['nan_count']}/{row['inf_count']} | "
            f"{float(row['baseline_agreement']):.4f} | {row['total_output_rows']} |"
        )
    lines.extend(
        [
            "",
            "## Caveat",
            "",
            "This is a controlled internal MOT-style evaluation using labeled GT feature files and an experimental/minimal tracker path. It is not an official MOTChallenge benchmark result.",
            "",
            "## Conclusion",
            "",
            f"{ready_label}: {str(ready).lower()}",
            "Recommended claim: controlled internal efficiency-preservation result, not an official MOTChallenge benchmark claim.",
        ]
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2E controlled internal MOT-style metric evaluation.")
    parser.add_argument("--mot_root", default="D:\\coding\\C\\MOT17\\train")
    parser.add_argument("--npy_root", default="npytrain_gt")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-05", "MOT17-09"])
    parser.add_argument("--max_frames", type=int, default=50)
    parser.add_argument("--max_age", type=int, default=100)
    parser.add_argument("--n_init", type=int, default=1)
    parser.add_argument("--fgap_k", type=int, default=2)
    parser.add_argument("--operator", default="mean_mask")
    parser.add_argument("--geometry_mode", choices=["ones"], default="ones")
    parser.add_argument("--reid_thr", type=float, default=-1.1)
    parser.add_argument("--checkpoint_policy", choices=["sequence_aware", "single"], default="sequence_aware")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    parser.add_argument("--strategy", default="sensitivity_topk_fixed")
    parser.add_argument("--methods", nargs="+", default=["baseline_full_gm_adapter", "fgap_strict_sensitivity_topk_fixed"])
    parser.add_argument("--output_dir", default="outputs/fgap_stage2e_metric_eval")
    parser.add_argument("--runtime_reduction_note", default="none")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    result_root = os.path.join(args.output_dir, "results")
    gt_root = os.path.join(args.output_dir, "gt")
    checkpoint_dirs: Dict[str, str] = {}
    gt_infos: Dict[str, Dict[str, object]] = {}
    pruning_rows: List[Dict[str, object]] = []
    metric_rows: List[Dict[str, object]] = []

    for sequence in args.sequences:
        checkpoint_dir = _select_checkpoint(args, sequence)
        if not _checkpoint_has_params(checkpoint_dir):
            raise RuntimeError(f"Missing checkpoint for {sequence}: {checkpoint_dir}")
        checkpoint_dirs[sequence] = checkpoint_dir
        detections_by_frame = load_sequence_detections(args.npy_root, sequence, min_confidence=0.0)
        frames = sorted(detections_by_frame.keys())[: args.max_frames]
        source_gt = select_gt_file(args.mot_root, sequence)
        subset_gt = os.path.join(gt_root, sequence, "gt", "gt.txt")
        gt_infos[sequence] = write_gt_subset(source_gt, subset_gt, frames, keep_marked_only=True, pedestrian_classes=(1,))

        for method in args.methods:
            rows, pruning = _run_sequence_method(sequence, method, frames, detections_by_frame, checkpoint_dir, args)
            result_path = os.path.join(result_root, method, f"{sequence}.txt")
            _write_mot_like(result_path, rows)
            pruning_rows.append(pruning)
            metrics = evaluate_mot_style(subset_gt, result_path, frames=frames)
            metric_rows.append(_metric_row(method, sequence, metrics))

    for method in args.methods:
        method_rows = [row for row in metric_rows if row["method"] == method and row["sequence"] != "OVERALL"]
        aggregate = aggregate_metric_rows([
            {
                "frames_evaluated": row["frames_evaluated"],
                "mota": row["MOTA"],
                "motp": row["MOTP"],
                "idf1": row["IDF1"],
                "idp": row["IDP"],
                "idr": row["IDR"],
                "mostly_tracked": row["mostly_tracked"],
                "mostly_lost": row["mostly_lost"],
                "num_false_positives": row["false_positives"],
                "num_misses": row["misses"],
                "num_switches": row["id_switches"],
                "num_fragmentations": row["fragmentations"],
                "precision": row["precision"],
                "recall": row["recall"],
            }
            for row in method_rows
        ])
        metric_rows.append(_metric_row(method, "OVERALL", aggregate))

    comparison_rows = _comparison_rows(metric_rows)
    _write_csv(os.path.join(args.output_dir, "metric_results.csv"), METRIC_COLUMNS, metric_rows)
    _write_csv(
        os.path.join(args.output_dir, "metric_comparison.csv"),
        ["sequence", "metric", "baseline_value", "fgap_value", "delta_fgap_minus_baseline", "interpretation"],
        comparison_rows,
    )
    pruning_rows_with_overall = _aggregate_pruning_rows(pruning_rows, args.methods)
    _write_csv(os.path.join(args.output_dir, "pruning_tracking_summary.csv"), PRUNING_COLUMNS, pruning_rows_with_overall)
    stage_prefix = "stage2f" if "stage2f" in os.path.basename(os.path.normpath(args.output_dir)).lower() else "stage2e"
    payload = {
        "command": "python " + " ".join(sys.argv),
        "gt_infos": gt_infos,
        "checkpoint_dirs": checkpoint_dirs,
        "metric_results": metric_rows,
        "metric_comparison": comparison_rows,
        "pruning_tracking_summary": pruning_rows_with_overall,
        "runtime_reduction_note": args.runtime_reduction_note,
        "original_gmtracker_source_modified": False,
        "caveat": "controlled internal MOT-style evaluation, not official MOTChallenge benchmark",
    }
    with open(os.path.join(args.output_dir, f"{stage_prefix}_metric_eval_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2)
    _write_report(
        os.path.join(args.output_dir, f"{stage_prefix}_metric_eval_report.md"),
        args,
        "python " + " ".join(sys.argv),
        gt_infos,
        checkpoint_dirs,
        metric_rows,
        comparison_rows,
        pruning_rows_with_overall,
    )
    print(json.dumps(_json_safe({"metric_rows": len(metric_rows), "comparison_rows": len(comparison_rows)}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
