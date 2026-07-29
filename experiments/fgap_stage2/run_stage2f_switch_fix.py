import argparse
import csv
import json
import os
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage2.fgap_tracking_adapter import (
    SmokeTrackManager,
    baseline_full_gm_matches,
    identity_purity_and_switches,
)
from experiments.fgap_stage2.mot_style_metrics import (
    aggregate_metric_rows,
    evaluate_mot_style,
    select_gt_file,
    write_gt_subset,
)
from experiments.fgap_stage2.repair_diagnostics import prepare_fgap_context
from experiments.fgap_stage2.run_stage2a_pairwise import (
    MOVING_SEQUENCES,
    STATIC_SEQUENCES,
    _checkpoint_has_params,
    _default_moving_checkpoint,
    _default_static_checkpoint,
    _json_safe,
)
from experiments.fgap_stage2.switch_regression_diagnostics import run_switch_fix_strategy
from experiments.fgap_stage2.tracking_smoke_dataset import SmokeDetection, load_sequence_detections


METRIC_COLUMNS = [
    "strategy",
    "sequence",
    "MOTA",
    "IDF1",
    "IDP",
    "IDR",
    "precision",
    "recall",
    "FP",
    "misses",
    "switches",
    "fragmentations",
    "frames_evaluated",
]

COMPARISON_COLUMNS = [
    "sequence",
    "strategy",
    "baseline_MOTA",
    "strategy_MOTA",
    "delta_MOTA",
    "baseline_IDF1",
    "strategy_IDF1",
    "delta_IDF1",
    "baseline_switches",
    "strategy_switches",
    "delta_switches",
    "baseline_misses",
    "strategy_misses",
    "delta_misses",
    "interpretation",
]

PRUNING_COLUMNS = [
    "strategy",
    "sequence",
    "candidate_reduction_ratio",
    "component_cost_reduction_ratio",
    "invariant_pass_rate",
    "strict_assignment_subset_rate",
    "repair_frame_rate",
    "fallback_frame_rate",
    "mean_final_k",
    "NaN_count",
    "Inf_count",
    "baseline_agreement",
]

DIAGNOSTIC_COLUMNS = [
    "sequence",
    "frame",
    "strategy",
    "baseline_active_tracks",
    "fgap_active_tracks",
    "baseline_matches",
    "fgap_matches",
    "match_diff_count",
    "baseline_output_count",
    "fgap_output_count",
    "candidate_reduction_ratio",
    "component_cost_reduction_ratio",
    "baseline_agreement",
    "invariant_passed",
    "assignment_subset_of_candidates",
    "repair_used",
    "fallback_used",
    "fallback_reason",
    "final_k",
    "has_nan",
    "has_inf",
    "mean_B_top1_top2_margin",
    "min_B_top1_top2_margin",
    "mean_score_confidence_margin",
    "min_score_confidence_margin",
    "component_count",
    "rectangular_component_count",
    "max_component_size",
    "low_margin_flag",
    "high_fragmentation_flag",
    "fgap_switch_event_count",
    "baseline_switch_event_count",
    "switch_delta",
    "diagnostic_note",
]

SELECTION_COLUMNS = [
    "strategy",
    "fixes_MOT17_10_switch_regression",
    "delta_IDF1_on_MOT17_10",
    "delta_MOTA_on_MOT17_10",
    "delta_switches_on_MOT17_10",
    "candidate_reduction_ratio",
    "fallback_frame_rate",
    "recommended_for_validation",
    "reason",
]


def _write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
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


def _track_rows(sequence: str, strategy: str, frame: int, manager: SmokeTrackManager) -> List[Dict[str, object]]:
    rows = []
    for track in manager.active_tracks():
        if track.time_since_update != 0:
            continue
        x, y, w, h = [float(v) for v in track.tlwh]
        rows.append(
            {
                "sequence": sequence,
                "strategy": strategy,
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


def _match_diff_count(a: Sequence[Tuple[int, int]], b: Sequence[Tuple[int, int]]) -> int:
    return int(len(set((int(x), int(y)) for x, y in a) ^ set((int(x), int(y)) for x, y in b)))


def _run_sequence_strategy(
    sequence: str,
    strategy: str,
    frames: Sequence[int],
    detections_by_frame: Dict[int, List[SmokeDetection]],
    checkpoint_dir: str,
    args: argparse.Namespace,
    baseline_frame_info: Optional[Dict[int, Dict[str, object]]] = None,
) -> Tuple[List[Dict[str, object]], Dict[str, object], Dict[int, Dict[str, object]], List[Dict[str, object]]]:
    manager = SmokeTrackManager(max_age=args.max_age, n_init=args.n_init)
    output_rows: List[Dict[str, object]] = []
    frame_stats: List[Dict[str, object]] = []
    frame_info: Dict[int, Dict[str, object]] = {}
    diagnostic_rows: List[Dict[str, object]] = []

    for frame in frames:
        detections = detections_by_frame.get(frame, [])
        manager.predict()
        tracks = manager.active_tracks()
        active_before = len(tracks)
        switch_before = sum(int(track.id_switches) for track in manager.all_tracks)

        if strategy == "baseline_full_gm_adapter":
            matches, meta = baseline_full_gm_matches(tracks, detections, checkpoint_dir, reid_thr=args.reid_thr)
            stats = {
                "candidate_reduction_ratio": 0.0,
                "component_cost_reduction_ratio": 0.0,
                "invariant_passed": bool(meta["invariant_passed"]),
                "assignment_subset_of_candidates": bool(meta["assignment_subset_of_candidates"]),
                "repair_used": False,
                "fallback_used": False,
                "final_k": args.base_k,
                "has_nan": bool(meta["has_nan"]),
                "has_inf": bool(meta["has_inf"]),
                "baseline_agreement": 1.0,
            }
            diag = {}
        else:
            context = prepare_fgap_context(tracks, detections, checkpoint_dir, args.operator, args.reid_thr)
            assignment = run_switch_fix_strategy(
                strategy,
                context,
                len(tracks),
                len(detections),
                args.base_k,
                args.max_k,
                args.low_margin_threshold,
                args.low_score_margin_threshold,
                args.max_singleton_ratio,
                args.max_rectangular_component_ratio,
            )
            matches = assignment.matches
            stats = {
                "candidate_reduction_ratio": assignment.candidate_reduction_ratio,
                "component_cost_reduction_ratio": assignment.component_cost_reduction_ratio,
                "invariant_passed": assignment.invariant_passed,
                "assignment_subset_of_candidates": assignment.assignment_subset_of_candidates,
                "repair_used": bool(assignment.repair_count),
                "fallback_used": assignment.fallback_used,
                "fallback_reason": assignment.fallback_reason,
                "final_k": assignment.final_k,
                "has_nan": assignment.has_nan,
                "has_inf": assignment.has_inf,
                "baseline_agreement": assignment.baseline_agreement,
            }
            diag = assignment.diagnostics

        manager.apply_matches(detections, matches)
        switch_after = sum(int(track.id_switches) for track in manager.all_tracks)
        switch_events = int(switch_after - switch_before)
        rows = _track_rows(sequence, strategy, int(frame), manager)
        output_rows.extend(rows)
        frame_stats.append(stats)
        frame_info[int(frame)] = {
            "active_tracks": active_before,
            "matches": len(matches),
            "output_count": len(rows),
            "switch_events": switch_events,
            "matches_list": [(int(a), int(b)) for a, b in matches],
        }

        if strategy != "baseline_full_gm_adapter":
            base = baseline_frame_info.get(int(frame), {}) if baseline_frame_info else {}
            match_diff = _match_diff_count(matches, base.get("matches_list", []))
            switch_delta = switch_events - int(base.get("switch_events", 0))
            note_parts = []
            if switch_delta > 0:
                note_parts.append("switch_delta_positive")
            if float(stats["baseline_agreement"]) < 1.0:
                note_parts.append("agreement_below_one")
            if bool(stats.get("fallback_used", False)):
                note_parts.append("fallback_triggered")
            if int(stats["final_k"]) != int(args.base_k):
                note_parts.append("adaptive_k_changed")
            if bool(diag.get("low_margin_flag", False)):
                note_parts.append("low_margin")
            if match_diff > 0:
                note_parts.append("baseline_output_diff")
            if note_parts:
                diagnostic_rows.append(
                    {
                        "sequence": sequence,
                        "frame": int(frame),
                        "strategy": strategy,
                        "baseline_active_tracks": base.get("active_tracks", 0),
                        "fgap_active_tracks": active_before,
                        "baseline_matches": base.get("matches", 0),
                        "fgap_matches": len(matches),
                        "match_diff_count": match_diff,
                        "baseline_output_count": base.get("output_count", 0),
                        "fgap_output_count": len(rows),
                        "candidate_reduction_ratio": stats["candidate_reduction_ratio"],
                        "component_cost_reduction_ratio": stats["component_cost_reduction_ratio"],
                        "baseline_agreement": stats["baseline_agreement"],
                        "invariant_passed": stats["invariant_passed"],
                        "assignment_subset_of_candidates": stats["assignment_subset_of_candidates"],
                        "repair_used": stats["repair_used"],
                        "fallback_used": stats.get("fallback_used", False),
                        "fallback_reason": stats.get("fallback_reason", ""),
                        "final_k": stats["final_k"],
                        "has_nan": stats["has_nan"],
                        "has_inf": stats["has_inf"],
                        "mean_B_top1_top2_margin": diag.get("mean_B_top1_top2_margin", ""),
                        "min_B_top1_top2_margin": diag.get("min_B_top1_top2_margin", ""),
                        "mean_score_confidence_margin": diag.get("mean_score_confidence_margin", ""),
                        "min_score_confidence_margin": diag.get("min_score_confidence_margin", ""),
                        "component_count": diag.get("component_count", ""),
                        "rectangular_component_count": diag.get("rectangular_component_count", ""),
                        "max_component_size": diag.get("max_component_size", ""),
                        "low_margin_flag": diag.get("low_margin_flag", False),
                        "high_fragmentation_flag": diag.get("high_fragmentation_flag", False),
                        "fgap_switch_event_count": switch_events,
                        "baseline_switch_event_count": int(base.get("switch_events", 0)),
                        "switch_delta": switch_delta,
                        "diagnostic_note": ";".join(note_parts),
                    }
                )

    purity, switches = identity_purity_and_switches(manager.all_tracks)
    summary = {
        "strategy": strategy,
        "sequence": sequence,
        "candidate_reduction_ratio": _mean(row["candidate_reduction_ratio"] for row in frame_stats),
        "component_cost_reduction_ratio": _mean(row["component_cost_reduction_ratio"] for row in frame_stats),
        "invariant_pass_rate": _mean(1.0 if row["invariant_passed"] else 0.0 for row in frame_stats),
        "strict_assignment_subset_rate": _mean(1.0 if row["assignment_subset_of_candidates"] else 0.0 for row in frame_stats),
        "repair_frame_rate": _mean(1.0 if row["repair_used"] else 0.0 for row in frame_stats),
        "fallback_frame_rate": _mean(1.0 if row["fallback_used"] else 0.0 for row in frame_stats),
        "mean_final_k": _mean(row["final_k"] for row in frame_stats),
        "NaN_count": int(sum(bool(row["has_nan"]) for row in frame_stats)),
        "Inf_count": int(sum(bool(row["has_inf"]) for row in frame_stats)),
        "baseline_agreement": _mean(row["baseline_agreement"] for row in frame_stats),
        "mean_track_identity_purity": purity,
        "approximate_id_switch_count": switches,
    }
    return output_rows, summary, frame_info, diagnostic_rows


def _metric_row(strategy: str, sequence: str, metrics: Dict[str, float]) -> Dict[str, object]:
    return {
        "strategy": strategy,
        "sequence": sequence,
        "MOTA": metrics["mota"],
        "IDF1": metrics["idf1"],
        "IDP": metrics["idp"],
        "IDR": metrics["idr"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "FP": metrics["num_false_positives"],
        "misses": metrics["num_misses"],
        "switches": metrics["num_switches"],
        "fragmentations": metrics["num_fragmentations"],
        "frames_evaluated": metrics["frames_evaluated"],
    }


def _comparison_rows(metric_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    by_seq: Dict[str, Dict[str, Dict[str, object]]] = {}
    for row in metric_rows:
        by_seq.setdefault(row["sequence"], {})[row["strategy"]] = row
    rows = []
    for sequence, strategies in sorted(by_seq.items()):
        baseline = strategies.get("baseline_full_gm_adapter")
        if not baseline:
            continue
        for strategy, row in sorted(strategies.items()):
            if strategy == "baseline_full_gm_adapter":
                continue
            delta_mota = float(row["MOTA"]) - float(baseline["MOTA"])
            delta_idf1 = float(row["IDF1"]) - float(baseline["IDF1"])
            delta_switches = float(row["switches"]) - float(baseline["switches"])
            interpretation = []
            interpretation.append("MOTA_tie" if abs(delta_mota) <= 1e-9 else ("MOTA_improved" if delta_mota > 0 else "MOTA_worsened"))
            interpretation.append("IDF1_tie" if abs(delta_idf1) <= 1e-9 else ("IDF1_improved" if delta_idf1 > 0 else "IDF1_worsened"))
            interpretation.append(
                "switches_tie"
                if abs(delta_switches) <= 1e-9
                else ("switches_decreased" if delta_switches < 0 else "switches_increased")
            )
            rows.append(
                {
                    "sequence": sequence,
                    "strategy": strategy,
                    "baseline_MOTA": baseline["MOTA"],
                    "strategy_MOTA": row["MOTA"],
                    "delta_MOTA": delta_mota,
                    "baseline_IDF1": baseline["IDF1"],
                    "strategy_IDF1": row["IDF1"],
                    "delta_IDF1": delta_idf1,
                    "baseline_switches": baseline["switches"],
                    "strategy_switches": row["switches"],
                    "delta_switches": delta_switches,
                    "baseline_misses": baseline["misses"],
                    "strategy_misses": row["misses"],
                    "delta_misses": float(row["misses"]) - float(baseline["misses"]),
                    "interpretation": ";".join(interpretation),
                }
            )
    return rows


def _selection_rows(comparison_rows: Sequence[Dict[str, object]], pruning_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    fixed = next(
        (
            row
            for row in comparison_rows
            if row["sequence"] == "MOT17-10" and row["strategy"] == "sensitivity_topk_fixed_k2"
        ),
        None,
    )
    fixed_switch_delta = float(fixed["delta_switches"]) if fixed else float("inf")
    rows = []
    for row in comparison_rows:
        if row["sequence"] != "MOT17-10":
            continue
        strategy = row["strategy"]
        pruning = next((item for item in pruning_rows if item["sequence"] == "MOT17-10" and item["strategy"] == strategy), {})
        switch_delta = float(row["delta_switches"])
        idf1_delta = float(row["delta_IDF1"])
        mota_delta = float(row["delta_MOTA"])
        cand = float(pruning.get("candidate_reduction_ratio", 0.0))
        fallback = float(pruning.get("fallback_frame_rate", 0.0))
        fixes = bool(switch_delta < fixed_switch_delta and idf1_delta > -0.01)
        recommended = bool(
            fixes
            and cand > 0.30
            and fallback < 0.50
            and float(pruning.get("invariant_pass_rate", 0.0)) == 1.0
            and int(pruning.get("NaN_count", 0)) == 0
            and int(pruning.get("Inf_count", 0)) == 0
        )
        reason = []
        if switch_delta >= fixed_switch_delta:
            reason.append("switch_delta_not_better_than_fixed")
        if idf1_delta <= -0.01:
            reason.append("IDF1_drop_too_large")
        if cand <= 0.30:
            reason.append("candidate_reduction_too_low")
        if fallback >= 0.50:
            reason.append("fallback_rate_too_high")
        if not reason:
            reason.append("passes_MOT17_10_screen")
        rows.append(
            {
                "strategy": strategy,
                "fixes_MOT17_10_switch_regression": fixes,
                "delta_IDF1_on_MOT17_10": idf1_delta,
                "delta_MOTA_on_MOT17_10": mota_delta,
                "delta_switches_on_MOT17_10": switch_delta,
                "candidate_reduction_ratio": cand,
                "fallback_frame_rate": fallback,
                "recommended_for_validation": recommended,
                "reason": ";".join(reason),
            }
        )
    return rows


def _write_report(
    path: str,
    args: argparse.Namespace,
    command: str,
    metric_rows: Sequence[Dict[str, object]],
    comparison_rows: Sequence[Dict[str, object]],
    pruning_rows: Sequence[Dict[str, object]],
    selection_rows: Sequence[Dict[str, object]],
    diagnostic_rows: Sequence[Dict[str, object]],
    checkpoint_dirs: Dict[str, str],
) -> None:
    recommended = [row for row in selection_rows if str(row["recommended_for_validation"]).lower() == "true"]
    lines = [
        "# Stage 2F-Fix Switch Regression Diagnostic",
        "",
        f"Command: `{command}`",
        "Original GMTracker source files modified: no.",
        "Caveat: controlled internal metric evaluation, not official MOTChallenge benchmark.",
        "",
        "## Checkpoints",
        "",
    ]
    for sequence, checkpoint in checkpoint_dirs.items():
        lines.append(f"- `{sequence}`: `{checkpoint}`")
    lines.extend(["", "## Strategy Metric Table", ""])
    lines.append("| strategy | sequence | MOTA | IDF1 | switches | misses | FP | precision | recall |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in metric_rows:
        lines.append(
            f"| {row['strategy']} | {row['sequence']} | {float(row['MOTA']):.4f} | {float(row['IDF1']):.4f} | "
            f"{float(row['switches']):.0f} | {float(row['misses']):.0f} | {float(row['FP']):.0f} | "
            f"{float(row['precision']):.4f} | {float(row['recall']):.4f} |"
        )
    lines.extend(["", "## Strategy Comparison", ""])
    lines.append("| strategy | sequence | dMOTA | dIDF1 | dSwitches | dMisses | interpretation |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for row in comparison_rows:
        lines.append(
            f"| {row['strategy']} | {row['sequence']} | {float(row['delta_MOTA']):+.4f} | "
            f"{float(row['delta_IDF1']):+.4f} | {float(row['delta_switches']):+.0f} | "
            f"{float(row['delta_misses']):+.0f} | {row['interpretation']} |"
        )
    lines.extend(["", "## Pruning Summary", ""])
    lines.append("| strategy | sequence | cand red | cost red | invariant | subset | repair | fallback | final k | agreement | NaN/Inf |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in pruning_rows:
        lines.append(
            f"| {row['strategy']} | {row['sequence']} | {float(row['candidate_reduction_ratio']):.4f} | "
            f"{float(row['component_cost_reduction_ratio']):.4f} | {float(row['invariant_pass_rate']):.4f} | "
            f"{float(row['strict_assignment_subset_rate']):.4f} | {float(row['repair_frame_rate']):.4f} | "
            f"{float(row['fallback_frame_rate']):.4f} | {float(row['mean_final_k']):.2f} | "
            f"{float(row['baseline_agreement']):.4f} | {row['NaN_count']}/{row['Inf_count']} |"
        )
    lines.extend(["", "## MOT17-10 Diagnosis", ""])
    mot17_10_diag = [row for row in diagnostic_rows if row["sequence"] == "MOT17-10"]
    switch_rows = [row for row in mot17_10_diag if float(row.get("switch_delta", 0.0)) > 0]
    lines.append(
        f"Frame diagnostics written for {len(mot17_10_diag)} risk/difference frames; {len(switch_rows)} rows have positive approximate switch delta."
    )
    if switch_rows[:10]:
        lines.append("")
        lines.append("| frame | strategy | switch_delta | agreement | final_k | fallback | note |")
        lines.append("| ---: | --- | ---: | ---: | ---: | --- | --- |")
        for row in switch_rows[:10]:
            lines.append(
                f"| {row['frame']} | {row['strategy']} | {row['switch_delta']} | "
                f"{float(row['baseline_agreement']):.4f} | {row['final_k']} | {row['fallback_used']} | {row['diagnostic_note']} |"
            )
    lines.extend(["", "## Strategy Selection", ""])
    lines.append("| strategy | fixes switch regression | dIDF1 | dMOTA | dSwitches | cand red | fallback | recommended | reason |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for row in selection_rows:
        lines.append(
            f"| {row['strategy']} | {row['fixes_MOT17_10_switch_regression']} | "
            f"{float(row['delta_IDF1_on_MOT17_10']):+.4f} | {float(row['delta_MOTA_on_MOT17_10']):+.4f} | "
            f"{float(row['delta_switches_on_MOT17_10']):+.0f} | {float(row['candidate_reduction_ratio']):.4f} | "
            f"{float(row['fallback_frame_rate']):.4f} | {row['recommended_for_validation']} | {row['reason']} |"
        )
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"recommended_strategy: `{recommended[0]['strategy'] if recommended else 'none'}`",
            f"stage3_paper_table_preparation_safe: {str(bool(recommended)).lower()}",
        ]
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2F-fix switch regression diagnostics and mitigation strategies.")
    parser.add_argument("--mot_root", default="D:\\coding\\C\\MOT17\\train")
    parser.add_argument("--npy_root", default="npytrain_gt")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-10"])
    parser.add_argument("--max_frames", type=int, default=50)
    parser.add_argument("--max_age", type=int, default=100)
    parser.add_argument("--n_init", type=int, default=1)
    parser.add_argument("--operator", default="mean_mask")
    parser.add_argument("--geometry_mode", choices=["ones"], default="ones")
    parser.add_argument("--reid_thr", type=float, default=-1.1)
    parser.add_argument("--checkpoint_policy", choices=["sequence_aware", "single"], default="sequence_aware")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    parser.add_argument("--strategies", nargs="+", default=[
        "sensitivity_topk_fixed_k2",
        "affinity_topk_fixed_k2",
        "sensitivity_topk_adaptive_k",
        "sensitivity_affinity_union_k2",
        "sensitivity_safe_fullgm_fallback",
    ])
    parser.add_argument("--base_k", type=int, default=2)
    parser.add_argument("--max_k", type=int, default=4)
    parser.add_argument("--low_margin_threshold", type=float, default=0.05)
    parser.add_argument("--low_score_margin_threshold", type=float, default=0.05)
    parser.add_argument("--max_singleton_ratio", type=float, default=0.5)
    parser.add_argument("--max_rectangular_component_ratio", type=float, default=0.5)
    parser.add_argument("--output_dir", default="outputs/fgap_stage2f_switch_fix")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    result_root = os.path.join(args.output_dir, "results")
    gt_root = os.path.join(args.output_dir, "gt")
    command = "python " + " ".join(sys.argv)

    metric_rows: List[Dict[str, object]] = []
    pruning_rows: List[Dict[str, object]] = []
    diagnostic_rows: List[Dict[str, object]] = []
    checkpoint_dirs: Dict[str, str] = {}
    gt_infos: Dict[str, Dict[str, object]] = {}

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

        baseline_rows, baseline_pruning, baseline_info, _ = _run_sequence_strategy(
            sequence,
            "baseline_full_gm_adapter",
            frames,
            detections_by_frame,
            checkpoint_dir,
            args,
        )
        baseline_path = os.path.join(result_root, "baseline_full_gm_adapter", f"{sequence}.txt")
        _write_mot_like(baseline_path, baseline_rows)
        pruning_rows.append(baseline_pruning)
        metric_rows.append(_metric_row("baseline_full_gm_adapter", sequence, evaluate_mot_style(subset_gt, baseline_path, frames=frames)))

        for strategy in args.strategies:
            rows, pruning, _, diagnostics = _run_sequence_strategy(
                sequence,
                strategy,
                frames,
                detections_by_frame,
                checkpoint_dir,
                args,
                baseline_frame_info=baseline_info,
            )
            result_path = os.path.join(result_root, strategy, f"{sequence}.txt")
            _write_mot_like(result_path, rows)
            pruning_rows.append(pruning)
            diagnostic_rows.extend(diagnostics)
            metric_rows.append(_metric_row(strategy, sequence, evaluate_mot_style(subset_gt, result_path, frames=frames)))

    # Add simple overall rows when multiple sequences are evaluated.
    if len(args.sequences) > 1:
        for strategy in ["baseline_full_gm_adapter"] + list(args.strategies):
            rows = [row for row in metric_rows if row["strategy"] == strategy and row["sequence"] != "OVERALL"]
            aggregate = aggregate_metric_rows([
                {
                    "frames_evaluated": row["frames_evaluated"],
                    "mota": row["MOTA"],
                    "idf1": row["IDF1"],
                    "idp": row["IDP"],
                    "idr": row["IDR"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "motp": 0.0,
                    "mostly_tracked": 0.0,
                    "mostly_lost": 0.0,
                    "num_false_positives": row["FP"],
                    "num_misses": row["misses"],
                    "num_switches": row["switches"],
                    "num_fragmentations": row["fragmentations"],
                }
                for row in rows
            ])
            metric_rows.append(_metric_row(strategy, "OVERALL", aggregate))

    comparison_rows = _comparison_rows(metric_rows)
    selection_rows = _selection_rows(comparison_rows, pruning_rows)

    _write_csv(os.path.join(args.output_dir, "strategy_metric_results.csv"), METRIC_COLUMNS, metric_rows)
    _write_csv(os.path.join(args.output_dir, "strategy_metric_comparison.csv"), COMPARISON_COLUMNS, comparison_rows)
    _write_csv(os.path.join(args.output_dir, "strategy_pruning_summary.csv"), PRUNING_COLUMNS, pruning_rows)
    _write_csv(os.path.join(args.output_dir, "switch_frame_diagnostics.csv"), DIAGNOSTIC_COLUMNS, diagnostic_rows)
    if "MOT17-10" in args.sequences:
        _write_csv(os.path.join(args.output_dir, "mot17_10_switch_diagnostics.csv"), DIAGNOSTIC_COLUMNS, [
            row for row in diagnostic_rows if row["sequence"] == "MOT17-10"
        ])
    _write_csv(os.path.join(args.output_dir, "strategy_selection_summary.csv"), SELECTION_COLUMNS, selection_rows)

    payload = {
        "command": command,
        "gt_infos": gt_infos,
        "checkpoint_dirs": checkpoint_dirs,
        "metric_rows": metric_rows,
        "comparison_rows": comparison_rows,
        "pruning_rows": pruning_rows,
        "selection_rows": selection_rows,
        "diagnostic_row_count": len(diagnostic_rows),
        "original_gmtracker_source_modified": False,
        "caveat": "controlled internal metric evaluation, not official MOTChallenge benchmark",
    }
    with open(os.path.join(args.output_dir, "stage2f_switch_fix_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2)
    _write_report(
        os.path.join(args.output_dir, "stage2f_switch_fix_report.md"),
        args,
        command,
        metric_rows,
        comparison_rows,
        pruning_rows,
        selection_rows,
        diagnostic_rows,
        checkpoint_dirs,
    )
    print(json.dumps(_json_safe({"metric_rows": len(metric_rows), "diagnostic_rows": len(diagnostic_rows)}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
