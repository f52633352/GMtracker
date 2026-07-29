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

from experiments.fgap_stage1.candidate_pruning import assignment_subset_of_candidates
from experiments.fgap_stage2.fgap_tracking_adapter import SmokeTrackManager, baseline_full_gm_matches
from experiments.fgap_stage2.mot_style_metrics import aggregate_metric_rows, evaluate_mot_style, select_gt_file, write_gt_subset
from experiments.fgap_stage2.repair_diagnostics import assign_with_feasibility_aware_mask, prepare_fgap_context, source_to_track_matches
from experiments.fgap_stage2.run_stage2a_pairwise import (
    MOVING_SEQUENCES,
    STATIC_SEQUENCES,
    _checkpoint_has_params,
    _default_moving_checkpoint,
    _default_static_checkpoint,
    _json_safe,
)
from experiments.fgap_stage2.selective_fallback_risk import (
    RiskConfig,
    compute_risk_assessment,
    expand_mask_to_k,
    union_with_affinity_topk,
)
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
]

SAFETY_COLUMNS = [
    "strategy",
    "sequence",
    "candidate_reduction_ratio",
    "component_cost_reduction_ratio",
    "invariant_pass_rate",
    "strict_assignment_subset_rate",
    "repair_frame_rate",
    "fallback_frame_rate",
    "mean_final_k",
    "mean_risk_score",
    "high_risk_frame_rate",
    "NaN_count",
    "Inf_count",
    "baseline_agreement",
]

RISK_COLUMNS = [
    "sequence",
    "frame",
    "strategy",
    "final_k",
    "risk_score",
    "fallback_triggered",
    "fallback_reason",
    "union_triggered",
    "expansion_triggered",
    "candidate_reduction_ratio",
    "component_cost_reduction_ratio",
    "min_B_margin",
    "mean_B_margin",
    "min_score_margin",
    "mean_score_margin",
    "rectangular_component_ratio",
    "singleton_component_ratio",
    "min_selected_score",
    "invariant_passed",
    "assignment_subset_of_candidates",
]

SWITCH_COLUMNS = [
    "sequence",
    "frame",
    "strategy",
    "baseline_switches",
    "strategy_switches",
    "switch_delta",
    "risk_score",
    "fallback_triggered",
    "final_k",
    "candidate_reduction_ratio",
    "diagnostic_note",
]

SELECTION_COLUMNS = [
    "strategy",
    "mot17_10_delta_MOTA",
    "mot17_10_delta_IDF1",
    "mot17_10_delta_switches",
    "candidate_reduction_ratio",
    "fallback_frame_rate",
    "selected_for_validation",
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
                "frame": int(frame),
                "track_id": int(track.track_id),
                "bbox_x": x,
                "bbox_y": y,
                "bbox_w": w,
                "bbox_h": h,
            }
        )
    return rows


def _agreement(a: Sequence[Tuple[int, int]], b: Sequence[Tuple[int, int]]) -> float:
    set_a = set((int(x), int(y)) for x, y in a)
    set_b = set((int(x), int(y)) for x, y in b)
    denom = max(1, len(set_a | set_b))
    return float(len(set_a & set_b) / denom)


def _assign_mask(context, mask: np.ndarray, n_tracks: int, n_detections: int) -> Dict[str, object]:
    source_assignments, component_rows, repair_count, _ = assign_with_feasibility_aware_mask(context, mask)
    matches = source_to_track_matches(source_assignments, context.swapped, n_tracks, n_detections)
    subset = assignment_subset_of_candidates(np.asarray(source_assignments, dtype=np.int64), mask)
    full_cost = float((mask.shape[0] ** 3) * (mask.shape[1] ** 3)) if mask.size else 1.0
    component_cost = sum(
        float(int(row["n_tracks_component"]) ** 3 * int(row["n_detections_component"]) ** 3)
        for row in component_rows
    )
    return {
        "matches": matches,
        "source_assignments": [(int(src), int(tgt)) for src, tgt in source_assignments],
        "repair_count": int(repair_count),
        "candidate_reduction_ratio": float(1.0 - int(mask.sum()) / max(1, mask.shape[0] * mask.shape[1])),
        "component_cost_reduction_ratio": float(1.0 - component_cost / full_cost) if full_cost else 0.0,
        "assignment_subset_of_candidates": bool(subset),
        "invariant_passed": bool(subset and not context.has_nan and not context.has_inf),
    }


def _adaptive_assignment(context, n_tracks: int, n_detections: int, args: argparse.Namespace, config: RiskConfig) -> Tuple[np.ndarray, Dict[str, object], Dict[str, object], int]:
    last_mask = None
    last_assigned = None
    last_risk = None
    last_k = int(args.base_k)
    for k in range(int(args.base_k), int(args.max_k) + 1):
        mask = expand_mask_to_k(context, k)
        assigned = _assign_mask(context, mask, n_tracks, n_detections)
        risk = compute_risk_assessment(context, mask, assigned["source_assignments"], k, args.max_k, config)
        last_mask, last_assigned, last_risk, last_k = mask, assigned, risk, int(k)
        risk_without_final_k = float(risk["risk_score"]) - float(config.final_k_max_weight) * float(risk["final_k_max_flag"])
        if risk_without_final_k < float(args.risk_threshold_moderate):
            break
    return last_mask, last_assigned, last_risk, last_k


def _risk_config(args: argparse.Namespace) -> RiskConfig:
    return RiskConfig(
        low_affinity_margin=args.low_affinity_margin,
        low_mean_affinity_margin=args.low_mean_affinity_margin,
        low_score_margin=args.low_score_margin,
        low_mean_score_margin=args.low_mean_score_margin,
        max_singleton_ratio=args.max_singleton_ratio,
        max_rectangular_component_ratio=args.max_rectangular_component_ratio,
        selected_score_threshold=args.selected_score_threshold,
        final_k_max_weight=args.final_k_max_weight,
        low_affinity_margin_weight=args.low_affinity_margin_weight,
        low_score_margin_weight=args.low_score_margin_weight,
        high_rectangular_component_ratio_weight=args.high_rectangular_component_ratio_weight,
        high_singleton_ratio_weight=args.high_singleton_ratio_weight,
        low_selected_score_weight=args.low_selected_score_weight,
    )


def _run_fgap_strategy(strategy: str, tracks, detections, checkpoint_dir: str, args: argparse.Namespace) -> Dict[str, object]:
    if not tracks or not detections:
        return {
            "matches": [],
            "candidate_reduction_ratio": 0.0,
            "component_cost_reduction_ratio": 0.0,
            "invariant_passed": True,
            "assignment_subset_of_candidates": True,
            "repair_used": False,
            "fallback_triggered": False,
            "fallback_reason": "",
            "union_triggered": False,
            "expansion_triggered": False,
            "final_k": int(args.base_k),
            "risk": {"risk_score": 0.0},
            "has_nan": False,
            "has_inf": False,
            "baseline_agreement": 1.0,
        }
    context = prepare_fgap_context(tracks, detections, checkpoint_dir, args.operator, args.reid_thr)
    config = _risk_config(args)
    mask, assigned, risk, final_k = _adaptive_assignment(context, len(tracks), len(detections), args, config)
    fallback_triggered = False
    union_triggered = False
    expansion_triggered = False
    fallback_reason = ""

    if strategy == "sensitivity_topk_adaptive_k":
        pass
    elif strategy == "adaptive_k_selective_fullgm_fallback_conservative":
        if float(risk["risk_score"]) >= float(args.risk_threshold_conservative):
            fallback_triggered = True
            fallback_reason = "risk_score_ge_conservative"
    elif strategy == "adaptive_k_selective_fullgm_fallback_moderate":
        if float(risk["risk_score"]) >= float(args.risk_threshold_moderate):
            fallback_triggered = True
            fallback_reason = "risk_score_ge_moderate"
    elif strategy == "adaptive_k_affinity_union_on_risk":
        if float(risk["risk_score"]) >= float(args.risk_threshold_moderate):
            union_triggered = True
            mask = union_with_affinity_topk(context, mask, args.base_k)
            assigned = _assign_mask(context, mask, len(tracks), len(detections))
            risk = compute_risk_assessment(context, mask, assigned["source_assignments"], final_k, args.max_k, config)
    elif strategy == "adaptive_k_expand_on_risk":
        if float(risk["risk_score"]) >= float(args.risk_threshold_moderate):
            expansion_triggered = True
            original_risk = float(risk["risk_score"])
            for k in range(int(final_k) + 1, int(args.expand_max_k) + 1):
                expanded = expand_mask_to_k(context, k)
                trial = _assign_mask(context, expanded, len(tracks), len(detections))
                trial_risk = compute_risk_assessment(context, expanded, trial["source_assignments"], k, args.max_k, config)
                mask = expanded
                assigned = trial
                risk = trial_risk
                final_k = int(k)
                if float(trial_risk["risk_score"]) < original_risk:
                    break
    else:
        raise ValueError(f"Unknown Stage 2G strategy: {strategy}")

    if fallback_triggered:
        source_assignments = [(int(src), int(tgt)) for src, tgt in context.baseline_result.assignment]
        matches = source_to_track_matches(source_assignments, context.swapped, len(tracks), len(detections))
        return {
            "matches": matches,
            "candidate_reduction_ratio": 0.0,
            "component_cost_reduction_ratio": 0.0,
            "invariant_passed": not context.has_nan and not context.has_inf,
            "assignment_subset_of_candidates": True,
            "repair_used": False,
            "fallback_triggered": True,
            "fallback_reason": fallback_reason,
            "union_triggered": False,
            "expansion_triggered": False,
            "final_k": int(final_k),
            "risk": risk,
            "has_nan": context.has_nan,
            "has_inf": context.has_inf,
            "baseline_agreement": 1.0,
        }

    return {
        **assigned,
        "repair_used": bool(assigned["repair_count"]),
        "fallback_triggered": False,
        "fallback_reason": fallback_reason,
        "union_triggered": union_triggered,
        "expansion_triggered": expansion_triggered,
        "final_k": int(final_k),
        "risk": risk,
        "has_nan": context.has_nan,
        "has_inf": context.has_inf,
        "baseline_agreement": _agreement(assigned["matches"], context.baseline_matches),
    }


def _run_sequence_strategy(
    sequence: str,
    strategy: str,
    frames: Sequence[int],
    detections_by_frame: Dict[int, List[SmokeDetection]],
    checkpoint_dir: str,
    args: argparse.Namespace,
    baseline_frame_info: Optional[Dict[int, Dict[str, object]]] = None,
) -> Tuple[List[Dict[str, object]], Dict[str, object], Dict[int, Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    manager = SmokeTrackManager(max_age=args.max_age, n_init=args.n_init)
    output_rows: List[Dict[str, object]] = []
    frame_stats: List[Dict[str, object]] = []
    frame_info: Dict[int, Dict[str, object]] = {}
    risk_rows: List[Dict[str, object]] = []
    switch_rows: List[Dict[str, object]] = []

    for frame in frames:
        detections = detections_by_frame.get(frame, [])
        manager.predict()
        tracks = manager.active_tracks()
        switch_before = sum(int(track.id_switches) for track in manager.all_tracks)

        if strategy == "baseline_full_gm_adapter":
            matches, meta = baseline_full_gm_matches(tracks, detections, checkpoint_dir, reid_thr=args.reid_thr)
            result = {
                "matches": matches,
                "candidate_reduction_ratio": 0.0,
                "component_cost_reduction_ratio": 0.0,
                "invariant_passed": bool(meta["invariant_passed"]),
                "assignment_subset_of_candidates": bool(meta["assignment_subset_of_candidates"]),
                "repair_used": False,
                "fallback_triggered": False,
                "fallback_reason": "",
                "union_triggered": False,
                "expansion_triggered": False,
                "final_k": int(args.base_k),
                "risk": {"risk_score": 0.0},
                "has_nan": bool(meta["has_nan"]),
                "has_inf": bool(meta["has_inf"]),
                "baseline_agreement": 1.0,
            }
        else:
            result = _run_fgap_strategy(strategy, tracks, detections, checkpoint_dir, args)
            matches = result["matches"]

        manager.apply_matches(detections, matches)
        switch_after = sum(int(track.id_switches) for track in manager.all_tracks)
        switch_events = int(switch_after - switch_before)
        rows = _track_rows(sequence, strategy, int(frame), manager)
        output_rows.extend(rows)
        frame_stats.append(result)
        frame_info[int(frame)] = {
            "matches": len(matches),
            "switch_events": switch_events,
            "matches_list": [(int(a), int(b)) for a, b in matches],
        }

        if strategy != "baseline_full_gm_adapter":
            risk = result.get("risk", {})
            risk_rows.append(
                {
                    "sequence": sequence,
                    "frame": int(frame),
                    "strategy": strategy,
                    "final_k": result["final_k"],
                    "risk_score": risk.get("risk_score", 0.0),
                    "fallback_triggered": result["fallback_triggered"],
                    "fallback_reason": result["fallback_reason"],
                    "union_triggered": result["union_triggered"],
                    "expansion_triggered": result["expansion_triggered"],
                    "candidate_reduction_ratio": result["candidate_reduction_ratio"],
                    "component_cost_reduction_ratio": result["component_cost_reduction_ratio"],
                    "min_B_margin": risk.get("min_B_margin", ""),
                    "mean_B_margin": risk.get("mean_B_margin", ""),
                    "min_score_margin": risk.get("min_score_margin", ""),
                    "mean_score_margin": risk.get("mean_score_margin", ""),
                    "rectangular_component_ratio": risk.get("rectangular_component_ratio", ""),
                    "singleton_component_ratio": risk.get("singleton_component_ratio", ""),
                    "min_selected_score": risk.get("min_selected_score", ""),
                    "invariant_passed": result["invariant_passed"],
                    "assignment_subset_of_candidates": result["assignment_subset_of_candidates"],
                }
            )
            base = baseline_frame_info.get(int(frame), {}) if baseline_frame_info else {}
            switch_delta = int(switch_events - int(base.get("switch_events", 0)))
            differs = set(matches) != set(base.get("matches_list", []))
            note = []
            if switch_delta > 0:
                note.append("switch_delta_positive")
            if differs:
                note.append("assignment_differs_from_baseline")
            if result["fallback_triggered"]:
                note.append("fallback_triggered")
            if result["union_triggered"]:
                note.append("union_triggered")
            if result["expansion_triggered"]:
                note.append("expansion_triggered")
            if float(risk.get("risk_score", 0.0)) >= float(args.risk_threshold_moderate):
                note.append("high_risk")
            if note:
                switch_rows.append(
                    {
                        "sequence": sequence,
                        "frame": int(frame),
                        "strategy": strategy,
                        "baseline_switches": int(base.get("switch_events", 0)),
                        "strategy_switches": switch_events,
                        "switch_delta": switch_delta,
                        "risk_score": risk.get("risk_score", 0.0),
                        "fallback_triggered": result["fallback_triggered"],
                        "final_k": result["final_k"],
                        "candidate_reduction_ratio": result["candidate_reduction_ratio"],
                        "diagnostic_note": ";".join(note),
                    }
                )

    summary = {
        "strategy": strategy,
        "sequence": sequence,
        "candidate_reduction_ratio": _mean(row["candidate_reduction_ratio"] for row in frame_stats),
        "component_cost_reduction_ratio": _mean(row["component_cost_reduction_ratio"] for row in frame_stats),
        "invariant_pass_rate": _mean(1.0 if row["invariant_passed"] else 0.0 for row in frame_stats),
        "strict_assignment_subset_rate": _mean(1.0 if row["assignment_subset_of_candidates"] else 0.0 for row in frame_stats),
        "repair_frame_rate": _mean(1.0 if row["repair_used"] else 0.0 for row in frame_stats),
        "fallback_frame_rate": _mean(1.0 if row["fallback_triggered"] else 0.0 for row in frame_stats),
        "mean_final_k": _mean(row["final_k"] for row in frame_stats),
        "mean_risk_score": _mean(row.get("risk", {}).get("risk_score", 0.0) for row in frame_stats),
        "high_risk_frame_rate": _mean(
            1.0 if row.get("risk", {}).get("risk_score", 0.0) >= args.risk_threshold_moderate else 0.0 for row in frame_stats
        ),
        "NaN_count": int(sum(bool(row["has_nan"]) for row in frame_stats)),
        "Inf_count": int(sum(bool(row["has_inf"]) for row in frame_stats)),
        "baseline_agreement": _mean(row["baseline_agreement"] for row in frame_stats),
    }
    return output_rows, summary, frame_info, risk_rows, switch_rows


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
            rows.append(
                {
                    "sequence": sequence,
                    "strategy": strategy,
                    "baseline_MOTA": baseline["MOTA"],
                    "strategy_MOTA": row["MOTA"],
                    "delta_MOTA": float(row["MOTA"]) - float(baseline["MOTA"]),
                    "baseline_IDF1": baseline["IDF1"],
                    "strategy_IDF1": row["IDF1"],
                    "delta_IDF1": float(row["IDF1"]) - float(baseline["IDF1"]),
                    "baseline_switches": baseline["switches"],
                    "strategy_switches": row["switches"],
                    "delta_switches": float(row["switches"]) - float(baseline["switches"]),
                    "baseline_misses": baseline["misses"],
                    "strategy_misses": row["misses"],
                    "delta_misses": float(row["misses"]) - float(baseline["misses"]),
                }
            )
    return rows


def _aggregate_overall(metric_rows: List[Dict[str, object]], strategies: Sequence[str]) -> None:
    for strategy in ["baseline_full_gm_adapter"] + list(strategies):
        rows = [row for row in metric_rows if row["strategy"] == strategy and row["sequence"] != "OVERALL"]
        if not rows:
            continue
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


def _selection_rows(comparison_rows: Sequence[Dict[str, object]], safety_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    rows = []
    for comparison in comparison_rows:
        if comparison["sequence"] != "MOT17-10":
            continue
        strategy = comparison["strategy"]
        safety = next((row for row in safety_rows if row["sequence"] == "MOT17-10" and row["strategy"] == strategy), {})
        delta_mota = float(comparison["delta_MOTA"])
        delta_idf1 = float(comparison["delta_IDF1"])
        delta_switches = float(comparison["delta_switches"])
        cand = float(safety.get("candidate_reduction_ratio", 0.0))
        fallback = float(safety.get("fallback_frame_rate", 0.0))
        selected = bool(
            delta_switches <= 2.0
            and delta_idf1 >= -0.002
            and delta_mota >= -0.002
            and cand >= 0.30
            and fallback <= 0.30
            and float(safety.get("invariant_pass_rate", 0.0)) == 1.0
            and int(safety.get("NaN_count", 0)) == 0
            and int(safety.get("Inf_count", 0)) == 0
        )
        reason = []
        if delta_switches > 2.0:
            reason.append("switch_delta_above_target")
        if delta_idf1 < -0.002:
            reason.append("IDF1_drop_above_target")
        if delta_mota < -0.002:
            reason.append("MOTA_drop_above_target")
        if cand < 0.30:
            reason.append("candidate_reduction_below_target")
        if fallback > 0.30:
            reason.append("fallback_rate_above_target")
        if not reason:
            reason.append("passes_stage2g_targets")
        rows.append(
            {
                "strategy": strategy,
                "mot17_10_delta_MOTA": delta_mota,
                "mot17_10_delta_IDF1": delta_idf1,
                "mot17_10_delta_switches": delta_switches,
                "candidate_reduction_ratio": cand,
                "fallback_frame_rate": fallback,
                "selected_for_validation": selected,
                "reason": ";".join(reason),
            }
        )
    return rows


def _write_report(
    path: str,
    command: str,
    args: argparse.Namespace,
    metric_rows: Sequence[Dict[str, object]],
    comparison_rows: Sequence[Dict[str, object]],
    safety_rows: Sequence[Dict[str, object]],
    selection_rows: Sequence[Dict[str, object]],
) -> None:
    stage3_safe = any(str(row["selected_for_validation"]).lower() == "true" for row in selection_rows)
    lines = [
        "# Stage 2G Selective Fallback Risk Tuning",
        "",
        f"Command: `{command}`",
        "Original GMTracker source files modified: no.",
        "Caveat: controlled internal MOT-style evaluation, not official MOTChallenge benchmark.",
        "",
        "## Metric Results",
        "",
        "| strategy | sequence | MOTA | IDF1 | switches | misses | FP | precision | recall |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metric_rows:
        lines.append(
            f"| {row['strategy']} | {row['sequence']} | {float(row['MOTA']):.4f} | {float(row['IDF1']):.4f} | "
            f"{float(row['switches']):.0f} | {float(row['misses']):.0f} | {float(row['FP']):.0f} | "
            f"{float(row['precision']):.4f} | {float(row['recall']):.4f} |"
        )
    lines.extend(["", "## Deltas vs Baseline", ""])
    lines.append("| strategy | sequence | dMOTA | dIDF1 | dSwitches | dMisses |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for row in comparison_rows:
        lines.append(
            f"| {row['strategy']} | {row['sequence']} | {float(row['delta_MOTA']):+.4f} | "
            f"{float(row['delta_IDF1']):+.4f} | {float(row['delta_switches']):+.0f} | {float(row['delta_misses']):+.0f} |"
        )
    lines.extend(["", "## Pruning Safety", ""])
    lines.append("| strategy | sequence | cand red | cost red | invariant | subset | repair | fallback | risk | final k | agreement | NaN/Inf |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in safety_rows:
        lines.append(
            f"| {row['strategy']} | {row['sequence']} | {float(row['candidate_reduction_ratio']):.4f} | "
            f"{float(row['component_cost_reduction_ratio']):.4f} | {float(row['invariant_pass_rate']):.4f} | "
            f"{float(row['strict_assignment_subset_rate']):.4f} | {float(row['repair_frame_rate']):.4f} | "
            f"{float(row['fallback_frame_rate']):.4f} | {float(row['mean_risk_score']):.2f} | "
            f"{float(row['mean_final_k']):.2f} | {float(row['baseline_agreement']):.4f} | {row['NaN_count']}/{row['Inf_count']} |"
        )
    lines.extend(["", "## Strategy Selection", ""])
    lines.append("| strategy | dMOTA | dIDF1 | dSwitches | cand red | fallback | selected | reason |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for row in selection_rows:
        lines.append(
            f"| {row['strategy']} | {float(row['mot17_10_delta_MOTA']):+.4f} | "
            f"{float(row['mot17_10_delta_IDF1']):+.4f} | {float(row['mot17_10_delta_switches']):+.0f} | "
            f"{float(row['candidate_reduction_ratio']):.4f} | {float(row['fallback_frame_rate']):.4f} | "
            f"{row['selected_for_validation']} | {row['reason']} |"
        )
    lines.extend(["", "## Conclusion", "", f"stage3_paper_table_preparation_safe: {str(stage3_safe).lower()}"])
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2G selective non-GT fallback tuning.")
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
        "sensitivity_topk_adaptive_k",
        "adaptive_k_selective_fullgm_fallback_conservative",
        "adaptive_k_selective_fullgm_fallback_moderate",
        "adaptive_k_affinity_union_on_risk",
        "adaptive_k_expand_on_risk",
    ])
    parser.add_argument("--base_k", type=int, default=2)
    parser.add_argument("--max_k", type=int, default=4)
    parser.add_argument("--expand_max_k", type=int, default=5)
    parser.add_argument("--risk_threshold_conservative", type=float, default=2.0)
    parser.add_argument("--risk_threshold_moderate", type=float, default=1.0)
    parser.add_argument("--low_affinity_margin", type=float, default=0.03)
    parser.add_argument("--low_mean_affinity_margin", type=float, default=0.06)
    parser.add_argument("--low_score_margin", type=float, default=0.03)
    parser.add_argument("--low_mean_score_margin", type=float, default=0.06)
    parser.add_argument("--max_singleton_ratio", type=float, default=0.5)
    parser.add_argument("--max_rectangular_component_ratio", type=float, default=0.5)
    parser.add_argument("--selected_score_threshold", type=float, default=0.05)
    parser.add_argument("--final_k_max_weight", type=float, default=1.0)
    parser.add_argument("--low_affinity_margin_weight", type=float, default=1.0)
    parser.add_argument("--low_score_margin_weight", type=float, default=1.0)
    parser.add_argument("--high_rectangular_component_ratio_weight", type=float, default=1.0)
    parser.add_argument("--high_singleton_ratio_weight", type=float, default=1.0)
    parser.add_argument("--low_selected_score_weight", type=float, default=1.0)
    parser.add_argument("--max_allowed_fallback_rate", type=float, default=0.30)
    parser.add_argument("--output_dir", default="outputs/fgap_stage2g_selective_fallback_mot17_10")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    command = "python " + " ".join(sys.argv)
    result_root = os.path.join(args.output_dir, "results")
    gt_root = os.path.join(args.output_dir, "gt")
    metric_rows: List[Dict[str, object]] = []
    safety_rows: List[Dict[str, object]] = []
    risk_rows: List[Dict[str, object]] = []
    switch_rows: List[Dict[str, object]] = []
    checkpoint_dirs: Dict[str, str] = {}

    for sequence in args.sequences:
        checkpoint_dir = _select_checkpoint(args, sequence)
        if not _checkpoint_has_params(checkpoint_dir):
            raise RuntimeError(f"Missing checkpoint for {sequence}: {checkpoint_dir}")
        checkpoint_dirs[sequence] = checkpoint_dir
        detections_by_frame = load_sequence_detections(args.npy_root, sequence, min_confidence=0.0)
        frames = sorted(detections_by_frame.keys())[: args.max_frames]
        subset_gt = os.path.join(gt_root, sequence, "gt", "gt.txt")
        write_gt_subset(select_gt_file(args.mot_root, sequence), subset_gt, frames, keep_marked_only=True, pedestrian_classes=(1,))

        baseline_rows, baseline_summary, baseline_info, _, _ = _run_sequence_strategy(
            sequence, "baseline_full_gm_adapter", frames, detections_by_frame, checkpoint_dir, args
        )
        baseline_path = os.path.join(result_root, "baseline_full_gm_adapter", f"{sequence}.txt")
        _write_mot_like(baseline_path, baseline_rows)
        safety_rows.append(baseline_summary)
        metric_rows.append(_metric_row("baseline_full_gm_adapter", sequence, evaluate_mot_style(subset_gt, baseline_path, frames=frames)))

        for strategy in args.strategies:
            rows, summary, _, risk_log, switch_log = _run_sequence_strategy(
                sequence, strategy, frames, detections_by_frame, checkpoint_dir, args, baseline_frame_info=baseline_info
            )
            result_path = os.path.join(result_root, strategy, f"{sequence}.txt")
            _write_mot_like(result_path, rows)
            safety_rows.append(summary)
            risk_rows.extend(risk_log)
            switch_rows.extend(switch_log)
            metric_rows.append(_metric_row(strategy, sequence, evaluate_mot_style(subset_gt, result_path, frames=frames)))

    if len(args.sequences) > 1:
        _aggregate_overall(metric_rows, args.strategies)

    comparison_rows = _comparison_rows(metric_rows)
    selection_rows = _selection_rows(comparison_rows, safety_rows)

    _write_csv(os.path.join(args.output_dir, "strategy_metric_results.csv"), METRIC_COLUMNS, metric_rows)
    _write_csv(os.path.join(args.output_dir, "strategy_metric_comparison.csv"), COMPARISON_COLUMNS, comparison_rows)
    _write_csv(os.path.join(args.output_dir, "pruning_safety_summary.csv"), SAFETY_COLUMNS, safety_rows)
    _write_csv(os.path.join(args.output_dir, "risk_frame_log.csv"), RISK_COLUMNS, risk_rows)
    _write_csv(os.path.join(args.output_dir, "switch_frame_analysis.csv"), SWITCH_COLUMNS, switch_rows)
    _write_csv(os.path.join(args.output_dir, "strategy_selection_summary.csv"), SELECTION_COLUMNS, selection_rows)

    payload = {
        "command": command,
        "checkpoint_dirs": checkpoint_dirs,
        "metric_rows": metric_rows,
        "comparison_rows": comparison_rows,
        "safety_rows": safety_rows,
        "selection_rows": selection_rows,
        "risk_frame_count": len(risk_rows),
        "switch_frame_count": len(switch_rows),
        "original_gmtracker_source_modified": False,
        "caveat": "controlled internal MOT-style evaluation, not official MOTChallenge benchmark",
    }
    with open(os.path.join(args.output_dir, "stage2g_selective_fallback_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2)
    _write_report(
        os.path.join(args.output_dir, "stage2g_selective_fallback_report.md"),
        command,
        args,
        metric_rows,
        comparison_rows,
        safety_rows,
        selection_rows,
    )
    print(json.dumps(_json_safe({"metric_rows": len(metric_rows), "risk_rows": len(risk_rows), "switch_rows": len(switch_rows)}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
