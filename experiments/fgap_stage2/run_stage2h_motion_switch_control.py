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
from experiments.fgap_stage2.motion_risk import (
    motion_union_mask,
    oriented_motion_matrices,
    selected_motion_stats,
    with_iou_candidate_score,
)
from experiments.fgap_stage2.repair_diagnostics import assign_with_feasibility_aware_mask, prepare_fgap_context, source_to_track_matches
from experiments.fgap_stage2.run_stage2a_pairwise import (
    MOVING_SEQUENCES,
    STATIC_SEQUENCES,
    _checkpoint_has_params,
    _default_moving_checkpoint,
    _default_static_checkpoint,
    _json_safe,
)
from experiments.fgap_stage2.selective_fallback_risk import RiskConfig, compute_risk_assessment, expand_mask_to_k
from experiments.fgap_stage2.tracking_smoke_dataset import SmokeDetection, load_sequence_detections


METRIC_COLUMNS = ["strategy", "sequence", "MOTA", "IDF1", "IDP", "IDR", "precision", "recall", "FP", "misses", "switches", "fragmentations", "frames_evaluated"]
COMPARISON_COLUMNS = ["sequence", "strategy", "baseline_MOTA", "strategy_MOTA", "delta_MOTA", "baseline_IDF1", "strategy_IDF1", "delta_IDF1", "baseline_switches", "strategy_switches", "delta_switches", "baseline_misses", "strategy_misses", "delta_misses"]
SAFETY_COLUMNS = ["strategy", "sequence", "candidate_reduction_ratio", "component_cost_reduction_ratio", "invariant_pass_rate", "strict_assignment_subset_rate", "repair_frame_rate", "fallback_frame_rate", "mean_final_k", "mean_risk_score", "high_risk_frame_rate", "mean_selected_iou", "min_selected_iou", "low_iou_selected_pair_count", "mean_raw_cosine", "min_raw_cosine", "NaN_count", "Inf_count", "baseline_agreement"]
MOTION_LOG_COLUMNS = ["sequence", "frame", "strategy", "final_k", "risk_score", "candidate_reduction_ratio", "component_cost_reduction_ratio", "mean_selected_iou", "min_selected_iou", "low_iou_pair_count", "mean_raw_cosine", "min_raw_cosine", "low_raw_cosine_pair_count", "fallback_triggered", "fallback_reason", "motion_union_triggered", "bbox_iou_used", "invariant_passed", "assignment_subset_of_candidates"]
SWITCH_COLUMNS = ["sequence", "frame", "strategy", "baseline_switches", "strategy_switches", "switch_delta", "mean_selected_iou", "min_selected_iou", "risk_score", "diagnostic_note"]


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
        rows.append({"sequence": sequence, "strategy": strategy, "frame": int(frame), "track_id": int(track.track_id), "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h})
    return rows


def _agreement(a: Sequence[Tuple[int, int]], b: Sequence[Tuple[int, int]]) -> float:
    set_a = set((int(x), int(y)) for x, y in a)
    set_b = set((int(x), int(y)) for x, y in b)
    return float(len(set_a & set_b) / max(1, len(set_a | set_b)))


def _assign_mask(context, mask: np.ndarray, n_tracks: int, n_dets: int) -> Dict[str, object]:
    source_assignments, component_rows, repair_count, _ = assign_with_feasibility_aware_mask(context, mask)
    matches = source_to_track_matches(source_assignments, context.swapped, n_tracks, n_dets)
    subset = assignment_subset_of_candidates(np.asarray(source_assignments, dtype=np.int64), mask)
    full_cost = float((mask.shape[0] ** 3) * (mask.shape[1] ** 3)) if mask.size else 1.0
    comp_cost = sum(float(int(row["n_tracks_component"]) ** 3 * int(row["n_detections_component"]) ** 3) for row in component_rows)
    return {
        "matches": matches,
        "source_assignments": [(int(src), int(tgt)) for src, tgt in source_assignments],
        "repair_count": int(repair_count),
        "candidate_reduction_ratio": float(1.0 - int(mask.sum()) / max(1, mask.shape[0] * mask.shape[1])),
        "component_cost_reduction_ratio": float(1.0 - comp_cost / full_cost) if full_cost else 0.0,
        "assignment_subset_of_candidates": bool(subset),
        "invariant_passed": bool(subset and not context.has_nan and not context.has_inf),
    }


def _risk_config(args: argparse.Namespace) -> RiskConfig:
    return RiskConfig(
        low_affinity_margin=args.low_affinity_margin,
        low_mean_affinity_margin=args.low_affinity_margin,
        low_score_margin=args.low_score_margin,
        low_mean_score_margin=args.low_score_margin,
        max_singleton_ratio=0.5,
        max_rectangular_component_ratio=0.5,
        selected_score_threshold=0.05,
    )


def _adaptive_expand(context, tracks, detections, args, config):
    last = None
    last_mask = None
    last_risk = None
    final_k = int(args.base_k)
    for k in range(int(args.base_k), int(args.max_k) + 1):
        mask = expand_mask_to_k(context, k)
        assigned = _assign_mask(context, mask, len(tracks), len(detections))
        risk = compute_risk_assessment(context, mask, assigned["source_assignments"], k, args.max_k, config)
        last, last_mask, last_risk, final_k = assigned, mask, risk, int(k)
        risk_without_final = float(risk["risk_score"]) - float(risk["final_k_max_flag"])
        if risk_without_final < 1.0:
            break
    if float(last_risk["risk_score"]) >= 1.0:
        for k in range(final_k + 1, int(args.max_k) + 2):
            mask = expand_mask_to_k(context, k)
            assigned = _assign_mask(context, mask, len(tracks), len(detections))
            risk = compute_risk_assessment(context, mask, assigned["source_assignments"], k, args.max_k, config)
            last, last_mask, last_risk, final_k = assigned, mask, risk, int(k)
            if float(risk["risk_score"]) < 1.0:
                break
    return last_mask, last, last_risk, final_k


def _run_motion_strategy(strategy: str, tracks, detections, checkpoint_dir: str, args: argparse.Namespace) -> Dict[str, object]:
    if not tracks or not detections:
        return {"matches": [], "candidate_reduction_ratio": 0.0, "component_cost_reduction_ratio": 0.0, "invariant_passed": True, "assignment_subset_of_candidates": True, "repair_used": False, "fallback_triggered": False, "fallback_reason": "", "motion_union_triggered": False, "bbox_iou_used": False, "final_k": args.base_k, "risk": {"risk_score": 0.0}, "motion": selected_motion_stats([], np.zeros((0, 0)), np.zeros((0, 0)), args.low_iou_threshold, args.low_raw_cosine_threshold), "has_nan": False, "has_inf": False, "baseline_agreement": 1.0}
    context = prepare_fgap_context(tracks, detections, checkpoint_dir, args.operator, args.reid_thr)
    iou, cosine = oriented_motion_matrices(context, tracks, detections)
    bbox_iou_used = strategy == "adaptive_k_expand_on_risk_bbox_iou"
    if bbox_iou_used:
        context = with_iou_candidate_score(context, iou, args.gamma_iou)
    config = _risk_config(args)
    mask, assigned, risk, final_k = _adaptive_expand(context, tracks, detections, args, config)
    motion = selected_motion_stats(assigned["source_assignments"], iou, cosine, args.low_iou_threshold, args.low_raw_cosine_threshold)
    fallback = False
    fallback_reason = ""
    motion_union = False

    if strategy == "adaptive_k_motion_guarded":
        guard = (
            float(motion["min_selected_iou"]) < args.low_iou_threshold
            and float(motion["min_raw_cosine"]) < args.low_raw_cosine_threshold
            and (int(final_k) >= int(args.max_k) or float(risk["risk_score"]) >= 2.0)
        )
        if guard:
            fallback = True
            fallback_reason = "low_iou_low_cosine_high_risk"
    elif strategy == "adaptive_k_affinity_motion_union":
        motion_union = True
        mask = motion_union_mask(context, mask, iou, args.base_k)
        assigned = _assign_mask(context, mask, len(tracks), len(detections))
        risk = compute_risk_assessment(context, mask, assigned["source_assignments"], final_k, args.max_k, config)
        motion = selected_motion_stats(assigned["source_assignments"], iou, cosine, args.low_iou_threshold, args.low_raw_cosine_threshold)

    if fallback:
        src_assignments = [(int(src), int(tgt)) for src, tgt in context.baseline_result.assignment]
        matches = source_to_track_matches(src_assignments, context.swapped, len(tracks), len(detections))
        return {"matches": matches, "candidate_reduction_ratio": 0.0, "component_cost_reduction_ratio": 0.0, "invariant_passed": not context.has_nan and not context.has_inf, "assignment_subset_of_candidates": True, "repair_used": False, "fallback_triggered": True, "fallback_reason": fallback_reason, "motion_union_triggered": False, "bbox_iou_used": bbox_iou_used, "final_k": final_k, "risk": risk, "motion": motion, "has_nan": context.has_nan, "has_inf": context.has_inf, "baseline_agreement": 1.0}

    return {**assigned, "repair_used": bool(assigned["repair_count"]), "fallback_triggered": False, "fallback_reason": "", "motion_union_triggered": motion_union, "bbox_iou_used": bbox_iou_used, "final_k": final_k, "risk": risk, "motion": motion, "has_nan": context.has_nan, "has_inf": context.has_inf, "baseline_agreement": _agreement(assigned["matches"], context.baseline_matches)}


def _run_sequence(sequence, strategy, frames, detections_by_frame, checkpoint_dir, args, baseline_info=None):
    manager = SmokeTrackManager(max_age=args.max_age, n_init=args.n_init)
    out_rows, stats, frame_info, motion_logs, switch_logs = [], [], {}, [], []
    for frame in frames:
        detections = detections_by_frame.get(frame, [])
        manager.predict()
        tracks = manager.active_tracks()
        switch_before = sum(int(track.id_switches) for track in manager.all_tracks)
        if strategy == "baseline_full_gm_adapter":
            matches, meta = baseline_full_gm_matches(tracks, detections, checkpoint_dir, reid_thr=args.reid_thr)
            result = {"matches": matches, "candidate_reduction_ratio": 0.0, "component_cost_reduction_ratio": 0.0, "invariant_passed": bool(meta["invariant_passed"]), "assignment_subset_of_candidates": bool(meta["assignment_subset_of_candidates"]), "repair_used": False, "fallback_triggered": False, "fallback_reason": "", "motion_union_triggered": False, "bbox_iou_used": False, "final_k": args.base_k, "risk": {"risk_score": 0.0}, "motion": {"mean_selected_iou": 0.0, "min_selected_iou": 0.0, "low_iou_pair_count": 0, "mean_raw_cosine": 0.0, "min_raw_cosine": 0.0, "low_raw_cosine_pair_count": 0}, "has_nan": bool(meta["has_nan"]), "has_inf": bool(meta["has_inf"]), "baseline_agreement": 1.0}
        else:
            result = _run_motion_strategy(strategy, tracks, detections, checkpoint_dir, args)
            matches = result["matches"]
        manager.apply_matches(detections, matches)
        switch_events = int(sum(int(track.id_switches) for track in manager.all_tracks) - switch_before)
        rows = _track_rows(sequence, strategy, int(frame), manager)
        out_rows.extend(rows)
        stats.append(result)
        frame_info[int(frame)] = {"switch_events": switch_events, "matches_list": [(int(a), int(b)) for a, b in matches]}
        if strategy != "baseline_full_gm_adapter":
            risk, motion = result["risk"], result["motion"]
            motion_logs.append({"sequence": sequence, "frame": int(frame), "strategy": strategy, "final_k": result["final_k"], "risk_score": risk.get("risk_score", 0.0), "candidate_reduction_ratio": result["candidate_reduction_ratio"], "component_cost_reduction_ratio": result["component_cost_reduction_ratio"], "mean_selected_iou": motion["mean_selected_iou"], "min_selected_iou": motion["min_selected_iou"], "low_iou_pair_count": motion["low_iou_pair_count"], "mean_raw_cosine": motion["mean_raw_cosine"], "min_raw_cosine": motion["min_raw_cosine"], "low_raw_cosine_pair_count": motion["low_raw_cosine_pair_count"], "fallback_triggered": result["fallback_triggered"], "fallback_reason": result["fallback_reason"], "motion_union_triggered": result["motion_union_triggered"], "bbox_iou_used": result["bbox_iou_used"], "invariant_passed": result["invariant_passed"], "assignment_subset_of_candidates": result["assignment_subset_of_candidates"]})
            base = baseline_info.get(int(frame), {}) if baseline_info else {}
            delta = switch_events - int(base.get("switch_events", 0))
            if delta > 0 or result["fallback_triggered"] or set(matches) != set(base.get("matches_list", [])):
                switch_logs.append({"sequence": sequence, "frame": int(frame), "strategy": strategy, "baseline_switches": int(base.get("switch_events", 0)), "strategy_switches": switch_events, "switch_delta": delta, "mean_selected_iou": motion["mean_selected_iou"], "min_selected_iou": motion["min_selected_iou"], "risk_score": risk.get("risk_score", 0.0), "diagnostic_note": "switch_delta_positive" if delta > 0 else "assignment_diff_or_motion_event"})
    summary = {"strategy": strategy, "sequence": sequence, "candidate_reduction_ratio": _mean(row["candidate_reduction_ratio"] for row in stats), "component_cost_reduction_ratio": _mean(row["component_cost_reduction_ratio"] for row in stats), "invariant_pass_rate": _mean(1.0 if row["invariant_passed"] else 0.0 for row in stats), "strict_assignment_subset_rate": _mean(1.0 if row["assignment_subset_of_candidates"] else 0.0 for row in stats), "repair_frame_rate": _mean(1.0 if row["repair_used"] else 0.0 for row in stats), "fallback_frame_rate": _mean(1.0 if row["fallback_triggered"] else 0.0 for row in stats), "mean_final_k": _mean(row["final_k"] for row in stats), "mean_risk_score": _mean(row["risk"].get("risk_score", 0.0) for row in stats), "high_risk_frame_rate": _mean(1.0 if row["risk"].get("risk_score", 0.0) >= 1.0 else 0.0 for row in stats), "mean_selected_iou": _mean(row["motion"]["mean_selected_iou"] for row in stats), "min_selected_iou": min(float(row["motion"]["min_selected_iou"]) for row in stats) if stats else 0.0, "low_iou_selected_pair_count": int(sum(int(row["motion"]["low_iou_pair_count"]) for row in stats)), "mean_raw_cosine": _mean(row["motion"]["mean_raw_cosine"] for row in stats), "min_raw_cosine": min(float(row["motion"]["min_raw_cosine"]) for row in stats) if stats else 0.0, "NaN_count": int(sum(bool(row["has_nan"]) for row in stats)), "Inf_count": int(sum(bool(row["has_inf"]) for row in stats)), "baseline_agreement": _mean(row["baseline_agreement"] for row in stats)}
    return out_rows, summary, frame_info, motion_logs, switch_logs


def _metric_row(strategy, sequence, metrics):
    return {"strategy": strategy, "sequence": sequence, "MOTA": metrics["mota"], "IDF1": metrics["idf1"], "IDP": metrics["idp"], "IDR": metrics["idr"], "precision": metrics["precision"], "recall": metrics["recall"], "FP": metrics["num_false_positives"], "misses": metrics["num_misses"], "switches": metrics["num_switches"], "fragmentations": metrics["num_fragmentations"], "frames_evaluated": metrics["frames_evaluated"]}


def _comparison_rows(metric_rows):
    by_seq = {}
    for row in metric_rows:
        by_seq.setdefault(row["sequence"], {})[row["strategy"]] = row
    out = []
    for sequence, rows in sorted(by_seq.items()):
        base = rows.get("baseline_full_gm_adapter")
        if not base:
            continue
        for strategy, row in sorted(rows.items()):
            if strategy == "baseline_full_gm_adapter":
                continue
            out.append({"sequence": sequence, "strategy": strategy, "baseline_MOTA": base["MOTA"], "strategy_MOTA": row["MOTA"], "delta_MOTA": float(row["MOTA"]) - float(base["MOTA"]), "baseline_IDF1": base["IDF1"], "strategy_IDF1": row["IDF1"], "delta_IDF1": float(row["IDF1"]) - float(base["IDF1"]), "baseline_switches": base["switches"], "strategy_switches": row["switches"], "delta_switches": float(row["switches"]) - float(base["switches"]), "baseline_misses": base["misses"], "strategy_misses": row["misses"], "delta_misses": float(row["misses"]) - float(base["misses"])})
    return out


def _add_overall(metric_rows, strategies):
    for strategy in ["baseline_full_gm_adapter"] + list(strategies):
        rows = [row for row in metric_rows if row["strategy"] == strategy and row["sequence"] != "OVERALL"]
        if not rows:
            continue
        aggregate = aggregate_metric_rows([{"frames_evaluated": r["frames_evaluated"], "mota": r["MOTA"], "idf1": r["IDF1"], "idp": r["IDP"], "idr": r["IDR"], "precision": r["precision"], "recall": r["recall"], "motp": 0.0, "mostly_tracked": 0.0, "mostly_lost": 0.0, "num_false_positives": r["FP"], "num_misses": r["misses"], "num_switches": r["switches"], "num_fragmentations": r["fragmentations"]} for r in rows])
        metric_rows.append(_metric_row(strategy, "OVERALL", aggregate))


def _write_report(path, command, metric_rows, comparison_rows, safety_rows):
    overall = [row for row in comparison_rows if row["sequence"] == "OVERALL"]
    safe = False
    for row in overall:
        safety = next((s for s in safety_rows if s["strategy"] == row["strategy"] and s["sequence"] != "OVERALL"), None)
        if float(row["delta_switches"]) <= 2 and float(row["delta_IDF1"]) >= -0.002 and float(row["delta_MOTA"]) >= -0.002:
            safe = True
    lines = ["# Stage 2H Motion Switch Control", "", f"Command: `{command}`", "Original GMTracker source files modified: no.", "Caveat: controlled internal evaluation, not official MOTChallenge benchmark.", "", "## Overall Deltas", "", "| strategy | dMOTA | dIDF1 | dSwitches |", "| --- | ---: | ---: | ---: |"]
    for row in overall:
        lines.append(f"| {row['strategy']} | {float(row['delta_MOTA']):+.4f} | {float(row['delta_IDF1']):+.4f} | {float(row['delta_switches']):+.0f} |")
    lines.extend(["", "## Safety", "", "| strategy | sequence | cand red | fallback | invariant | repair | NaN/Inf |", "| --- | --- | ---: | ---: | ---: | ---: | --- |"])
    for row in safety_rows:
        lines.append(f"| {row['strategy']} | {row['sequence']} | {float(row['candidate_reduction_ratio']):.4f} | {float(row['fallback_frame_rate']):.4f} | {float(row['invariant_pass_rate']):.4f} | {float(row['repair_frame_rate']):.4f} | {row['NaN_count']}/{row['Inf_count']} |")
    lines.extend(["", "## Conclusion", "", f"stage3_paper_table_preparation_safe: {str(safe).lower()}"])
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2H motion-aware switch control.")
    parser.add_argument("--mot_root", default="D:\\coding\\C\\MOT17\\train")
    parser.add_argument("--npy_root", default="npytrain_gt")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-02", "MOT17-05", "MOT17-09", "MOT17-10"])
    parser.add_argument("--max_frames", type=int, default=50)
    parser.add_argument("--max_age", type=int, default=100)
    parser.add_argument("--n_init", type=int, default=1)
    parser.add_argument("--operator", default="mean_mask")
    parser.add_argument("--reid_thr", type=float, default=-1.1)
    parser.add_argument("--checkpoint_policy", choices=["sequence_aware", "single"], default="sequence_aware")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    parser.add_argument("--strategies", nargs="+", default=["adaptive_k_expand_on_risk", "adaptive_k_expand_on_risk_bbox_iou", "adaptive_k_motion_guarded", "adaptive_k_affinity_motion_union"])
    parser.add_argument("--base_k", type=int, default=2)
    parser.add_argument("--max_k", type=int, default=4)
    parser.add_argument("--gamma_iou", type=float, default=0.25)
    parser.add_argument("--low_iou_threshold", type=float, default=0.01)
    parser.add_argument("--low_raw_cosine_threshold", type=float, default=0.30)
    parser.add_argument("--low_affinity_margin", type=float, default=0.03)
    parser.add_argument("--low_score_margin", type=float, default=0.03)
    parser.add_argument("--output_dir", default="outputs/fgap_stage2h_motion_switch_control")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    command = "python " + " ".join(sys.argv)
    result_root = os.path.join(args.output_dir, "results")
    gt_root = os.path.join(args.output_dir, "gt")
    metric_rows, safety_rows, motion_logs, switch_logs = [], [], [], []
    checkpoints = {}
    for sequence in args.sequences:
        ckpt = _select_checkpoint(args, sequence)
        if not _checkpoint_has_params(ckpt):
            raise RuntimeError(f"Missing checkpoint for {sequence}: {ckpt}")
        checkpoints[sequence] = ckpt
        dets = load_sequence_detections(args.npy_root, sequence, min_confidence=0.0)
        frames = sorted(dets.keys())[: args.max_frames]
        gt_file = os.path.join(gt_root, sequence, "gt", "gt.txt")
        write_gt_subset(select_gt_file(args.mot_root, sequence), gt_file, frames, keep_marked_only=True, pedestrian_classes=(1,))
        base_rows, base_summary, base_info, _, _ = _run_sequence(sequence, "baseline_full_gm_adapter", frames, dets, ckpt, args)
        base_path = os.path.join(result_root, "baseline_full_gm_adapter", f"{sequence}.txt")
        _write_mot_like(base_path, base_rows)
        safety_rows.append(base_summary)
        metric_rows.append(_metric_row("baseline_full_gm_adapter", sequence, evaluate_mot_style(gt_file, base_path, frames=frames)))
        for strategy in args.strategies:
            rows, summary, _, mlog, slog = _run_sequence(sequence, strategy, frames, dets, ckpt, args, baseline_info=base_info)
            path = os.path.join(result_root, strategy, f"{sequence}.txt")
            _write_mot_like(path, rows)
            safety_rows.append(summary)
            motion_logs.extend(mlog)
            switch_logs.extend(slog)
            metric_rows.append(_metric_row(strategy, sequence, evaluate_mot_style(gt_file, path, frames=frames)))
    if len(args.sequences) > 1:
        _add_overall(metric_rows, args.strategies)
    comparison = _comparison_rows(metric_rows)
    _write_csv(os.path.join(args.output_dir, "strategy_metric_results.csv"), METRIC_COLUMNS, metric_rows)
    _write_csv(os.path.join(args.output_dir, "strategy_metric_comparison.csv"), COMPARISON_COLUMNS, comparison)
    _write_csv(os.path.join(args.output_dir, "pruning_safety_summary.csv"), SAFETY_COLUMNS, safety_rows)
    _write_csv(os.path.join(args.output_dir, "motion_risk_frame_log.csv"), MOTION_LOG_COLUMNS, motion_logs)
    _write_csv(os.path.join(args.output_dir, "switch_frame_analysis.csv"), SWITCH_COLUMNS, switch_logs)
    payload = {"command": command, "checkpoint_dirs": checkpoints, "metric_rows": metric_rows, "comparison_rows": comparison, "safety_rows": safety_rows, "original_gmtracker_source_modified": False, "caveat": "controlled internal evaluation, not official MOTChallenge benchmark"}
    with open(os.path.join(args.output_dir, "stage2h_motion_switch_control_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2)
    _write_report(os.path.join(args.output_dir, "stage2h_motion_switch_control_report.md"), command, metric_rows, comparison, safety_rows)
    print(json.dumps(_json_safe({"metric_rows": len(metric_rows), "motion_rows": len(motion_logs), "switch_rows": len(switch_logs)}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
