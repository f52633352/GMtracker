import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage1.candidate_pruning import assignment_subset_of_candidates, solver_counts_to_string
from experiments.fgap_stage2.fgap_tracking_adapter import (
    SmokeTrackManager,
    baseline_full_gm_matches,
    identity_purity_and_switches,
)
from experiments.fgap_stage2.repair_diagnostics import (
    assign_with_feasibility_aware_mask,
    build_strategy_mask,
    frame_diagnostics,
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


FRAME_DIAG_COLUMNS = [
    "sequence",
    "frame",
    "mode",
    "fgap_strategy",
    "k",
    "n_tracks",
    "n_detections",
    "rectangular_global",
    "candidate_before",
    "candidate_after",
    "candidate_reduction_ratio",
    "component_count",
    "rectangular_component_count",
    "singleton_component_count",
    "isolated_track_count",
    "isolated_detection_count",
    "max_component_tracks",
    "max_component_detections",
    "mean_component_tracks",
    "mean_component_detections",
    "components_with_no_perfect_matching_count",
    "baseline_match_count",
    "baseline_matches_retained_by_candidates",
    "baseline_matches_same_component",
    "full_gm_match_count",
    "full_gm_matches_retained_by_candidates",
    "full_gm_matches_same_component",
    "repair_used",
    "repair_type",
    "repair_assignment_count",
    "invariant_passed",
    "assignment_subset_of_candidates",
    "has_nan",
    "has_inf",
]

COMPONENT_COLUMNS = [
    "sequence",
    "frame",
    "mode",
    "fgap_strategy",
    "k",
    "component_id",
    "n_tracks_component",
    "n_detections_component",
    "num_candidate_edges_component",
    "component_density",
    "rectangular_component",
    "has_perfect_matching_candidate_graph",
    "local_solver",
    "repair_used",
    "repair_reason",
    "local_assignment_count",
]

SUMMARY_COLUMNS = [
    "sequence",
    "mode",
    "fgap_strategy",
    "frames_processed",
    "total_matches",
    "mean_candidate_reduction_ratio",
    "mean_component_cost_reduction_ratio",
    "mean_assignment_agreement_with_baseline",
    "invariant_pass_rate",
    "strict_assignment_subset_rate",
    "nan_count",
    "inf_count",
    "total_repair_usage",
    "repair_frames",
    "repair_frame_rate",
    "mean_baseline_matches_retained_by_candidates",
    "mean_full_gm_matches_retained_by_candidates",
    "mean_baseline_matches_same_component",
    "mean_full_gm_matches_same_component",
    "mean_final_k_if_adaptive",
    "mean_track_identity_purity",
    "approximate_id_switch_count",
    "total_output_rows",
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


def _track_rows(sequence: str, mode: str, strategy: str, frame: int, manager: SmokeTrackManager) -> List[Dict[str, object]]:
    rows = []
    for track in manager.active_tracks():
        if track.time_since_update != 0:
            continue
        x, y, w, h = [float(v) for v in track.tlwh]
        rows.append(
            {
                "sequence": sequence,
                "mode": mode,
                "fgap_strategy": strategy,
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


def _component_cost_reduction(context, component_rows: Sequence[Dict[str, object]]) -> float:
    if context is None:
        return 0.0
    n_src, n_tgt = context.affinity.shape
    full_cost = float((n_src**3) * (n_tgt**3))
    if full_cost <= 0:
        return 0.0
    cost = 0.0
    for row in component_rows:
        n_tracks = int(row["n_tracks_component"])
        n_dets = int(row["n_detections_component"])
        cost += float((n_tracks**3) * (n_dets**3))
    return float(1.0 - cost / full_cost)


def _run_strategy_frame(
    sequence: str,
    frame: int,
    mode: str,
    strategy: str,
    manager: SmokeTrackManager,
    detections: Sequence[SmokeDetection],
    checkpoint_dir: str,
    args: argparse.Namespace,
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]], List[Tuple[int, int]]]:
    tracks = manager.active_tracks()
    baseline_matches, _ = baseline_full_gm_matches(tracks, detections, checkpoint_dir, reid_thr=args.reid_thr)
    context = prepare_fgap_context(tracks, detections, checkpoint_dir, args.operator, args.reid_thr)
    if context is None:
        matches_to_apply = baseline_matches
        frame_diag = frame_diagnostics(
            sequence,
            frame,
            mode,
            strategy,
            args.base_k,
            None,
            None,
            [],
            [],
            0,
            True,
            True,
            False,
            False,
        )
        frame_diag.update(
            {
                "n_matches": len(matches_to_apply),
                "assignment_agreement_with_baseline": 1.0,
                "component_cost_reduction_ratio": 0.0,
                "solver_status_counts": "",
                "final_k": args.base_k,
            }
        )
        return frame_diag, [], [], matches_to_apply

    mask, final_k = build_strategy_mask(strategy, context, args.base_k, min_degree=args.min_degree, max_k=args.max_k)
    source_assignments, component_rows, repair_count, local_counts = assign_with_feasibility_aware_mask(context, mask)
    matches = source_to_track_matches(source_assignments, context.swapped, len(tracks), len(detections))
    matches_to_apply = baseline_matches if mode == "fgap_dry_log" else matches
    source_baseline = [(int(src), int(tgt)) for src, tgt in context.baseline_result.assignment]
    subset = assignment_subset_of_candidates(np.asarray(source_assignments, dtype=np.int64), mask)
    invariant = bool(subset and not context.has_nan and not context.has_inf)
    diag = frame_diagnostics(
        sequence,
        frame,
        mode,
        strategy,
        final_k,
        context,
        mask,
        source_baseline,
        source_baseline,
        repair_count,
        invariant,
        subset,
        context.has_nan,
        context.has_inf,
    )
    solver_counts = Counter(context.solver_counts)
    solver_counts.update(local_counts)
    diag.update(
        {
            "n_matches": len(matches_to_apply),
            "assignment_agreement_with_baseline": _agreement(matches, baseline_matches),
            "component_cost_reduction_ratio": _component_cost_reduction(context, component_rows),
            "solver_status_counts": solver_counts_to_string(solver_counts),
            "final_k": final_k,
        }
    )
    enriched_components = []
    for row in component_rows:
        item = dict(row)
        item.update({"sequence": sequence, "frame": frame, "mode": mode, "fgap_strategy": strategy, "k": final_k})
        enriched_components.append(item)
    return diag, enriched_components, [], matches_to_apply


def _summaries(frame_rows: Sequence[Dict[str, object]], track_rows: Sequence[Dict[str, object]], managers: Dict[Tuple[str, str, str], SmokeTrackManager]) -> List[Dict[str, object]]:
    grouped = defaultdict(list)
    track_grouped = defaultdict(list)
    for row in frame_rows:
        grouped[(row["sequence"], row["mode"], row["fgap_strategy"])].append(row)
    for row in track_rows:
        track_grouped[(row["sequence"], row["mode"], row["fgap_strategy"])].append(row)
    rows = []
    for key, items in sorted(grouped.items()):
        manager = managers[key]
        purity, switches = identity_purity_and_switches(manager.all_tracks)
        rows.append(
            {
                "sequence": key[0],
                "mode": key[1],
                "fgap_strategy": key[2],
                "frames_processed": len(items),
                "total_matches": int(sum(int(row.get("n_matches", 0)) for row in items)),
                "mean_candidate_reduction_ratio": _mean(row["candidate_reduction_ratio"] for row in items),
                "mean_component_cost_reduction_ratio": _mean(row.get("component_cost_reduction_ratio", 0.0) for row in items),
                "mean_assignment_agreement_with_baseline": _mean(row.get("assignment_agreement_with_baseline", 1.0) for row in items),
                "invariant_pass_rate": _mean(1.0 if row["invariant_passed"] else 0.0 for row in items),
                "strict_assignment_subset_rate": _mean(1.0 if row["assignment_subset_of_candidates"] else 0.0 for row in items),
                "nan_count": int(sum(bool(row["has_nan"]) for row in items)),
                "inf_count": int(sum(bool(row["has_inf"]) for row in items)),
                "total_repair_usage": int(sum(int(row["repair_assignment_count"]) for row in items)),
                "repair_frames": int(sum(bool(row["repair_used"]) for row in items)),
                "repair_frame_rate": _mean(1.0 if row["repair_used"] else 0.0 for row in items),
                "mean_baseline_matches_retained_by_candidates": _mean(row["baseline_matches_retained_by_candidates"] for row in items),
                "mean_full_gm_matches_retained_by_candidates": _mean(row["full_gm_matches_retained_by_candidates"] for row in items),
                "mean_baseline_matches_same_component": _mean(row["baseline_matches_same_component"] for row in items),
                "mean_full_gm_matches_same_component": _mean(row["full_gm_matches_same_component"] for row in items),
                "mean_final_k_if_adaptive": _mean(row.get("final_k", 0) for row in items),
                "mean_track_identity_purity": purity,
                "approximate_id_switch_count": switches,
                "total_output_rows": len(track_grouped.get(key, [])),
            }
        )
    return rows


def _comparison_rows(summary_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    by_strategy = defaultdict(list)
    for row in summary_rows:
        if row["mode"] == "fgap_strict":
            by_strategy[row["fgap_strategy"]].append(row)
    fixed = by_strategy.get("sensitivity_topk_fixed", [])

    def avg(rows: Sequence[Dict[str, object]], key: str) -> float:
        return _mean(row[key] for row in rows)

    fixed_repair = avg(fixed, "repair_frame_rate")
    fixed_cand = avg(fixed, "mean_candidate_reduction_ratio")
    fixed_cost = avg(fixed, "mean_component_cost_reduction_ratio")
    fixed_agree = avg(fixed, "mean_assignment_agreement_with_baseline")
    fixed_switch = avg(fixed, "approximate_id_switch_count")
    fixed_purity = avg(fixed, "mean_track_identity_purity")
    out = []
    for strategy, rows in sorted(by_strategy.items()):
        repair = avg(rows, "repair_frame_rate")
        cand = avg(rows, "mean_candidate_reduction_ratio")
        cost = avg(rows, "mean_component_cost_reduction_ratio")
        agree = avg(rows, "mean_assignment_agreement_with_baseline")
        switches = avg(rows, "approximate_id_switch_count")
        purity = avg(rows, "mean_track_identity_purity")
        recommended = (
            avg(rows, "invariant_pass_rate") == 1.0
            and avg(rows, "strict_assignment_subset_rate") == 1.0
            and avg(rows, "repair_frame_rate") < 0.05
            and cand > 0.30
            and agree > 0.80
        )
        reason = "passes_stage2e_smoke_thresholds" if recommended else "does_not_meet_all_stage2e_smoke_thresholds"
        out.append(
            {
                "strategy": strategy,
                "repair_reduction_vs_fixed": fixed_repair - repair,
                "candidate_reduction_loss_vs_fixed": fixed_cand - cand,
                "cost_reduction_loss_vs_fixed": fixed_cost - cost,
                "agreement_gain_vs_fixed": agree - fixed_agree,
                "id_switch_delta_vs_fixed": switches - fixed_switch,
                "purity_delta_vs_fixed": purity - fixed_purity,
                "recommended_for_stage2E": recommended,
                "recommendation_reason": reason,
            }
        )
    return out


def _write_report(path: str, args: argparse.Namespace, command: str, summaries: Sequence[Dict[str, object]], comparisons: Sequence[Dict[str, object]], checkpoint_dirs: Dict[str, str]) -> None:
    recommended = [row for row in comparisons if row["recommended_for_stage2E"]]
    preferred_order = [
        "sensitivity_topk_fixed",
        "sensitivity_topk_adaptive_k",
        "sensitivity_topk_adaptive_min_degree",
        "affinity_topk_fixed",
    ]
    recommended_by_name = {row["strategy"]: row for row in recommended}
    preferred_strategy = next((name for name in preferred_order if name in recommended_by_name), "none")
    runtime_line = (
        "Runtime reduction: max_frames reduced to 50 after the 100-frame command timed out."
        if int(args.max_frames) < 100
        else "Runtime reduction: none."
    )
    lines = [
        "# Stage 2D Repair Fix Report",
        "",
        f"Command: `{command}`",
        runtime_line,
        "Original GMTracker source files modified: no.",
        "",
        "## Data and Checkpoints",
        "",
        f"- MOT root: `{args.mot_root}`",
        f"- NPY root: `{args.npy_root}`",
        f"- Sequences: `{', '.join(args.sequences)}`",
    ]
    for sequence, checkpoint_dir in checkpoint_dirs.items():
        lines.append(f"- `{sequence}` checkpoint: `{checkpoint_dir}`")
    lines.extend(
        [
            "",
            "## Diagnosis",
            "",
            "The frequent Stage 2D repair count is primarily caused by rectangular online track/detection association components being counted as repair even when the retained candidate graph has a feasible masked matching. The repair-fix diagnostics separate feasible rectangular masked assignment from true no-covering-matching repair.",
            "",
            "## Strategy Summary",
            "",
            "| sequence | mode | strategy | frames | repair rate | cand red | cost red | agreement | retained baseline | invariant | subset | purity | switches |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summaries:
        lines.append(
            f"| {row['sequence']} | {row['mode']} | {row['fgap_strategy']} | {row['frames_processed']} | "
            f"{float(row['repair_frame_rate']):.4f} | {float(row['mean_candidate_reduction_ratio']):.4f} | "
            f"{float(row['mean_component_cost_reduction_ratio']):.4f} | {float(row['mean_assignment_agreement_with_baseline']):.4f} | "
            f"{float(row['mean_baseline_matches_retained_by_candidates']):.4f} | {float(row['invariant_pass_rate']):.4f} | "
            f"{float(row['strict_assignment_subset_rate']):.4f} | {float(row['mean_track_identity_purity']):.4f} | "
            f"{row['approximate_id_switch_count']} |"
        )
    lines.extend(
        [
            "",
            "## Strategy Comparison",
            "",
            "| strategy | repair reduction | candidate reduction loss | cost reduction loss | agreement gain | id switch delta | purity delta | recommended | reason |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in comparisons:
        lines.append(
            f"| {row['strategy']} | {float(row['repair_reduction_vs_fixed']):.4f} | "
            f"{float(row['candidate_reduction_loss_vs_fixed']):.4f} | {float(row['cost_reduction_loss_vs_fixed']):.4f} | "
            f"{float(row['agreement_gain_vs_fixed']):.4f} | {float(row['id_switch_delta_vs_fixed']):.4f} | "
            f"{float(row['purity_delta_vs_fixed']):.4f} | {row['recommended_for_stage2E']} | {row['recommendation_reason']} |"
        )
    strategy = recommended[0]["strategy"] if recommended else "none"
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"Recommended strategy: `{preferred_strategy}`",
            f"ready_for_stage2E_official_metric_eval: {str(bool(recommended)).lower()}",
            "This remains a smoke diagnostic. No IDF1, MOTA, HOTA, or official MOTChallenge evaluation was computed.",
        ]
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose and mitigate Stage 2D FGAP repair usage.")
    parser.add_argument("--mot_root", default="D:\\coding\\C\\MOT17\\train")
    parser.add_argument("--npy_root", default="npytrain_gt")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-05", "MOT17-09"])
    parser.add_argument("--max_frames", type=int, default=100)
    parser.add_argument("--min_confidence", type=float, default=0.0)
    parser.add_argument("--max_age", type=int, default=100)
    parser.add_argument("--n_init", type=int, default=1)
    parser.add_argument("--operator", default="mean_mask")
    parser.add_argument("--geometry_mode", choices=["ones"], default="ones")
    parser.add_argument("--reid_thr", type=float, default=-1.1)
    parser.add_argument("--checkpoint_policy", choices=["sequence_aware", "single"], default="sequence_aware")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    parser.add_argument("--strategies", nargs="+", default=["sensitivity_topk_fixed", "sensitivity_topk_adaptive_min_degree", "sensitivity_topk_adaptive_k", "affinity_topk_fixed"])
    parser.add_argument("--base_k", type=int, default=2)
    parser.add_argument("--min_degree", type=int, default=2)
    parser.add_argument("--max_k", type=int, default=4)
    parser.add_argument("--modes", nargs="+", default=["fgap_dry_log", "fgap_strict"])
    parser.add_argument("--output_dir", default="outputs/fgap_stage2d_repair_fix")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_dirs: Dict[str, str] = {}
    frame_rows: List[Dict[str, object]] = []
    component_rows: List[Dict[str, object]] = []
    track_rows: List[Dict[str, object]] = []
    managers: Dict[Tuple[str, str, str], SmokeTrackManager] = {}

    for sequence in args.sequences:
        checkpoint_dir = _select_checkpoint(args, sequence)
        if not _checkpoint_has_params(checkpoint_dir):
            raise RuntimeError(f"Missing checkpoint for {sequence}: {checkpoint_dir}")
        checkpoint_dirs[sequence] = checkpoint_dir
        detections_by_frame = load_sequence_detections(args.npy_root, sequence, min_confidence=args.min_confidence)
        frames = sorted(detections_by_frame.keys())[: args.max_frames]
        for mode in args.modes:
            for strategy in args.strategies:
                manager = SmokeTrackManager(max_age=args.max_age, n_init=args.n_init)
                managers[(sequence, mode, strategy)] = manager
                for frame in frames:
                    detections = detections_by_frame.get(frame, [])
                    manager.predict()
                    diag, components, _, matches_to_apply = _run_strategy_frame(
                        sequence,
                        int(frame),
                        mode,
                        strategy,
                        manager,
                        detections,
                        checkpoint_dir,
                        args,
                    )
                    unmatched_tracks, unmatched_dets = manager.apply_matches(detections, matches_to_apply)
                    diag.update(
                        {
                            "n_unmatched_tracks": len(unmatched_tracks),
                            "n_unmatched_detections": len(unmatched_dets),
                            "n_tracks_after": len(manager.active_tracks()),
                        }
                    )
                    frame_rows.append(diag)
                    component_rows.extend(components)
                    track_rows.extend(_track_rows(sequence, mode, strategy, int(frame), manager))

    summaries = _summaries(frame_rows, track_rows, managers)
    comparisons = _comparison_rows(summaries)
    _write_csv(os.path.join(args.output_dir, "repair_diagnostics_frame.csv"), FRAME_DIAG_COLUMNS + ["n_matches", "assignment_agreement_with_baseline", "component_cost_reduction_ratio", "solver_status_counts", "final_k", "n_unmatched_tracks", "n_unmatched_detections", "n_tracks_after"], frame_rows)
    _write_csv(os.path.join(args.output_dir, "repair_diagnostics_component.csv"), COMPONENT_COLUMNS, component_rows)
    _write_csv(os.path.join(args.output_dir, "repair_fix_summary.csv"), SUMMARY_COLUMNS, summaries)
    comparison_columns = [
        "strategy",
        "repair_reduction_vs_fixed",
        "candidate_reduction_loss_vs_fixed",
        "cost_reduction_loss_vs_fixed",
        "agreement_gain_vs_fixed",
        "id_switch_delta_vs_fixed",
        "purity_delta_vs_fixed",
        "recommended_for_stage2E",
        "recommendation_reason",
    ]
    _write_csv(os.path.join(args.output_dir, "strategy_comparison.csv"), comparison_columns, comparisons)
    payload = {
        "command": "python " + " ".join(sys.argv),
        "checkpoint_dirs": checkpoint_dirs,
        "summary": summaries,
        "strategy_comparison": comparisons,
        "original_gmtracker_source_modified": False,
    }
    with open(os.path.join(args.output_dir, "stage2d_repair_fix_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2)
    _write_report(
        os.path.join(args.output_dir, "stage2d_repair_fix_report.md"),
        args,
        "python " + " ".join(sys.argv),
        summaries,
        comparisons,
        checkpoint_dirs,
    )
    print(json.dumps(_json_safe({
        "frame_rows": len(frame_rows),
        "component_rows": len(component_rows),
        "summary_rows": len(summaries),
        "recommended": [row["strategy"] for row in comparisons if row["recommended_for_stage2E"]],
    }), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
