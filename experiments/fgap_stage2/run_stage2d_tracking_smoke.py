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

from experiments.fgap_stage2.fgap_tracking_adapter import (
    SmokeTrackManager,
    baseline_full_gm_matches,
    fgap_strict_matches,
    identity_purity_and_switches,
    match_difference_count,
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


FRAME_COLUMNS = [
    "sequence",
    "frame",
    "mode",
    "n_tracks_before",
    "n_detections",
    "n_matches",
    "n_unmatched_tracks",
    "n_unmatched_detections",
    "n_tracks_after",
    "candidate_reduction_ratio",
    "component_cost_reduction_ratio",
    "assignment_agreement_with_baseline",
    "invariant_passed",
    "assignment_subset_of_candidates",
    "solver_status_counts",
    "repair_usage_count",
    "has_nan",
    "has_inf",
    "checkpoint_dir",
]

TRACK_COLUMNS = [
    "sequence",
    "mode",
    "frame",
    "track_id",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "assigned_gt_id",
    "time_since_update",
    "track_age",
    "track_hits",
]

SUMMARY_COLUMNS = [
    "sequence",
    "mode",
    "frames_processed",
    "total_matches",
    "total_tracks_created",
    "total_tracks_deleted",
    "mean_active_tracks",
    "mean_candidate_reduction_ratio",
    "mean_component_cost_reduction_ratio",
    "mean_assignment_agreement_with_baseline",
    "invariant_pass_rate",
    "strict_assignment_subset_rate",
    "nan_count",
    "inf_count",
    "total_repair_usage",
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


def _write_mot_like(path: str, rows: Sequence[Dict[str, object]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                f"{int(row['frame'])},{int(row['track_id'])},{float(row['bbox_x']):.2f},{float(row['bbox_y']):.2f},"
                f"{float(row['bbox_w']):.2f},{float(row['bbox_h']):.2f},1,-1,-1,-1\n"
            )


def _track_rows(sequence: str, mode: str, frame: int, manager: SmokeTrackManager) -> List[Dict[str, object]]:
    rows = []
    for track in manager.active_tracks():
        if track.time_since_update != 0:
            continue
        x, y, w, h = [float(v) for v in track.tlwh]
        rows.append(
            {
                "sequence": sequence,
                "mode": mode,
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


def _mode_matches(
    mode: str,
    manager: SmokeTrackManager,
    detections: Sequence[SmokeDetection],
    checkpoint_dir: str,
    args: argparse.Namespace,
) -> Tuple[List[Tuple[int, int]], Dict[str, object], List[Tuple[int, int]]]:
    baseline_matches, baseline_stats = baseline_full_gm_matches(
        manager.active_tracks(),
        detections,
        checkpoint_dir=checkpoint_dir,
        reid_thr=args.reid_thr,
        use_reranking=args.use_reranking,
    )
    if mode == "baseline_original":
        return baseline_matches, baseline_stats, baseline_matches

    fgap_matches, fgap_stats = fgap_strict_matches(
        manager.active_tracks(),
        detections,
        checkpoint_dir=checkpoint_dir,
        k=args.fgap_k,
        operator=args.operator,
        reid_thr=args.reid_thr,
        use_reranking=args.use_reranking,
    )
    if mode == "fgap_dry_log":
        return baseline_matches, fgap_stats, fgap_matches
    if mode == "fgap_strict":
        return fgap_matches, fgap_stats, fgap_matches
    raise ValueError(f"Unknown mode: {mode}")


def _run_mode_for_sequence(
    sequence: str,
    mode: str,
    frames: Sequence[int],
    detections_by_frame: Dict[int, List[SmokeDetection]],
    checkpoint_dir: str,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], SmokeTrackManager, Dict[int, List[Tuple[int, int]]]]:
    manager = SmokeTrackManager(max_age=args.max_age, n_init=args.n_init)
    frame_rows: List[Dict[str, object]] = []
    track_rows: List[Dict[str, object]] = []
    proposed_matches_by_frame: Dict[int, List[Tuple[int, int]]] = {}

    for frame in frames:
        detections = detections_by_frame.get(frame, [])
        manager.predict()
        n_tracks_before = len(manager.active_tracks())
        matches, stats, proposed_matches = _mode_matches(mode, manager, detections, checkpoint_dir, args)
        proposed_matches_by_frame[int(frame)] = list(proposed_matches)
        unmatched_tracks, unmatched_dets = manager.apply_matches(detections, matches)
        agreement = 1.0
        if mode in {"fgap_dry_log", "fgap_strict"}:
            baseline_from_stats = stats.get("baseline_assignment")
            if baseline_from_stats is not None:
                agreement = _agreement_from_pairs(proposed_matches, baseline_from_stats)
        frame_rows.append(
            {
                "sequence": sequence,
                "frame": frame,
                "mode": mode,
                "n_tracks_before": n_tracks_before,
                "n_detections": len(detections),
                "n_matches": len(matches),
                "n_unmatched_tracks": len(unmatched_tracks),
                "n_unmatched_detections": len(unmatched_dets),
                "n_tracks_after": len(manager.active_tracks()),
                "candidate_reduction_ratio": stats.get("candidate_reduction_ratio", 0.0),
                "component_cost_reduction_ratio": stats.get("component_cost_reduction_ratio", 0.0),
                "assignment_agreement_with_baseline": agreement if mode != "baseline_original" else 1.0,
                "invariant_passed": stats.get("invariant_passed", True),
                "assignment_subset_of_candidates": stats.get("assignment_subset_of_candidates", True),
                "solver_status_counts": stats.get("solver_status_counts", ""),
                "repair_usage_count": stats.get("repair_usage_count", 0),
                "has_nan": stats.get("has_nan", False),
                "has_inf": stats.get("has_inf", False),
                "checkpoint_dir": checkpoint_dir,
            }
        )
        track_rows.extend(_track_rows(sequence, mode, frame, manager))

    return frame_rows, track_rows, manager, proposed_matches_by_frame


def _agreement_from_pairs(a: Sequence[Tuple[int, int]], b: Sequence[Tuple[int, int]]) -> float:
    set_a = set((int(x), int(y)) for x, y in a)
    set_b = set((int(x), int(y)) for x, y in b)
    denom = max(1, len(set_a | set_b))
    return float(len(set_a & set_b) / denom)


def _summary_rows(
    frame_rows: Sequence[Dict[str, object]],
    track_rows: Sequence[Dict[str, object]],
    managers: Dict[Tuple[str, str], SmokeTrackManager],
) -> List[Dict[str, object]]:
    grouped = defaultdict(list)
    track_grouped = defaultdict(list)
    for row in frame_rows:
        grouped[(row["sequence"], row["mode"])].append(row)
    for row in track_rows:
        track_grouped[(row["sequence"], row["mode"])].append(row)
    rows = []
    for key, items in sorted(grouped.items()):
        sequence, mode = key
        manager = managers[key]
        purity, switches = identity_purity_and_switches(manager.all_tracks)
        rows.append(
            {
                "sequence": sequence,
                "mode": mode,
                "frames_processed": len(items),
                "total_matches": int(sum(int(row["n_matches"]) for row in items)),
                "total_tracks_created": manager.total_created,
                "total_tracks_deleted": manager.total_deleted,
                "mean_active_tracks": _mean(row["n_tracks_after"] for row in items),
                "mean_candidate_reduction_ratio": _mean(row["candidate_reduction_ratio"] for row in items),
                "mean_component_cost_reduction_ratio": _mean(row["component_cost_reduction_ratio"] for row in items),
                "mean_assignment_agreement_with_baseline": _mean(row["assignment_agreement_with_baseline"] for row in items),
                "invariant_pass_rate": _mean(1.0 if row["invariant_passed"] else 0.0 for row in items),
                "strict_assignment_subset_rate": _mean(1.0 if row["assignment_subset_of_candidates"] else 0.0 for row in items),
                "nan_count": int(sum(bool(row["has_nan"]) for row in items)),
                "inf_count": int(sum(bool(row["has_inf"]) for row in items)),
                "total_repair_usage": int(sum(int(row["repair_usage_count"]) for row in items)),
                "mean_track_identity_purity": purity,
                "approximate_id_switch_count": switches,
                "total_output_rows": len(track_grouped.get(key, [])),
            }
        )
    return rows


def _failure_rows(
    frame_rows: Sequence[Dict[str, object]],
    baseline_track_rows: Dict[Tuple[str, str], List[Dict[str, object]]],
    track_rows_by_mode: Dict[Tuple[str, str], List[Dict[str, object]]],
) -> List[Dict[str, object]]:
    failures = []
    for row in frame_rows:
        reasons = []
        if not bool(row["invariant_passed"]):
            reasons.append("invariant_failed")
        if bool(row["has_nan"]) or bool(row["has_inf"]):
            reasons.append("nan_or_inf")
        if row["mode"] != "random_topk" and int(row["repair_usage_count"]) > 0:
            reasons.append("repair_used")
        if row["mode"] == "fgap_strict" and float(row["assignment_agreement_with_baseline"]) < 1.0:
            reasons.append("strict_assignment_differs")
        if reasons:
            item = dict(row)
            item["failure_reasons"] = ";".join(reasons)
            failures.append(item)

    for key, baseline_rows in baseline_track_rows.items():
        sequence, _ = key
        dry_rows = track_rows_by_mode.get((sequence, "fgap_dry_log"), [])
        if _mot_rows_signature(baseline_rows) != _mot_rows_signature(dry_rows):
            failures.append(
                {
                    "sequence": sequence,
                    "frame": "",
                    "mode": "fgap_dry_log",
                    "failure_reasons": "dry_log_output_differs_from_baseline",
                }
            )
    return failures


def _mot_rows_signature(rows: Sequence[Dict[str, object]]) -> List[Tuple[int, int, float, float, float, float]]:
    return [
        (
            int(row["frame"]),
            int(row["track_id"]),
            round(float(row["bbox_x"]), 3),
            round(float(row["bbox_y"]), 3),
            round(float(row["bbox_w"]), 3),
            round(float(row["bbox_h"]), 3),
        )
        for row in rows
    ]


def _write_report(
    path: str,
    args: argparse.Namespace,
    command: str,
    summary_rows: Sequence[Dict[str, object]],
    failure_rows: Sequence[Dict[str, object]],
    checkpoint_dirs: Dict[str, str],
) -> None:
    dry_equal = not any(row.get("mode") == "fgap_dry_log" and "dry_log_output_differs" in row.get("failure_reasons", "") for row in failure_rows)
    strict_rows = [row for row in summary_rows if row["mode"] == "fgap_strict"]
    dry_rows = [row for row in summary_rows if row["mode"] == "fgap_dry_log"]
    baseline_rows = [row for row in summary_rows if row["mode"] == "baseline_original"]
    non_random_repairs = sum(int(row["total_repair_usage"]) for row in summary_rows if row["mode"] != "baseline_original")
    ready = (
        sum(int(row["frames_processed"]) for row in baseline_rows) >= 50
        and dry_equal
        and all(float(row["invariant_pass_rate"]) == 1.0 for row in dry_rows + strict_rows)
        and all(int(row["nan_count"]) == 0 and int(row["inf_count"]) == 0 for row in summary_rows)
        and non_random_repairs <= 2
        and _mean(row["mean_assignment_agreement_with_baseline"] for row in strict_rows) >= 0.8
    )

    lines = [
        "# Stage 2D Tracking Smoke Report",
        "",
        f"Command: `{command}`",
        "Runtime reduction: none.",
        "Original GMTracker source files modified: no.",
        "Tracker backend: `minimal_experimental_track_manager`.",
        "Baseline association: `baseline_full_gm_adapter`.",
        "",
        "## Data and Checkpoints",
        "",
        f"- MOT root: `{args.mot_root}`",
        f"- NPY root: `{args.npy_root}`",
        f"- Sequences: `{', '.join(args.sequences)}`",
    ]
    for sequence, checkpoint_dir in checkpoint_dirs.items():
        lines.append(f"- `{sequence}` checkpoint: `{checkpoint_dir}`")
    lines.extend(["", "## Summary", ""])
    lines.append("| sequence | mode | frames | matches | created | deleted | active | cand red | cost red | agreement | invariant | subset | purity | switches | outputs |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary_rows:
        lines.append(
            f"| {row['sequence']} | {row['mode']} | {row['frames_processed']} | {row['total_matches']} | "
            f"{row['total_tracks_created']} | {row['total_tracks_deleted']} | {float(row['mean_active_tracks']):.2f} | "
            f"{float(row['mean_candidate_reduction_ratio']):.4f} | {float(row['mean_component_cost_reduction_ratio']):.4f} | "
            f"{float(row['mean_assignment_agreement_with_baseline']):.4f} | {float(row['invariant_pass_rate']):.4f} | "
            f"{float(row['strict_assignment_subset_rate']):.4f} | {float(row['mean_track_identity_purity']):.4f} | "
            f"{row['approximate_id_switch_count']} | {row['total_output_rows']} |"
        )
    lines.extend(
        [
            "",
            "## Safety Checks",
            "",
            f"- Baseline vs dry-log output equality: {dry_equal}",
            f"- Failure frame rows: {len(failure_rows)}",
            "- These are smoke metrics only; no IDF1, MOTA, or HOTA was computed.",
            "",
            "## Failure Frames",
            "",
        ]
    )
    if failure_rows:
        lines.append("| sequence | frame | mode | reasons |")
        lines.append("| --- | ---: | --- | --- |")
        for row in failure_rows[:50]:
            lines.append(f"| {row.get('sequence','')} | {row.get('frame','')} | {row.get('mode','')} | {row.get('failure_reasons','')} |")
    else:
        lines.append("No failure frames.")
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"ready_for_stage2E_metric_eval: {str(ready).lower()}",
            "This is only an integration smoke test. It does not claim tracking improvement or official MOT performance.",
        ]
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2D FGAP tracking integration smoke test.")
    parser.add_argument("--mot_root", default="D:\\coding\\C\\MOT17\\train")
    parser.add_argument("--npy_root", default="npytrain_gt")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-05", "MOT17-09"])
    parser.add_argument("--max_frames", type=int, default=100)
    parser.add_argument("--min_confidence", type=float, default=0.0)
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
    parser.add_argument("--modes", nargs="+", default=["baseline_original", "fgap_dry_log", "fgap_strict"])
    parser.add_argument("--use_reranking", action="store_true")
    parser.add_argument("--output_dir", default="outputs/fgap_stage2d_tracking_smoke")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    for mode in args.modes:
        os.makedirs(os.path.join(args.output_dir, mode), exist_ok=True)

    frame_rows: List[Dict[str, object]] = []
    track_rows: List[Dict[str, object]] = []
    managers: Dict[Tuple[str, str], SmokeTrackManager] = {}
    checkpoint_dirs: Dict[str, str] = {}
    track_rows_by_mode: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    baseline_track_rows: Dict[Tuple[str, str], List[Dict[str, object]]] = {}

    for sequence in args.sequences:
        checkpoint_dir = _select_checkpoint(args, sequence)
        if not _checkpoint_has_params(checkpoint_dir):
            raise RuntimeError(f"Missing checkpoint for {sequence}: {checkpoint_dir}")
        checkpoint_dirs[sequence] = checkpoint_dir
        detections_by_frame = load_sequence_detections(args.npy_root, sequence, min_confidence=args.min_confidence)
        frames = sorted(detections_by_frame.keys())[: args.max_frames]
        for mode in args.modes:
            rows, tracks, manager, _ = _run_mode_for_sequence(sequence, mode, frames, detections_by_frame, checkpoint_dir, args)
            frame_rows.extend(rows)
            track_rows.extend(tracks)
            managers[(sequence, mode)] = manager
            track_rows_by_mode[(sequence, mode)].extend(tracks)
            if mode == "baseline_original":
                baseline_track_rows[(sequence, mode)] = tracks
            _write_mot_like(os.path.join(args.output_dir, mode, f"{sequence}.txt"), tracks)

    summary_rows = _summary_rows(frame_rows, track_rows, managers)
    failure_rows = _failure_rows(frame_rows, baseline_track_rows, track_rows_by_mode)

    _write_csv(os.path.join(args.output_dir, "tracking_smoke_frame_log.csv"), FRAME_COLUMNS, frame_rows)
    _write_csv(os.path.join(args.output_dir, "tracking_smoke_track_log.csv"), TRACK_COLUMNS, track_rows)
    _write_csv(os.path.join(args.output_dir, "tracking_smoke_summary.csv"), SUMMARY_COLUMNS, summary_rows)
    failure_columns = sorted({key for row in failure_rows for key in row.keys()}) if failure_rows else ["sequence", "frame", "mode", "failure_reasons"]
    _write_csv(os.path.join(args.output_dir, "failure_frames.csv"), failure_columns, failure_rows)

    payload = {
        "command": "python " + " ".join(sys.argv),
        "tracker_backend": "minimal_experimental_track_manager",
        "baseline_association": "baseline_full_gm_adapter",
        "checkpoint_dirs": checkpoint_dirs,
        "summary": summary_rows,
        "failure_frame_count": len(failure_rows),
        "original_gmtracker_source_modified": False,
    }
    with open(os.path.join(args.output_dir, "stage2d_tracking_smoke_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2)
    _write_report(
        os.path.join(args.output_dir, "stage2d_tracking_smoke_report.md"),
        args,
        "python " + " ".join(sys.argv),
        summary_rows,
        failure_rows,
        checkpoint_dirs,
    )
    print(json.dumps(_json_safe({
        "frames_total": len(frame_rows),
        "track_rows": len(track_rows),
        "summary_rows": len(summary_rows),
        "failure_frames": len(failure_rows),
    }), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
