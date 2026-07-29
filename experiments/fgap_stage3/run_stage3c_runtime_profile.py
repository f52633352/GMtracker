import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List, Sequence

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage2.fgap_tracking_adapter import SmokeTrackManager, baseline_full_gm_matches
from experiments.fgap_stage2.run_stage2a_pairwise import (
    MOVING_SEQUENCES,
    STATIC_SEQUENCES,
    _default_moving_checkpoint,
    _default_static_checkpoint,
)
from experiments.fgap_stage2.tracking_smoke_dataset import load_sequence_detections
from experiments.fgap_stage3.runtime_profiler import (
    ProfileState,
    Timer,
    component_summary,
    diff_counts,
    ensure_dir,
    frame_profile_columns,
    graphnet_profile_context,
    mean,
    run_profiled_fgap_strategy,
    summarize_runtime,
    write_csv,
    write_json,
    write_runtime_outputs,
    write_text,
)


SUMMARY_RUNS = [
    ("MOT17-04 exact 5f no-cache", os.path.join("outputs", "fgap_stage3c_runtime_profile")),
    ("MOT17-04 exact 5f cache", os.path.join("outputs", "fgap_stage3c_runtime_profile_cached_5f")),
    ("MOT17-04 exact 10f cache", os.path.join("outputs", "fgap_stage3c_runtime_profile_cached_10f")),
    ("MOT17-04 exact 30f cache", os.path.join("outputs", "fgap_stage3c_runtime_profile_cached_30f")),
    ("MOT17-04 budgeted 30f cache", os.path.join("outputs", "fgap_stage3c_runtime_profile_budgeted_30f")),
]


def _select_checkpoint(args: argparse.Namespace, sequence: str) -> str:
    if args.checkpoint_policy != "sequence_aware":
        return args.checkpoint_dir
    if sequence in STATIC_SEQUENCES:
        return args.static_checkpoint_dir or _default_static_checkpoint()
    if sequence in MOVING_SEQUENCES:
        return args.moving_checkpoint_dir or _default_moving_checkpoint()
    return args.checkpoint_dir


def _write_mot_like(path: str, rows: Sequence[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                f"{int(row['frame'])},{int(row['track_id'])},{float(row['bbox_x']):.2f},{float(row['bbox_y']):.2f},"
                f"{float(row['bbox_w']):.2f},{float(row['bbox_h']):.2f},1,-1,-1,-1\n"
            )


def _track_rows(sequence: str, frame: int, manager: SmokeTrackManager) -> List[Dict[str, object]]:
    rows = []
    for track in manager.active_tracks():
        if track.time_since_update != 0:
            continue
        x, y, w, h = [float(v) for v in track.tlwh]
        rows.append({"sequence": sequence, "frame": int(frame), "track_id": int(track.track_id), "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h})
    return rows


def _component_solver_counts(component_rows: Sequence[Dict[str, object]]) -> Dict[str, int]:
    direct = 0
    hungarian = 0
    masked = 0
    for row in component_rows:
        solver = str(row.get("local_solver", ""))
        if solver == "direct_1x1":
            direct += 1
        if "hungarian" in solver:
            hungarian += 1
        if "masked" in solver or solver == "feasible_masked_assignment":
            masked += 1
    return {"direct_1x1_count": direct, "hungarian_count": hungarian, "masked_assignment_count": masked}


def run_profile(args: argparse.Namespace) -> Dict[str, object]:
    sequence = args.sequences[0]
    checkpoint_dir = _select_checkpoint(args, sequence)
    state = ProfileState(enable_cache=bool(args.enable_cache))
    output_rows = []
    frame_rows = []
    solver_rows = []
    cache_rows = []

    load_start = time.perf_counter()
    detections_by_frame = load_sequence_detections(args.npy_root, sequence, min_confidence=args.min_confidence)
    frames = sorted(detections_by_frame.keys())[: int(args.max_frames)]
    data_loading_ms_total = (time.perf_counter() - load_start) * 1000.0
    baseline_manager = SmokeTrackManager(max_age=args.max_age, n_init=args.n_init)
    fgap_manager = SmokeTrackManager(max_age=args.max_age, n_init=args.n_init)

    run_start = time.perf_counter()
    with graphnet_profile_context(state):
        for frame_idx, frame in enumerate(frames):
            frame_start = time.perf_counter()
            counts_before = state.snapshot()
            detections = detections_by_frame.get(frame, [])
            data_loading_ms = data_loading_ms_total if frame_idx == 0 else 0.0

            baseline_timer = Timer()
            baseline_manager.predict()
            baseline_tracks = baseline_manager.active_tracks()
            with baseline_timer.section("baseline_full_gm_ms"):
                baseline_matches, _ = baseline_full_gm_matches(baseline_tracks, detections, checkpoint_dir, reid_thr=args.reid_thr)
            baseline_manager.apply_matches(detections, baseline_matches)

            fgap_timer = Timer()
            fgap_manager.predict()
            tracks = fgap_manager.active_tracks()
            n_active_tracks_before = len(tracks)
            with fgap_timer.section("fgap_total_ms"):
                result = run_profiled_fgap_strategy(tracks, detections, checkpoint_dir, args, fgap_timer)
                fgap_manager.apply_matches(detections, result["matches"])
            output_rows.extend(_track_rows(sequence, int(frame), fgap_manager))

            counts_after = state.snapshot()
            delta = diff_counts(counts_after, counts_before)
            comp = component_summary(result["mask"])
            solver_comp = _component_solver_counts(result["component_rows"])
            total_frame_ms = (time.perf_counter() - frame_start) * 1000.0
            largest_dim = int(comp["max_component_tracks"]) * int(comp["max_component_detections"])
            row = {
                "sequence": sequence,
                "frame": int(frame),
                "n_tracks": int(n_active_tracks_before),
                "n_detections": int(len(detections)),
                "n_active_tracks_before": int(n_active_tracks_before),
                "n_detections_current": int(len(detections)),
                "n_components": comp["n_components"],
                "max_component_tracks": comp["max_component_tracks"],
                "max_component_detections": comp["max_component_detections"],
                "candidate_before": comp["candidate_before"],
                "candidate_after": comp["candidate_after"],
                "candidate_reduction_ratio": result["candidate_reduction_ratio"],
                "component_cost_proxy": result["component_cost_proxy"],
                "qp_dim_full": comp["candidate_before"],
                "qp_dim_largest_component": largest_dim,
                "total_frame_ms": total_frame_ms,
                "data_loading_ms": data_loading_ms,
                "baseline_full_gm_ms": baseline_timer.values.get("baseline_full_gm_ms", 0.0),
                "fgap_total_ms": fgap_timer.values.get("fgap_total_ms", 0.0),
                "checkpoint_or_model_load_ms": 0.0,
                "graphpack_clean_ms": fgap_timer.values.get("graphpack_clean_ms", 0.0),
                "forgetting_probe_ms": fgap_timer.values.get("forgetting_probe_ms", 0.0),
                "sensitivity_aggregation_ms": fgap_timer.values.get("sensitivity_aggregation_ms", 0.0),
                "candidate_scoring_ms": fgap_timer.values.get("candidate_scoring_ms", 0.0),
                "component_build_ms": fgap_timer.values.get("component_build_ms", 0.0),
                "local_matching_ms": fgap_timer.values.get("local_matching_ms", 0.0),
                "metric_eval_ms": 0.0,
                "output_write_ms": 0.0,
                "graphnet_call_count": int(delta.get("graphnet_call_count", 0)),
                "cvxpy_scs_call_count": int(delta.get("cvxpy_scs_call_count", 0)),
                "model_load_count": int(delta.get("model_load_count", 0)),
                "checkpoint_load_count": int(delta.get("checkpoint_load_count", 0)),
                "cpu_scs_fallback_count": int(delta.get("cpu_scs_fallback_count", 0)),
                "max_solver_ms_single_call": float(delta.get("max_solver_ms_single_call", 0.0)),
                "mean_solver_ms": float(delta.get("mean_solver_ms", 0.0)),
                **solver_comp,
                "num_src_nodes_probed": result["probe_meta"]["num_src_nodes_probed"],
                "num_tgt_nodes_probed": result["probe_meta"]["num_tgt_nodes_probed"],
                "total_probe_runs": result["probe_meta"]["total_probe_runs"],
                "operator": args.operator,
                "exact_sensitivity_used": bool(result["probe_meta"]["exact_sensitivity_used"]),
                "cached_sensitivity_used": bool(result["probe_meta"]["cached_sensitivity_used"]),
                "invariant_passed": bool(result["invariant_passed"]),
                "assignment_subset_of_candidates": bool(result["assignment_subset_of_candidates"]),
                "has_nan": bool(result["has_nan"]),
                "has_inf": bool(result["has_inf"]),
            }
            frame_rows.append(row)
            solver_rows.append({
                "sequence": sequence,
                "frame": int(frame),
                "graphnet_call_count": row["graphnet_call_count"],
                "cvxpy_scs_call_count": row["cvxpy_scs_call_count"],
                "cpu_scs_fallback_count": row["cpu_scs_fallback_count"],
                "mean_solver_ms": row["mean_solver_ms"],
                "max_solver_ms_single_call": row["max_solver_ms_single_call"],
            })

    total_runtime_sec = time.perf_counter() - run_start
    cache_rows.append({
        "cache_name": "graphnet_model_checkpoint",
        "enabled": bool(args.enable_cache),
        "hits": state.model_cache_hits,
        "misses": state.model_cache_misses,
        "model_load_count": state.model_load_count,
        "checkpoint_load_count": state.checkpoint_load_count,
    })
    summary = write_runtime_outputs(args.output_dir, frame_rows, solver_rows, cache_rows, state, args.run_name, total_runtime_sec)
    _write_mot_like(os.path.join(args.output_dir, "results", "fgap_profile", f"{sequence}.txt"), output_rows)
    update_runtime_comparison(os.path.dirname(args.output_dir) or "outputs")
    return summary


def _read_summary(path: str) -> Dict[str, object]:
    summary_path = os.path.join(path, "runtime_summary.json")
    if not os.path.exists(summary_path):
        return {}
    with open(summary_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def update_runtime_comparison(outputs_root: str) -> None:
    summary_dir = os.path.join(outputs_root, "fgap_stage3c_runtime_profile_summary")
    rows = []
    for run_name, folder in SUMMARY_RUNS:
        summary = _read_summary(folder)
        if not summary:
            continue
        summary = dict(summary)
        summary["run_name"] = run_name
        rows.append(summary)
    columns = [
        "run_name",
        "frames",
        "total_runtime_sec",
        "avg_frame_ms",
        "avg_graphnet_calls_per_frame",
        "avg_scs_calls_per_frame",
        "avg_probe_runs_per_frame",
        "model_load_count",
        "checkpoint_load_count",
        "candidate_reduction",
        "invariant_pass_rate",
        "NaN_count",
        "Inf_count",
        "notes",
    ]
    write_csv(os.path.join(summary_dir, "runtime_comparison.csv"), columns, rows)
    if rows:
        exact_cached = next((row for row in rows if "10f cache" in row["run_name"]), None)
        fastest = min(rows, key=lambda row: float(row.get("avg_frame_ms", 1e18)))
        text = "# Stage 3C Runtime Bottleneck Summary\n\n"
        text += "MOT17-04 runtime is dominated by repeated GraphNet/CVXPY calls from exact node-forgetting sensitivity. Exact sensitivity needs roughly one clean graph solve plus one perturbed graph solve per source and target node.\n\n"
        text += "## Runs\n\n"
        for row in rows:
            text += f"- {row['run_name']}: {row['frames']} frames, {float(row['total_runtime_sec']):.2f}s, {float(row['avg_graphnet_calls_per_frame']):.2f} GraphNet calls/frame, model loads={row['model_load_count']}, notes={row['notes']}\n"
        text += "\n## Recommendation\n\n"
        exact_cached_practical = (
            exact_cached
            and int(exact_cached.get("frames", 0)) >= 10
            and float(exact_cached.get("avg_frame_ms", 1e18)) <= 60000.0
        )
        if exact_cached_practical:
            text += "Exact cached mode is viable for at least 10 MOT17-04 frames under the current runtime budget. Use model/checkpoint caching for any further exact controlled run, but expect exact sensitivity to remain expensive on dense MOT17-04 frames.\n"
        elif exact_cached and int(exact_cached.get("frames", 0)) >= 10:
            text += "Exact cached mode produced a 10-frame profile, but it is not practical: average frame time is above 60 seconds and the run exceeded the intended short diagnostic budget. Budgeted sensitivity is needed for longer MOT17-04 profiling, or MOT17-04 should remain excluded from exact controlled tracking tables until the solver path is accelerated.\n"
        else:
            text += "Exact cached mode has not yet demonstrated 10-frame viability. Use budgeted sensitivity for profiling only, or exclude MOT17-04 from exact controlled tracking tables until runtime is addressed.\n"
        text += f"\nFastest completed run so far: `{fastest['run_name']}`.\n"
        write_text(os.path.join(summary_dir, "bottleneck_summary.md"), text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mot_root", default=r"D:\coding\C\MOT17\train")
    parser.add_argument("--npy_root", default="npytrain_gt")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-04"])
    parser.add_argument("--max_frames", type=int, default=5)
    parser.add_argument("--min_confidence", type=float, default=0.0)
    parser.add_argument("--max_age", type=int, default=100)
    parser.add_argument("--n_init", type=int, default=1)
    parser.add_argument("--operator", default="mean_mask")
    parser.add_argument("--reid_thr", type=float, default=-1.1)
    parser.add_argument("--checkpoint_policy", default="sequence_aware")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    parser.add_argument("--strategy", default="adaptive_k_affinity_motion_union")
    parser.add_argument("--base_k", type=int, default=2)
    parser.add_argument("--max_k", type=int, default=4)
    parser.add_argument("--gamma_iou", type=float, default=0.25)
    parser.add_argument("--low_iou_threshold", type=float, default=0.01)
    parser.add_argument("--low_raw_cosine_threshold", type=float, default=0.30)
    parser.add_argument("--low_affinity_margin", type=float, default=0.03)
    parser.add_argument("--low_score_margin", type=float, default=0.03)
    parser.add_argument("--sensitivity_mode", choices=["exact", "budgeted"], default="exact")
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--enable_cache", action="store_true")
    parser.add_argument("--profile_level", choices=["summary", "detailed"], default="detailed")
    parser.add_argument("--output_dir", default=os.path.join("outputs", "fgap_stage3c_runtime_profile"))
    parser.add_argument("--run_name", default=None)
    args = parser.parse_args()
    if len(args.sequences) != 1:
        raise ValueError("Stage 3C profiler expects one sequence per run.")
    if args.run_name is None:
        cache = "cache" if args.enable_cache else "no-cache"
        args.run_name = f"{args.sequences[0]} {args.sensitivity_mode} {args.max_frames}f {cache}"
    return args


def main() -> None:
    args = parse_args()
    summary = run_profile(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
