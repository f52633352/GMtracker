import csv
import json
import os
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from experiments.fgap_stage1.candidate_pruning import (
    add_composite_sensitivity,
    assignment_subset_of_candidates,
    build_candidate_scores,
    connected_components,
    compute_node_sensitivity_scores,
)
from experiments.fgap_stage1.forgetting_probe import compute_probe_metrics, perturb_node_features
from experiments.fgap_stage1.gmtracker_debug_adapter import run_graphnet_debug
from experiments.fgap_stage1.sensitivity_metrics import minmax_normalize
from experiments.fgap_stage2.fgap_tracking_adapter import SmokeTrackManager, baseline_full_gm_matches
from experiments.fgap_stage2.motion_risk import motion_union_mask, oriented_motion_matrices, selected_motion_stats
from experiments.fgap_stage2.repair_diagnostics import FgapContext, assign_with_feasibility_aware_mask, source_to_track_matches
from experiments.fgap_stage2.run_stage2h_motion_switch_control import _agreement, _risk_config, _track_rows
from experiments.fgap_stage2.selective_fallback_risk import compute_risk_assessment, expand_mask_to_k
from experiments.fgap_stage2.tracking_smoke_dataset import SmokeDetection


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str, payload: Dict[str, object]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def mean(values: Iterable[float]) -> float:
    values = [float(value) for value in values]
    return float(np.mean(values)) if values else 0.0


@dataclass
class ProfileState:
    enable_cache: bool = False
    graphnet_call_count: int = 0
    cvxpy_scs_call_count: int = 0
    model_load_count: int = 0
    checkpoint_load_count: int = 0
    cpu_scs_fallback_count: int = 0
    solver_times_ms: List[float] = field(default_factory=list)
    model_cache_hits: int = 0
    model_cache_misses: int = 0
    model_cache: Dict[str, object] = field(default_factory=dict)

    def snapshot(self) -> Dict[str, object]:
        return {
            "graphnet_call_count": self.graphnet_call_count,
            "cvxpy_scs_call_count": self.cvxpy_scs_call_count,
            "model_load_count": self.model_load_count,
            "checkpoint_load_count": self.checkpoint_load_count,
            "cpu_scs_fallback_count": self.cpu_scs_fallback_count,
            "solver_times_len": len(self.solver_times_ms),
            "solver_times_sum": float(sum(self.solver_times_ms)),
            "solver_times_max": float(max(self.solver_times_ms)) if self.solver_times_ms else 0.0,
            "model_cache_hits": self.model_cache_hits,
            "model_cache_misses": self.model_cache_misses,
        }


def diff_counts(after: Dict[str, object], before: Dict[str, object]) -> Dict[str, object]:
    out = {}
    for key in after:
        if isinstance(after[key], (int, float)):
            out[key] = float(after[key]) - float(before.get(key, 0))
    solver_count = int(out.get("solver_times_len", 0))
    solver_sum = float(out.get("solver_times_sum", 0.0))
    out["mean_solver_ms"] = solver_sum / solver_count if solver_count else 0.0
    out["max_solver_ms_single_call"] = max(0.0, float(after.get("solver_times_max", 0.0)))
    return out


@contextmanager
def graphnet_profile_context(state: ProfileState):
    import experiments.fgap_stage1.gmtracker_debug_adapter as adapter

    original_load = adapter._load_or_init_model
    original_solve = adapter._solve_qp

    def cached_load(checkpoint_dir, metadata):
        state.graphnet_call_count += 1
        cache_key = os.path.abspath(checkpoint_dir) if checkpoint_dir else "__identity__"
        if state.enable_cache and cache_key in state.model_cache:
            state.model_cache_hits += 1
            model = state.model_cache[cache_key]
            params_path = os.path.join(checkpoint_dir, "params.pt") if checkpoint_dir else None
            metadata["checkpoint_mode"] = "checkpoint" if params_path and os.path.exists(params_path) else "identity_cross_graph_no_checkpoint"
            metadata["checkpoint_path"] = params_path
            metadata["model_cache_hit"] = True
            return model
        state.model_cache_misses += 1
        state.model_load_count += 1
        model = original_load(checkpoint_dir, metadata)
        if metadata.get("checkpoint_mode") == "checkpoint":
            state.checkpoint_load_count += 1
        if state.enable_cache:
            state.model_cache[cache_key] = model
        metadata["model_cache_hit"] = False
        return model

    def profiled_solve(*args, **kwargs):
        state.cvxpy_scs_call_count += 1
        score, status, elapsed_ms = original_solve(*args, **kwargs)
        state.solver_times_ms.append(float(elapsed_ms))
        if status == "cpu_scs_fallback":
            state.cpu_scs_fallback_count += 1
        return score, status, elapsed_ms

    adapter._load_or_init_model = cached_load
    adapter._solve_qp = profiled_solve
    try:
        yield
    finally:
        adapter._load_or_init_model = original_load
        adapter._solve_qp = original_solve


class Timer:
    def __init__(self):
        self.values: Dict[str, float] = Counter()

    @contextmanager
    def section(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.values[name] = float(self.values.get(name, 0.0) + (time.perf_counter() - start) * 1000.0)


def _dummy_gt_perm(n_src: int, n_tgt: int) -> np.ndarray:
    if n_tgt <= 0:
        return np.zeros((n_src,), dtype=np.int64)
    return np.asarray([idx % n_tgt for idx in range(n_src)], dtype=np.int64)


def _run_graphnet_or_swapped(track_features: np.ndarray, det_features: np.ndarray, checkpoint_dir: Optional[str], reid_thr: float):
    if track_features.shape[0] >= det_features.shape[0]:
        return run_graphnet_debug(track_features, det_features, checkpoint_dir=checkpoint_dir, seq_name="MOT17-05", reid_thr=reid_thr), False
    return run_graphnet_debug(det_features, track_features, checkpoint_dir=checkpoint_dir, seq_name="MOT17-05", reid_thr=reid_thr), True


def _top1_top2_margin(matrix: np.ndarray, axis: int) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.size == 0 or values.shape[axis] < 2:
        other = values.shape[1 - axis] if values.ndim == 2 else 0
        return np.ones((other,), dtype=np.float64)
    sorted_values = np.sort(values, axis=axis)
    if axis == 1:
        return sorted_values[:, -1] - sorted_values[:, -2]
    return sorted_values[-1, :] - sorted_values[-2, :]


def _budgeted_node_sensitivity(
    src_features: np.ndarray,
    tgt_features: np.ndarray,
    dummy_gt: np.ndarray,
    baseline,
    checkpoint_dir: Optional[str],
    operator: str,
    seed: int,
    probe_budget_nodes: int,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, object]], Counter]:
    graphpack = baseline.graphpack
    affinity_source = graphpack.B_solver if graphpack and graphpack.B_solver is not None else graphpack.B_raw
    affinity = minmax_normalize(np.asarray(affinity_source, dtype=np.float64).reshape(-1)).reshape(affinity_source.shape)
    src_margin = _top1_top2_margin(affinity, axis=1)
    tgt_margin = _top1_top2_margin(affinity, axis=0)
    src_est = 1.0 - minmax_normalize(src_margin)
    tgt_est = 1.0 - minmax_normalize(tgt_margin)
    budget = max(0, int(probe_budget_nodes))
    candidates: List[Tuple[float, str, int]] = []
    candidates.extend((float(src_est[idx]), "src", idx) for idx in range(len(src_est)))
    candidates.extend((float(tgt_est[idx]), "tgt", idx) for idx in range(len(tgt_est)))
    selected = sorted(candidates, key=lambda item: (-item[0], item[1], item[2]))[:budget]
    probe_rows: List[Dict[str, object]] = []
    solver_counts = Counter()
    score_updates = {"src": {}, "tgt": {}}
    for _, side, node_idx in selected:
        perturbation = perturb_node_features(src_features, tgt_features, side=side, node_idx=node_idx, operator=operator, case_seed=seed)
        perturbed = run_graphnet_debug(
            perturbation.src_features,
            perturbation.tgt_features,
            checkpoint_dir=checkpoint_dir,
            seq_name="MOT17-05",
            reid_thr=-1.1,
        )
        solver_counts.update([perturbed.solver_status])
        metrics = compute_probe_metrics(baseline, perturbed, dummy_gt)
        probe_rows.append({"side": side, "operator": operator, "node_idx": node_idx, "sensitivity_score": 0.0, **metrics})
        score_updates[side][node_idx] = float(metrics["score_l1"])
    if score_updates["src"]:
        src_exact = minmax_normalize(np.asarray(list(score_updates["src"].values()), dtype=np.float64))
        for key, value in zip(score_updates["src"].keys(), src_exact):
            src_est[int(key)] = max(float(src_est[int(key)]), float(value))
    if score_updates["tgt"]:
        tgt_exact = minmax_normalize(np.asarray(list(score_updates["tgt"].values()), dtype=np.float64))
        for key, value in zip(score_updates["tgt"].keys(), tgt_exact):
            tgt_est[int(key)] = max(float(tgt_est[int(key)]), float(value))
    return minmax_normalize(src_est), minmax_normalize(tgt_est), probe_rows, solver_counts


def prepare_profiled_context(
    tracks: Sequence[object],
    detections: Sequence[SmokeDetection],
    checkpoint_dir: Optional[str],
    operator: str,
    reid_thr: float,
    sensitivity_mode: str,
    probe_budget_nodes: int,
    timer: Timer,
) -> Tuple[Optional[FgapContext], Dict[str, object]]:
    meta = {
        "num_src_nodes_probed": 0,
        "num_tgt_nodes_probed": 0,
        "total_probe_runs": 0,
        "exact_sensitivity_used": sensitivity_mode == "exact",
        "cached_sensitivity_used": False,
    }
    if not tracks or not detections:
        return None, meta
    track_features = np.vstack([track.feature for track in tracks]).astype(np.float32)
    det_features = np.vstack([det.feature for det in detections]).astype(np.float32)
    with timer.section("graphpack_clean_ms"):
        baseline, swapped = _run_graphnet_or_swapped(track_features, det_features, checkpoint_dir, reid_thr)
    src_features = det_features if swapped else track_features
    tgt_features = track_features if swapped else det_features
    n_src, n_tgt = src_features.shape[0], tgt_features.shape[0]
    dummy_gt = _dummy_gt_perm(n_src, n_tgt)
    solver_counts = Counter([baseline.solver_status])
    with timer.section("forgetting_probe_ms"):
        if sensitivity_mode == "budgeted":
            src_sens, tgt_sens, _, sensitivity_counts = _budgeted_node_sensitivity(
                src_features,
                tgt_features,
                dummy_gt,
                baseline,
                checkpoint_dir,
                operator,
                seed=n_src * 1009 + n_tgt * 917,
                probe_budget_nodes=probe_budget_nodes,
            )
            meta["total_probe_runs"] = min(int(probe_budget_nodes), n_src + n_tgt)
            meta["num_src_nodes_probed"] = -1
            meta["num_tgt_nodes_probed"] = -1
        else:
            src_sens, tgt_sens, _, sensitivity_counts = compute_node_sensitivity_scores(
                src_features,
                tgt_features,
                dummy_gt,
                baseline,
                seed=n_src * 1009 + n_tgt * 917,
                operators=[operator],
                checkpoint_dir=checkpoint_dir,
                use_reranking=False,
                sigma=0.25,
                aggregation="mean",
            )
            meta["num_src_nodes_probed"] = n_src
            meta["num_tgt_nodes_probed"] = n_tgt
            meta["total_probe_runs"] = n_src + n_tgt
    solver_counts.update(sensitivity_counts)
    meta["src_sensitivity"] = np.asarray(src_sens, dtype=np.float64)
    meta["tgt_sensitivity"] = np.asarray(tgt_sens, dtype=np.float64)
    graphpack = baseline.graphpack
    affinity_source = graphpack.B_solver if graphpack and graphpack.B_solver is not None else graphpack.B_raw
    with timer.section("sensitivity_aggregation_ms"):
        pass
    with timer.section("candidate_scoring_ms"):
        affinity, sensitivity_pair, candidate_score = build_candidate_scores(affinity_source, src_sens, tgt_sens)
    has_nan = bool(np.isnan(affinity).any() or np.isnan(sensitivity_pair).any() or np.isnan(candidate_score).any() or np.isnan(baseline.score_map).any())
    has_inf = bool(np.isinf(affinity).any() or np.isinf(sensitivity_pair).any() or np.isinf(candidate_score).any() or np.isinf(baseline.score_map).any())
    baseline_matches = source_to_track_matches([(int(src), int(tgt)) for src, tgt in baseline.assignment], swapped, len(tracks), len(detections))
    return FgapContext(src_features, tgt_features, swapped, baseline, baseline_matches, affinity, sensitivity_pair, candidate_score, solver_counts, has_nan, has_inf), meta


def _assign_mask(context: FgapContext, mask: np.ndarray, n_tracks: int, n_dets: int, timer: Timer) -> Dict[str, object]:
    with timer.section("local_matching_ms"):
        source_assignments, component_rows, repair_count, _ = assign_with_feasibility_aware_mask(context, mask)
    matches = source_to_track_matches(source_assignments, context.swapped, n_tracks, n_dets)
    subset = assignment_subset_of_candidates(np.asarray(source_assignments, dtype=np.int64), mask)
    full_cost = float((mask.shape[0] ** 3) * (mask.shape[1] ** 3)) if mask.size else 1.0
    comp_cost = sum(float(int(row["n_tracks_component"]) ** 3 * int(row["n_detections_component"]) ** 3) for row in component_rows)
    return {
        "matches": matches,
        "source_assignments": [(int(src), int(tgt)) for src, tgt in source_assignments],
        "repair_count": int(repair_count),
        "component_rows": component_rows,
        "candidate_reduction_ratio": float(1.0 - int(mask.sum()) / max(1, mask.shape[0] * mask.shape[1])),
        "component_cost_reduction_ratio": float(1.0 - comp_cost / full_cost) if full_cost else 0.0,
        "component_cost_proxy": float(comp_cost),
        "assignment_subset_of_candidates": bool(subset),
        "invariant_passed": bool(subset and not context.has_nan and not context.has_inf),
    }


def run_profiled_fgap_strategy(
    tracks: Sequence[object],
    detections: Sequence[SmokeDetection],
    checkpoint_dir: Optional[str],
    args,
    timer: Timer,
) -> Dict[str, object]:
    if not tracks or not detections:
        return {
            "matches": [],
            "candidate_reduction_ratio": 0.0,
            "component_cost_reduction_ratio": 0.0,
            "component_cost_proxy": 0.0,
            "invariant_passed": True,
            "assignment_subset_of_candidates": True,
            "repair_used": False,
            "final_k": int(args.base_k),
            "risk": {"risk_score": 0.0},
            "motion": selected_motion_stats([], np.zeros((0, 0)), np.zeros((0, 0)), args.low_iou_threshold, getattr(args, "low_raw_cosine_threshold", 0.30)),
            "has_nan": False,
            "has_inf": False,
            "baseline_agreement": 1.0,
            "context": None,
            "mask": np.zeros((0, 0), dtype=bool),
            "component_rows": [],
            "probe_meta": {"num_src_nodes_probed": 0, "num_tgt_nodes_probed": 0, "total_probe_runs": 0, "exact_sensitivity_used": args.sensitivity_mode == "exact", "cached_sensitivity_used": False},
        }
    context, probe_meta = prepare_profiled_context(
        tracks,
        detections,
        checkpoint_dir,
        args.operator,
        args.reid_thr,
        args.sensitivity_mode,
        args.probe_budget_nodes,
        timer,
    )
    with timer.section("candidate_scoring_ms"):
        iou, cosine = oriented_motion_matrices(context, tracks, detections)
    config = _risk_config(args)
    last = None
    last_mask = None
    last_risk = None
    final_k = int(args.base_k)
    with timer.section("component_build_ms"):
        for k in range(int(args.base_k), int(args.max_k) + 1):
            mask = expand_mask_to_k(context, k)
            assigned = _assign_mask(context, mask, len(tracks), len(detections), timer)
            risk = compute_risk_assessment(context, mask, assigned["source_assignments"], k, args.max_k, config)
            last, last_mask, last_risk, final_k = assigned, mask, risk, int(k)
            risk_without_final = float(risk["risk_score"]) - float(risk["final_k_max_flag"])
            if risk_without_final < 1.0:
                break
        if float(last_risk["risk_score"]) >= 1.0:
            for k in range(final_k + 1, int(args.max_k) + 2):
                mask = expand_mask_to_k(context, k)
                assigned = _assign_mask(context, mask, len(tracks), len(detections), timer)
                risk = compute_risk_assessment(context, mask, assigned["source_assignments"], k, args.max_k, config)
                last, last_mask, last_risk, final_k = assigned, mask, risk, int(k)
                if float(risk["risk_score"]) < 1.0:
                    break
        if args.strategy == "adaptive_k_affinity_motion_union":
            last_mask = motion_union_mask(context, last_mask, iou, args.base_k)
            last = _assign_mask(context, last_mask, len(tracks), len(detections), timer)
            last_risk = compute_risk_assessment(context, last_mask, last["source_assignments"], final_k, args.max_k, config)
    motion = selected_motion_stats(last["source_assignments"], iou, cosine, args.low_iou_threshold, getattr(args, "low_raw_cosine_threshold", 0.30))
    return {
        **last,
        "repair_used": bool(last["repair_count"]),
        "final_k": int(final_k),
        "risk": last_risk,
        "motion": motion,
        "has_nan": context.has_nan,
        "has_inf": context.has_inf,
        "baseline_agreement": _agreement(last["matches"], context.baseline_matches),
        "context": context,
        "mask": last_mask,
        "probe_meta": probe_meta,
    }


def component_summary(mask: np.ndarray) -> Dict[str, object]:
    components = connected_components(mask) if mask.size else []
    src_sizes = [len(src) for src, _, _ in components]
    tgt_sizes = [len(tgt) for _, tgt, _ in components]
    rectangular = sum(1 for src, tgt, _ in components if len(src) != len(tgt))
    candidate_after = int(mask.sum()) if mask.size else 0
    candidate_before = int(mask.shape[0] * mask.shape[1]) if mask.size else 0
    return {
        "n_components": len(components),
        "max_component_tracks": max(src_sizes) if src_sizes else 0,
        "max_component_detections": max(tgt_sizes) if tgt_sizes else 0,
        "candidate_before": candidate_before,
        "candidate_after": candidate_after,
        "candidate_reduction_ratio": float(1.0 - candidate_after / max(1, candidate_before)),
        "rectangular_component_count": int(rectangular),
    }


def frame_profile_columns() -> List[str]:
    return [
        "sequence", "frame", "n_tracks", "n_detections", "n_active_tracks_before", "n_detections_current",
        "n_components", "max_component_tracks", "max_component_detections", "candidate_before", "candidate_after",
        "candidate_reduction_ratio", "component_cost_proxy", "qp_dim_full", "qp_dim_largest_component",
        "total_frame_ms", "data_loading_ms", "baseline_full_gm_ms", "fgap_total_ms", "checkpoint_or_model_load_ms",
        "graphpack_clean_ms", "forgetting_probe_ms", "sensitivity_aggregation_ms", "candidate_scoring_ms",
        "component_build_ms", "local_matching_ms", "metric_eval_ms", "output_write_ms", "graphnet_call_count",
        "cvxpy_scs_call_count", "direct_1x1_count", "hungarian_count", "masked_assignment_count", "model_load_count",
        "checkpoint_load_count", "cpu_scs_fallback_count", "max_solver_ms_single_call", "mean_solver_ms",
        "num_src_nodes_probed", "num_tgt_nodes_probed", "total_probe_runs", "operator", "exact_sensitivity_used",
        "cached_sensitivity_used", "invariant_passed", "assignment_subset_of_candidates", "has_nan", "has_inf",
    ]


def summarize_runtime(frame_rows: Sequence[Dict[str, object]], state: ProfileState, run_name: str, total_runtime_sec: float) -> Dict[str, object]:
    frames = len(frame_rows)
    return {
        "run_name": run_name,
        "frames": frames,
        "total_runtime_sec": float(total_runtime_sec),
        "avg_frame_ms": mean(float(row["total_frame_ms"]) for row in frame_rows),
        "avg_graphnet_calls_per_frame": mean(float(row["graphnet_call_count"]) for row in frame_rows),
        "avg_scs_calls_per_frame": mean(float(row["cvxpy_scs_call_count"]) for row in frame_rows),
        "avg_probe_runs_per_frame": mean(float(row["total_probe_runs"]) for row in frame_rows),
        "model_load_count": state.model_load_count,
        "checkpoint_load_count": state.checkpoint_load_count,
        "candidate_reduction": mean(float(row["candidate_reduction_ratio"]) for row in frame_rows),
        "invariant_pass_rate": mean(1.0 if row["invariant_passed"] in {True, "True", 1, "1"} else 0.0 for row in frame_rows),
        "NaN_count": int(sum(1 for row in frame_rows if row["has_nan"] in {True, "True", 1, "1"})),
        "Inf_count": int(sum(1 for row in frame_rows if row["has_inf"] in {True, "True", 1, "1"})),
        "notes": "approximate_budgeted_sensitivity" if any(not row["exact_sensitivity_used"] for row in frame_rows) else "exact_sensitivity",
    }


def write_runtime_outputs(output_dir: str, frame_rows: List[Dict[str, object]], solver_rows: List[Dict[str, object]], cache_rows: List[Dict[str, object]], state: ProfileState, run_name: str, total_runtime_sec: float) -> Dict[str, object]:
    ensure_dir(output_dir)
    write_csv(os.path.join(output_dir, "frame_profile.csv"), frame_profile_columns(), frame_rows)
    write_csv(os.path.join(output_dir, "mot17_04_frame_profile.csv"), frame_profile_columns(), frame_rows)
    write_csv(os.path.join(output_dir, "solver_profile.csv"), ["sequence", "frame", "graphnet_call_count", "cvxpy_scs_call_count", "cpu_scs_fallback_count", "mean_solver_ms", "max_solver_ms_single_call"], solver_rows)
    write_csv(os.path.join(output_dir, "cache_stats.csv"), ["cache_name", "enabled", "hits", "misses", "model_load_count", "checkpoint_load_count"], cache_rows)
    summary = summarize_runtime(frame_rows, state, run_name, total_runtime_sec)
    write_json(os.path.join(output_dir, "runtime_summary.json"), summary)

    timing_keys = ["baseline_full_gm_ms", "fgap_total_ms", "graphpack_clean_ms", "forgetting_probe_ms", "candidate_scoring_ms", "component_build_ms", "local_matching_ms"]
    timing_lines = "\n".join(f"- {key}: {mean(float(row[key]) for row in frame_rows):.2f} ms/frame" for key in timing_keys)
    slowest = sorted(frame_rows, key=lambda row: float(row["total_frame_ms"]), reverse=True)[:10]
    largest = sorted(frame_rows, key=lambda row: int(row["candidate_before"]), reverse=True)[:10]
    slow_lines = "\n".join(f"- frame {row['frame']}: {float(row['total_frame_ms']):.2f} ms, tracks={row['n_tracks']}, detections={row['n_detections']}, probes={row['total_probe_runs']}" for row in slowest)
    large_lines = "\n".join(f"- frame {row['frame']}: candidates={row['candidate_before']}, tracks={row['n_tracks']}, detections={row['n_detections']}, total_ms={float(row['total_frame_ms']):.2f}" for row in largest)
    dominates = "forgetting_probe_ms" if mean(float(row["forgetting_probe_ms"]) for row in frame_rows) >= mean(float(row["graphpack_clean_ms"]) for row in frame_rows) else "graphpack_clean_ms"
    report = f"""# Runtime Bottleneck Report

Run: `{run_name}`

## Summary

- Frames profiled: {summary['frames']}
- Total runtime: {summary['total_runtime_sec']:.2f} sec
- Average frame time: {summary['avg_frame_ms']:.2f} ms
- Average GraphNet calls/frame: {summary['avg_graphnet_calls_per_frame']:.2f}
- Average SCS calls/frame: {summary['avg_scs_calls_per_frame']:.2f}
- Average probe runs/frame: {summary['avg_probe_runs_per_frame']:.2f}
- Model loads: {state.model_load_count}
- Checkpoint loads: {state.checkpoint_load_count}
- Model cache hits/misses: {state.model_cache_hits}/{state.model_cache_misses}
- CPU SCS fallback calls: {state.cpu_scs_fallback_count}

## Average Timing By Category

{timing_lines}

## Top 10 Slowest Frames

{slow_lines}

## Top 10 Largest Graph Frames

{large_lines}

## Diagnosis

The dominant measured category is `{dominates}`. Exact sensitivity scales with one clean GraphNet call plus one perturbed GraphNet call per source and target node. If MOT17-04 frames have many active tracks and detections, this multiplies CVXPY/SCS calls and can dominate runtime.

Caching is exact-preserving for model/checkpoint reuse only; budgeted sensitivity is approximate and should not be mixed with exact controlled metric claims.
"""
    write_text(os.path.join(output_dir, "bottleneck_report.md"), report)
    write_text(os.path.join(output_dir, "runtime_summary.md"), report)
    return summary
