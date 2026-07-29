import os
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from experiments.fgap_stage2.fgap_tracking_adapter import SmokeTrackManager, baseline_full_gm_matches
from experiments.fgap_stage2.mot_style_metrics import evaluate_mot_style, select_gt_file, write_gt_subset
from experiments.fgap_stage2.run_stage2h_motion_switch_control import _metric_row, _write_mot_like
from experiments.fgap_stage2.tracking_smoke_dataset import load_sequence_detections
from experiments.fgap_stage3.runtime_profiler import (
    ProfileState,
    Timer,
    diff_counts,
    graphnet_profile_context,
    run_profiled_fgap_strategy,
)


def mean(values: Iterable[float]) -> float:
    values = [float(value) for value in values if value is not None and np.isfinite(float(value))]
    return float(np.mean(values)) if values else 0.0


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return float("nan")
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    unique = np.unique(values)
    for value in unique:
        idx = np.where(values == value)[0]
        if len(idx) > 1:
            ranks[idx] = float(np.mean(ranks[idx]))
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    return pearson(rankdata(np.asarray(a)), rankdata(np.asarray(b)))


def top_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    if len(a) == 0 or len(b) == 0:
        return 1.0
    k = max(1, min(int(k), len(a), len(b)))
    set_a = set(np.argsort(-np.asarray(a), kind="mergesort")[:k].tolist())
    set_b = set(np.argsort(-np.asarray(b), kind="mergesort")[:k].tolist())
    return float(len(set_a & set_b) / k)


def mask_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        return 0.0
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def assignment_agreement(a: Sequence[Tuple[int, int]], b: Sequence[Tuple[int, int]]) -> float:
    set_a = set((int(x), int(y)) for x, y in a)
    set_b = set((int(x), int(y)) for x, y in b)
    denom = max(1, len(set_a | set_b))
    return float(len(set_a & set_b) / denom)


def gt_accuracy(matches: Sequence[Tuple[int, int]], tracks: Sequence[object], detections: Sequence[object]) -> float:
    if not matches:
        return 0.0
    correct = 0
    total = 0
    for track_idx, det_idx in matches:
        if 0 <= int(track_idx) < len(tracks) and 0 <= int(det_idx) < len(detections):
            total += 1
            correct += int(int(tracks[int(track_idx)].last_gt_id) == int(detections[int(det_idx)].gt_id))
    return float(correct / total) if total else 0.0


def candidate_gt_retention(mask: np.ndarray, result: Dict[str, object], tracks: Sequence[object], detections: Sequence[object]) -> float:
    context = result.get("context")
    if context is None or mask.size == 0:
        return 1.0
    retained = []
    if context.swapped:
        # Source is detections, target is tracks.
        track_gt_to_idx = {int(track.last_gt_id): idx for idx, track in enumerate(tracks)}
        for det_idx, det in enumerate(detections):
            tgt_idx = track_gt_to_idx.get(int(det.gt_id))
            if tgt_idx is not None and det_idx < mask.shape[0] and tgt_idx < mask.shape[1]:
                retained.append(bool(mask[det_idx, tgt_idx]))
    else:
        det_gt_to_idx = {int(det.gt_id): idx for idx, det in enumerate(detections)}
        for track_idx, track in enumerate(tracks):
            tgt_idx = det_gt_to_idx.get(int(track.last_gt_id))
            if tgt_idx is not None and track_idx < mask.shape[0] and tgt_idx < mask.shape[1]:
                retained.append(bool(mask[track_idx, tgt_idx]))
    return float(np.mean(retained)) if retained else 1.0


def combined_sensitivity(result: Dict[str, object]) -> np.ndarray:
    meta = result.get("probe_meta", {})
    src = np.asarray(meta.get("src_sensitivity", []), dtype=np.float64)
    tgt = np.asarray(meta.get("tgt_sensitivity", []), dtype=np.float64)
    return np.concatenate([src, tgt]) if src.size or tgt.size else np.zeros((0,), dtype=np.float64)


def run_association_once(tracks, detections, checkpoint_dir: str, args, sensitivity_mode: str, budget: int, state: ProfileState) -> Tuple[Dict[str, object], Dict[str, object]]:
    before = state.snapshot()
    timer = Timer()
    start = time.perf_counter()
    local_args = argparse_like(args, sensitivity_mode=sensitivity_mode, probe_budget_nodes=budget)
    result = run_profiled_fgap_strategy(tracks, detections, checkpoint_dir, local_args, timer)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    counts = diff_counts(state.snapshot(), before)
    profile = {
        "runtime_ms": elapsed_ms,
        "graphnet_calls": int(counts.get("graphnet_call_count", 0)),
        "scs_calls": int(counts.get("cvxpy_scs_call_count", 0)),
        "probe_runs": int(result.get("probe_meta", {}).get("total_probe_runs", 0)),
        "model_load_count": int(counts.get("model_load_count", 0)),
        "checkpoint_load_count": int(counts.get("checkpoint_load_count", 0)),
        "mean_solver_ms": float(counts.get("mean_solver_ms", 0.0)),
        "cpu_scs_fallback_count": int(counts.get("cpu_scs_fallback_count", 0)),
    }
    return result, profile


def argparse_like(args, **updates):
    class Obj:
        pass
    out = Obj()
    for key, value in vars(args).items():
        setattr(out, key, value)
    for key, value in updates.items():
        setattr(out, key, value)
    return out


def paired_validation_for_sequence(sequence: str, frames_limit: int, budgets: Sequence[int], checkpoint_dir: str, args, state: ProfileState) -> List[Dict[str, object]]:
    detections_by_frame = load_sequence_detections(args.npy_root, sequence, min_confidence=0.0)
    frames = sorted(detections_by_frame.keys())[: int(frames_limit)]
    manager = SmokeTrackManager(max_age=args.max_age, n_init=args.n_init)
    rows: List[Dict[str, object]] = []
    for frame in frames:
        detections = detections_by_frame.get(frame, [])
        manager.predict()
        tracks = list(manager.active_tracks())
        if tracks and detections:
            exact, exact_profile = run_association_once(tracks, detections, checkpoint_dir, args, "exact", 0, state)
            exact_sens = combined_sensitivity(exact)
            for budget in budgets:
                budgeted, budget_profile = run_association_once(tracks, detections, checkpoint_dir, args, "budgeted", int(budget), state)
                budget_sens = combined_sensitivity(budgeted)
                k_top25 = max(1, int(np.ceil(0.25 * max(1, len(exact_sens)))))
                exact_acc = gt_accuracy(exact["matches"], tracks, detections)
                budget_acc = gt_accuracy(budgeted["matches"], tracks, detections)
                rows.append({
                    "sequence": sequence,
                    "frame": int(frame),
                    "budget": int(budget),
                    "n_tracks": len(tracks),
                    "n_detections": len(detections),
                    "spearman_sensitivity": spearman(exact_sens, budget_sens),
                    "pearson_sensitivity": pearson(exact_sens, budget_sens),
                    "top10_sensitivity_overlap": top_overlap(exact_sens, budget_sens, 10),
                    "top25_sensitivity_overlap": top_overlap(exact_sens, budget_sens, k_top25),
                    "mean_abs_sensitivity_diff": float(np.mean(np.abs(exact_sens - budget_sens))) if len(exact_sens) == len(budget_sens) and len(exact_sens) else 0.0,
                    "candidate_jaccard": mask_jaccard(exact["mask"], budgeted["mask"]),
                    "candidate_gt_retention_exact": candidate_gt_retention(exact["mask"], exact, tracks, detections),
                    "candidate_gt_retention_budgeted": candidate_gt_retention(budgeted["mask"], budgeted, tracks, detections),
                    "candidate_reduction_exact": exact["candidate_reduction_ratio"],
                    "candidate_reduction_budgeted": budgeted["candidate_reduction_ratio"],
                    "candidate_reduction_delta": float(budgeted["candidate_reduction_ratio"]) - float(exact["candidate_reduction_ratio"]),
                    "component_count_delta": len(budgeted.get("component_rows", [])) - len(exact.get("component_rows", [])),
                    "component_cost_reduction_delta": float(budgeted["component_cost_reduction_ratio"]) - float(exact["component_cost_reduction_ratio"]),
                    "assignment_agreement": assignment_agreement(exact["matches"], budgeted["matches"]),
                    "assignment_changed_frac": 1.0 - assignment_agreement(exact["matches"], budgeted["matches"]),
                    "method_accuracy_exact": exact_acc,
                    "method_accuracy_budgeted": budget_acc,
                    "accuracy_delta_budgeted_minus_exact": budget_acc - exact_acc,
                    "exact_frame_runtime_ms": exact_profile["runtime_ms"],
                    "budgeted_frame_runtime_ms": budget_profile["runtime_ms"],
                    "speedup_ratio": float(exact_profile["runtime_ms"] / max(1e-9, budget_profile["runtime_ms"])),
                    "exact_graphnet_calls": exact_profile["graphnet_calls"],
                    "budgeted_graphnet_calls": budget_profile["graphnet_calls"],
                    "exact_scs_calls": exact_profile["scs_calls"],
                    "budgeted_scs_calls": budget_profile["scs_calls"],
                    "exact_probe_runs": exact_profile["probe_runs"],
                    "budgeted_probe_runs": budget_profile["probe_runs"],
                    "invariant_pass": bool(exact["invariant_passed"] and budgeted["invariant_passed"]),
                    "strict_assignment_subset": bool(exact["assignment_subset_of_candidates"] and budgeted["assignment_subset_of_candidates"]),
                    "repair_rate": float(bool(exact["repair_used"]) or bool(budgeted["repair_used"])),
                    "has_nan": bool(exact["has_nan"] or budgeted["has_nan"]),
                    "has_inf": bool(exact["has_inf"] or budgeted["has_inf"]),
                })
        baseline_matches, _ = baseline_full_gm_matches(tracks, detections, checkpoint_dir, reid_thr=args.reid_thr)
        manager.apply_matches(detections, baseline_matches)
    return rows


def aggregate_budget_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    out = []
    keys = sorted(set((row["sequence"], int(row["budget"])) for row in rows))
    for sequence, budget in keys:
        group = [row for row in rows if row["sequence"] == sequence and int(row["budget"]) == budget]
        assignment = mean(row["assignment_agreement"] for row in group)
        jaccard = mean(row["candidate_jaccard"] for row in group)
        top25 = mean(row["top25_sensitivity_overlap"] for row in group)
        inv = mean(1.0 if row["invariant_pass"] else 0.0 for row in group)
        nan_count = int(sum(bool(row["has_nan"]) for row in group))
        inf_count = int(sum(bool(row["has_inf"]) for row in group))
        if assignment >= 0.98 and jaccard >= 0.80 and top25 >= 0.70 and inv == 1.0 and nan_count == 0 and inf_count == 0:
            recommendation = "acceptable"
        elif assignment >= 0.95 and inv == 1.0 and nan_count == 0 and inf_count == 0:
            recommendation = "diagnostic_only"
        else:
            recommendation = "not_validated"
        out.append({
            "sequence": sequence,
            "budget": budget,
            "frames": len(group),
            "mean_spearman_sensitivity": mean(row["spearman_sensitivity"] for row in group),
            "mean_top25_overlap": top25,
            "mean_candidate_jaccard": jaccard,
            "mean_assignment_agreement": assignment,
            "mean_accuracy_delta_vs_exact": mean(row["accuracy_delta_budgeted_minus_exact"] for row in group),
            "mean_candidate_reduction_delta": mean(row["candidate_reduction_delta"] for row in group),
            "mean_runtime_speedup": mean(row["speedup_ratio"] for row in group),
            "invariant_pass_rate": inv,
            "repair_rate": mean(row["repair_rate"] for row in group),
            "NaN_count": nan_count,
            "Inf_count": inf_count,
            "recommendation": recommendation,
        })
    return out


def select_budget(summary_rows: Sequence[Dict[str, object]]) -> Optional[int]:
    budgets = sorted(set(int(row["budget"]) for row in summary_rows))
    for budget in budgets:
        rows = [row for row in summary_rows if int(row["budget"]) == budget]
        if rows and all(row["recommendation"] == "acceptable" for row in rows):
            return budget
    return None


def run_budgeted_metric(sequence: str, budget: int, checkpoint_dir: str, args, state: ProfileState, output_dir: str) -> Dict[str, object]:
    detections_by_frame = load_sequence_detections(args.npy_root, sequence, min_confidence=0.0)
    frames = sorted(detections_by_frame.keys())[: int(args.max_frames)]
    gt_dir = os.path.join(output_dir, "gt", sequence, "gt")
    result_root = os.path.join(output_dir, "results")
    gt_file = os.path.join(gt_dir, "gt.txt")
    write_gt_subset(select_gt_file(args.mot_root, sequence), gt_file, frames, keep_marked_only=True, pedestrian_classes=(1,))

    metric_rows = []
    safety_rows = []
    for method in ("baseline_full_gm_adapter", "budgeted_adaptive_k_affinity_motion_union"):
        manager = SmokeTrackManager(max_age=args.max_age, n_init=args.n_init)
        rows = []
        stats = []
        start = time.perf_counter()
        for frame in frames:
            detections = detections_by_frame.get(frame, [])
            manager.predict()
            tracks = list(manager.active_tracks())
            if method == "baseline_full_gm_adapter":
                matches, meta = baseline_full_gm_matches(tracks, detections, checkpoint_dir, reid_thr=args.reid_thr)
                stat = {"candidate_reduction_ratio": 0.0, "component_cost_reduction_ratio": 0.0, "invariant_passed": meta["invariant_passed"], "assignment_subset_of_candidates": meta["assignment_subset_of_candidates"], "repair_used": False, "has_nan": meta["has_nan"], "has_inf": meta["has_inf"]}
            else:
                result, _ = run_association_once(tracks, detections, checkpoint_dir, args, "budgeted", budget, state)
                matches = result["matches"]
                stat = result
            manager.apply_matches(detections, matches)
            rows.extend(track_rows(sequence, int(frame), manager))
            stats.append(stat)
        runtime_sec = time.perf_counter() - start
        out_file = os.path.join(result_root, method, f"{sequence}.txt")
        _write_mot_like(out_file, rows)
        metrics = evaluate_mot_style(gt_file, out_file, frames=frames)
        metric_rows.append(_metric_row(method, sequence, metrics))
        safety_rows.append({
            "method": method,
            "sequence": sequence,
            "frames": len(frames),
            "runtime_sec": runtime_sec,
            "candidate_reduction": mean(row["candidate_reduction_ratio"] for row in stats),
            "component_cost_reduction": mean(row["component_cost_reduction_ratio"] for row in stats),
            "invariant_pass_rate": mean(1.0 if row["invariant_passed"] else 0.0 for row in stats),
            "strict_assignment_subset_rate": mean(1.0 if row["assignment_subset_of_candidates"] else 0.0 for row in stats),
            "repair_rate": mean(1.0 if row.get("repair_used", False) else 0.0 for row in stats),
            "NaN_count": int(sum(bool(row["has_nan"]) for row in stats)),
            "Inf_count": int(sum(bool(row["has_inf"]) for row in stats)),
        })
    return {"metric_rows": metric_rows, "safety_rows": safety_rows}


def track_rows(sequence: str, frame: int, manager: SmokeTrackManager) -> List[Dict[str, object]]:
    rows = []
    for track in manager.active_tracks():
        if track.time_since_update != 0:
            continue
        x, y, w, h = [float(v) for v in track.tlwh]
        rows.append({"sequence": sequence, "frame": int(frame), "track_id": int(track.track_id), "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h})
    return rows
