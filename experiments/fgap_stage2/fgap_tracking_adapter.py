from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from experiments.fgap_stage1.candidate_pruning import (
    apply_candidate_pruning,
    assignment_array,
    assignment_subset_of_candidates,
    build_candidate_scores,
    compute_node_sensitivity_scores,
    gt_pair_retention,
    gt_same_component_retention,
    run_component_matching,
    solver_counts_to_string,
)
from experiments.fgap_stage1.gmtracker_debug_adapter import run_graphnet_debug
from experiments.fgap_stage1.sensitivity_metrics import assignment_changed_fraction, has_nan_inf
from experiments.fgap_stage2.tracking_smoke_dataset import SmokeDetection


@dataclass
class SmokeTrack:
    track_id: int
    tlwh: np.ndarray
    feature: np.ndarray
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    gt_history: List[int] = field(default_factory=list)
    id_switches: int = 0
    deleted: bool = False

    @property
    def last_gt_id(self) -> int:
        return self.gt_history[-1] if self.gt_history else -1

    def predict(self) -> None:
        self.age += 1
        self.time_since_update += 1

    def update(self, detection: SmokeDetection) -> None:
        previous = self.last_gt_id
        if previous >= 0 and detection.gt_id >= 0 and previous != detection.gt_id:
            self.id_switches += 1
        self.tlwh = np.asarray(detection.tlwh, dtype=np.float32)
        self.feature = (0.8 * np.asarray(self.feature, dtype=np.float32) + 0.2 * np.asarray(detection.feature, dtype=np.float32)).astype(np.float32)
        norm = float(np.linalg.norm(self.feature))
        if norm > 1e-12:
            self.feature = (self.feature / norm).astype(np.float32)
        self.hits += 1
        self.time_since_update = 0
        self.gt_history.append(int(detection.gt_id))

    def mark_missed(self, max_age: int) -> None:
        if self.time_since_update > max_age:
            self.deleted = True


class SmokeTrackManager:
    backend_name = "minimal_experimental_track_manager"

    def __init__(self, max_age: int = 100, n_init: int = 1):
        self.max_age = int(max_age)
        self.n_init = int(n_init)
        self.tracks: List[SmokeTrack] = []
        self.all_tracks: List[SmokeTrack] = []
        self.next_id = 1
        self.total_created = 0
        self.total_deleted = 0

    def clone_empty(self) -> "SmokeTrackManager":
        return SmokeTrackManager(max_age=self.max_age, n_init=self.n_init)

    def predict(self) -> None:
        for track in self.tracks:
            track.predict()

    def initiate(self, detection: SmokeDetection) -> None:
        track = SmokeTrack(
            track_id=self.next_id,
            tlwh=np.asarray(detection.tlwh, dtype=np.float32),
            feature=np.asarray(detection.feature, dtype=np.float32),
            gt_history=[int(detection.gt_id)],
        )
        self.tracks.append(track)
        self.all_tracks.append(track)
        self.next_id += 1
        self.total_created += 1

    def apply_matches(self, detections: Sequence[SmokeDetection], matches: Sequence[Tuple[int, int]]) -> Tuple[List[int], List[int]]:
        matched_tracks = {int(track_idx) for track_idx, _ in matches}
        matched_dets = {int(det_idx) for _, det_idx in matches}
        for track_idx, det_idx in matches:
            if 0 <= int(track_idx) < len(self.tracks) and 0 <= int(det_idx) < len(detections):
                self.tracks[int(track_idx)].update(detections[int(det_idx)])
        unmatched_tracks = [idx for idx in range(len(self.tracks)) if idx not in matched_tracks]
        unmatched_dets = [idx for idx in range(len(detections)) if idx not in matched_dets]
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed(self.max_age)
        deleted_before = len([track for track in self.tracks if track.deleted])
        self.tracks = [track for track in self.tracks if not track.deleted]
        self.total_deleted += deleted_before
        for det_idx in unmatched_dets:
            self.initiate(detections[det_idx])
        return unmatched_tracks, unmatched_dets

    def active_tracks(self) -> List[SmokeTrack]:
        return [track for track in self.tracks if not track.deleted]


def _dummy_gt_perm(n_src: int, n_tgt: int) -> np.ndarray:
    if n_tgt <= 0:
        return np.zeros((n_src,), dtype=np.int64)
    return np.asarray([idx % n_tgt for idx in range(n_src)], dtype=np.int64)


def _invert_assignment(assignments: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    return [(int(tgt), int(src)) for src, tgt in assignments]


def _agreement(matches: Sequence[Tuple[int, int]], baseline_matches: Optional[Sequence[Tuple[int, int]]]) -> float:
    if baseline_matches is None:
        return 1.0
    base = set((int(a), int(b)) for a, b in baseline_matches)
    cur = set((int(a), int(b)) for a, b in matches)
    denom = max(1, len(base | cur))
    return float(len(base & cur) / denom)


def _run_graphnet_or_swapped(
    track_features: np.ndarray,
    det_features: np.ndarray,
    checkpoint_dir: Optional[str],
    reid_thr: float,
    use_reranking: bool,
) -> Tuple[object, bool]:
    n_tracks, n_dets = track_features.shape[0], det_features.shape[0]
    if n_tracks >= n_dets:
        result = run_graphnet_debug(
            track_features,
            det_features,
            checkpoint_dir=checkpoint_dir,
            seq_name="MOT17-05",
            reid_thr=reid_thr,
            use_reranking=use_reranking,
        )
        return result, False
    result = run_graphnet_debug(
        det_features,
        track_features,
        checkpoint_dir=checkpoint_dir,
        seq_name="MOT17-05",
        reid_thr=reid_thr,
        use_reranking=use_reranking,
    )
    return result, True


def baseline_full_gm_matches(
    tracks: Sequence[SmokeTrack],
    detections: Sequence[SmokeDetection],
    checkpoint_dir: Optional[str],
    reid_thr: float = -1.1,
    use_reranking: bool = False,
) -> Tuple[List[Tuple[int, int]], Dict[str, object]]:
    if not tracks or not detections:
        return [], {
            "candidate_reduction_ratio": 0.0,
            "component_cost_reduction_ratio": 0.0,
            "assignment_subset_of_candidates": True,
            "invariant_passed": True,
            "solver_status_counts": "",
            "repair_usage_count": 0,
            "has_nan": False,
            "has_inf": False,
        }
    track_features = np.vstack([track.feature for track in tracks]).astype(np.float32)
    det_features = np.vstack([det.feature for det in detections]).astype(np.float32)
    result, swapped = _run_graphnet_or_swapped(track_features, det_features, checkpoint_dir, reid_thr, use_reranking)
    assignments = [(int(src), int(tgt)) for src, tgt in result.assignment]
    matches = _invert_assignment(assignments) if swapped else assignments
    matches = [(track_idx, det_idx) for track_idx, det_idx in matches if track_idx < len(tracks) and det_idx < len(detections)]
    has_nan = bool(np.isnan(result.score_map).any())
    has_inf = bool(np.isinf(result.score_map).any())
    return matches, {
        "candidate_reduction_ratio": 0.0,
        "component_cost_reduction_ratio": 0.0,
        "assignment_subset_of_candidates": True,
        "invariant_passed": not has_nan and not has_inf,
        "solver_status_counts": solver_counts_to_string(Counter([result.solver_status])),
        "repair_usage_count": 0,
        "has_nan": has_nan,
        "has_inf": has_inf,
    }


def fgap_strict_matches(
    tracks: Sequence[SmokeTrack],
    detections: Sequence[SmokeDetection],
    checkpoint_dir: Optional[str],
    k: int = 2,
    operator: str = "mean_mask",
    reid_thr: float = -1.1,
    use_reranking: bool = False,
) -> Tuple[List[Tuple[int, int]], Dict[str, object]]:
    if not tracks or not detections:
        return [], {
            "candidate_reduction_ratio": 0.0,
            "component_cost_reduction_ratio": 0.0,
            "assignment_subset_of_candidates": True,
            "invariant_passed": True,
            "solver_status_counts": "",
            "repair_usage_count": 0,
            "has_nan": False,
            "has_inf": False,
            "baseline_assignment": [],
        }

    track_features = np.vstack([track.feature for track in tracks]).astype(np.float32)
    det_features = np.vstack([det.feature for det in detections]).astype(np.float32)
    baseline, swapped = _run_graphnet_or_swapped(track_features, det_features, checkpoint_dir, reid_thr, use_reranking)
    src_features = det_features if swapped else track_features
    tgt_features = track_features if swapped else det_features
    n_src, n_tgt = src_features.shape[0], tgt_features.shape[0]
    dummy_gt = _dummy_gt_perm(n_src, n_tgt)
    solver_counts = Counter([baseline.solver_status])

    src_sens, tgt_sens, _, sensitivity_counts = compute_node_sensitivity_scores(
        src_features,
        tgt_features,
        dummy_gt,
        baseline,
        seed=n_src * 1009 + n_tgt * 917,
        operators=[operator],
        checkpoint_dir=checkpoint_dir,
        use_reranking=use_reranking,
        sigma=0.25,
        aggregation="mean",
    )
    solver_counts.update(sensitivity_counts)
    graphpack = baseline.graphpack
    affinity_source = graphpack.B_solver if graphpack and graphpack.B_solver is not None else graphpack.B_raw
    affinity, sensitivity_pair, candidate_score = build_candidate_scores(affinity_source, src_sens, tgt_sens)
    mask, _ = apply_candidate_pruning("sensitivity_topk", k, affinity, sensitivity_pair, candidate_score, seed=n_src * 37 + n_tgt)
    match = run_component_matching(
        src_features,
        tgt_features,
        affinity,
        mask,
        dummy_gt,
        case_id="tracking_smoke",
        method="sensitivity_topk",
        k=k,
        evaluation_mode="strict_masked_pruning",
        checkpoint_dir=checkpoint_dir,
        use_reranking=use_reranking,
    )
    solver_counts.update(match.solver_status_counts)
    source_assignments = assignment_array(match.assignment)
    source_matches = [(int(src), int(tgt)) for src, tgt in source_assignments]
    matches = _invert_assignment(source_matches) if swapped else source_matches
    matches = [(track_idx, det_idx) for track_idx, det_idx in matches if track_idx < len(tracks) and det_idx < len(detections)]

    full_cost = float((n_src**3) * (n_tgt**3)) if n_src and n_tgt else 1.0
    has_nan, has_inf = has_nan_inf(affinity, sensitivity_pair, candidate_score, baseline.score_map)
    subset = assignment_subset_of_candidates(source_assignments, mask)
    repair_usage = int(match.hungarian_repair_component_count + match.final_repair_used_count)
    baseline_assign = _invert_assignment([(int(src), int(tgt)) for src, tgt in baseline.assignment]) if swapped else [
        (int(src), int(tgt)) for src, tgt in baseline.assignment
    ]
    return matches, {
        "candidate_reduction_ratio": float(1.0 - int(mask.sum()) / (n_src * n_tgt)),
        "component_cost_reduction_ratio": float(1.0 - match.method_component_cost_proxy / full_cost),
        "assignment_subset_of_candidates": subset,
        "invariant_passed": bool(subset and not has_nan and not has_inf),
        "solver_status_counts": solver_counts_to_string(solver_counts),
        "repair_usage_count": repair_usage,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "baseline_assignment": [(track_idx, det_idx) for track_idx, det_idx in baseline_assign if track_idx < len(tracks) and det_idx < len(detections)],
    }


def identity_purity_and_switches(tracks: Sequence[SmokeTrack]) -> Tuple[float, int]:
    purities = []
    switches = 0
    for track in tracks:
        history = [gt for gt in track.gt_history if gt >= 0]
        if history:
            counts = Counter(history)
            purities.append(max(counts.values()) / len(history))
        switches += int(track.id_switches)
    return (float(np.mean(purities)) if purities else 1.0, switches)


def match_difference_count(a: Sequence[Tuple[int, int]], b: Sequence[Tuple[int, int]]) -> int:
    return len(set(a) ^ set(b))
