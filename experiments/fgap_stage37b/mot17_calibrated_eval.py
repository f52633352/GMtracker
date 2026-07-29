from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from experiments.fgap_stage2.mot_style_metrics import aggregate_metric_rows, evaluate_mot_style
from experiments.fgap_stage2.tracking_smoke_dataset import SmokeDetection, load_sequence_detections


FRAMES = list(range(1, 51))


@dataclass
class SimpleTrack:
    track_id: int
    tlwh: np.ndarray
    feature: np.ndarray
    time_since_update: int = 0


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    ensure_dir(path.parent)
    keys = list(fields or [])
    if not keys:
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_mot(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(
                f"{int(r['frame'])},{int(r['track_id'])},{float(r['bbox_x']):.2f},{float(r['bbox_y']):.2f},"
                f"{float(r['bbox_w']):.2f},{float(r['bbox_h']):.2f},1,-1,-1,-1\n"
            )


def tlwh_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax, ay, aw, ah = [float(v) for v in a]
    bx, by, bw, bh = [float(v) for v in b]
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 1e-12 else 0.0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0


def case_id(sequence: str, frame: int) -> str:
    return f"{sequence}_f{frame:06d}_{frame - 1:03d}"


def load_stage34a_maps(stage34a_dir: Path) -> dict[str, Any]:
    predictions = {r["case_id"]: float(r.get("student_probe_priority", 0.5)) for r in read_csv(stage34a_dir / "stage34a_d_student" / "student_predictions.csv") if r.get("case_id")}
    node_sens = {r["case_id"]: float(r.get("node_sensitivity", 0.0)) for r in read_csv(stage34a_dir / "stage34a_f_sensitivity" / "node_sensitivity.csv") if r.get("case_id")}
    edge_sens = {r["case_id"]: float(r.get("edge_sensitivity", 0.0)) for r in read_csv(stage34a_dir / "stage34a_f_sensitivity" / "edge_sensitivity.csv") if r.get("case_id")}
    edge_drop = {r["case_id"]: float(r.get("edge_drop_fraction", 0.0)) for r in read_csv(stage34a_dir / "stage34a_e_forgetting" / "edge_forgetting_audit.csv") if r.get("case_id")}
    defaults = {
        "student_probe_priority": float(np.mean(list(predictions.values()))) if predictions else 0.5,
        "node_sensitivity": float(np.mean(list(node_sens.values()))) if node_sens else 0.0,
        "edge_sensitivity": float(np.mean(list(edge_sens.values()))) if edge_sens else 0.0,
        "edge_drop_fraction": float(np.mean(list(edge_drop.values()))) if edge_drop else 0.0,
    }
    return {
        "predictions": predictions,
        "node_sens": node_sens,
        "edge_sens": edge_sens,
        "edge_drop": edge_drop,
        "config": read_json(stage34a_dir / "stage34a_g_partition" / "selected_config.json"),
        "defaults": defaults,
    }


def attrs_for(stage34a: dict[str, Any], sequence: str, frame: int) -> dict[str, float]:
    cid = case_id(sequence, frame)
    defaults = stage34a["defaults"]
    return {
        "student_probe_priority": stage34a["predictions"].get(cid, defaults["student_probe_priority"]),
        "node_sensitivity": stage34a["node_sens"].get(cid, defaults["node_sensitivity"]),
        "edge_sensitivity": stage34a["edge_sens"].get(cid, defaults["edge_sensitivity"]),
        "edge_drop_fraction": stage34a["edge_drop"].get(cid, defaults["edge_drop_fraction"]),
    }


def score_candidate(track: SimpleTrack, detection: SmokeDetection, attrs: dict[str, float], config: dict[str, Any], mode: str, rng_value: float) -> tuple[float, float, float]:
    c = cosine(track.feature, detection.feature)
    i = tlwh_iou(track.tlwh, detection.tlwh)
    if mode == "confidence_top_p":
        return c, c, i
    if mode == "random_same_retained":
        return rng_value, c, i
    score = (
        0.50 * c
        + (0.22 + float(config["patch_or_overlap_protect"])) * i
        + 0.08 * float(config["llm_prior_weight"]) * attrs["student_probe_priority"]
        + 0.05 * float(config["sensitivity_keep_weight"]) * attrs["node_sensitivity"]
        + 0.04 * float(config["edge_sensitivity_weight"]) * attrs["edge_sensitivity"]
        - 0.03 * attrs["edge_drop_fraction"]
    )
    return score, c, i


def select_retained(candidates: list[dict[str, Any]], config: dict[str, Any], n_tracks: int, n_dets: int, mode: str, retained_count_override: int | None = None) -> set[str]:
    if not candidates:
        return set()
    target_reduction = float(config["candidate_reduction_target"])
    retain_count = retained_count_override if retained_count_override is not None else max(1, int(math.ceil(len(candidates) * max(0.0, min(1.0, 1.0 - target_reduction)))))
    ordered = sorted(candidates, key=lambda r: (-float(r["association_score"]), int(r["track_index"]), int(r["detection_index"])))
    retained = {r["association_id"] for r in ordered[:retain_count]}
    percentile = float(str(config["anchor_policy"]).replace("top", ""))
    scores = np.asarray([float(r["association_score"]) for r in candidates], dtype=float)
    if scores.size:
        threshold = float(np.percentile(scores, percentile))
        retained.update(r["association_id"] for r in candidates if float(r["association_score"]) >= threshold)
    min_t = int(config["min_candidates_per_track"])
    min_d = int(config["min_candidates_per_detection"])
    for track_idx in range(n_tracks):
        per_track = [r for r in ordered if int(r["track_index"]) == track_idx]
        retained.update(r["association_id"] for r in per_track[:min_t])
        if config["identity_continuity_protect"] == "on" and per_track:
            retained.add(max(per_track, key=lambda r: float(r["identity_score"]))["association_id"])
        if config["motion_protect"] == "on" and per_track:
            retained.add(max(per_track, key=lambda r: float(r["motion_score"]))["association_id"])
    for det_idx in range(n_dets):
        per_det = [r for r in ordered if int(r["detection_index"]) == det_idx]
        retained.update(r["association_id"] for r in per_det[:min_d])
        if config["motion_protect"] == "on" and per_det:
            retained.add(max(per_det, key=lambda r: float(r["motion_score"]))["association_id"])
    return retained


def assign_retained(candidates: list[dict[str, Any]], retained: set[str], n_tracks: int, n_dets: int) -> list[tuple[int, int]]:
    from scipy.optimize import linear_sum_assignment

    if not candidates or not retained or n_tracks == 0 or n_dets == 0:
        return []
    score = np.full((n_tracks, n_dets), -1e9, dtype=np.float64)
    for row in candidates:
        if row["association_id"] in retained:
            score[int(row["track_index"]), int(row["detection_index"])] = float(row["association_score"])
    rows, cols = linear_sum_assignment(-score)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if score[int(r), int(c)] > -1e8]


def run_tracker_sequence(sequence: str, detections_by_frame: dict[int, list[SmokeDetection]], stage34a: dict[str, Any], config: dict[str, Any], mode: str = "full_fidelity", seed: int = 3700, retained_count_by_frame: dict[tuple[str, int], int] | None = None) -> dict[str, Any]:
    tracks: list[SimpleTrack] = []
    next_track_id = 1
    mot_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    retained_rows: list[dict[str, Any]] = []
    removed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    rng = random.Random(seed)
    for frame in sorted(detections_by_frame)[:50]:
        detections = detections_by_frame.get(frame, [])
        for t in tracks:
            t.time_since_update += 1
        active_tracks = [t for t in tracks if t.time_since_update <= 100]
        attrs = attrs_for(stage34a, sequence, frame)
        candidates = []
        for ti, track in enumerate(active_tracks):
            for di, det in enumerate(detections):
                assoc_id = f"{sequence}_f{frame:06d}_t{track.track_id}_d{di}"
                score, ident, motion = score_candidate(track, det, attrs, config, mode, rng.random())
                candidates.append({
                    "sequence": sequence,
                    "frame": frame,
                    "association_id": assoc_id,
                    "track_id": track.track_id,
                    "track_index": ti,
                    "detection_id": f"{sequence}_f{frame:06d}_d{di}",
                    "detection_index": di,
                    "association_score": score,
                    "identity_score": ident,
                    "motion_score": motion,
                    "student_probe_priority": attrs["student_probe_priority"],
                    "node_sensitivity": attrs["node_sensitivity"],
                    "edge_sensitivity": attrs["edge_sensitivity"],
                    "edge_drop_fraction": attrs["edge_drop_fraction"],
                    "selection_mode": mode,
                })
        override = retained_count_by_frame.get((sequence, frame)) if retained_count_by_frame else None
        retained = select_retained(candidates, config, len(active_tracks), len(detections), mode, override)
        matches = assign_retained(candidates, retained, len(active_tracks), len(detections))
        matched_dets = {di for _, di in matches}
        for row in candidates:
            candidate_rows.append(row)
            (retained_rows if row["association_id"] in retained else removed_rows).append(row)
        for ti, di in matches:
            track = active_tracks[ti]
            det = detections[di]
            track.tlwh = np.asarray(det.tlwh, dtype=np.float32)
            track.feature = (0.8 * track.feature + 0.2 * det.feature).astype(np.float32)
            norm = float(np.linalg.norm(track.feature))
            if norm > 1e-12:
                track.feature = (track.feature / norm).astype(np.float32)
            track.time_since_update = 0
        for di, det in enumerate(detections):
            if di not in matched_dets:
                tracks.append(SimpleTrack(next_track_id, np.asarray(det.tlwh, dtype=np.float32), np.asarray(det.feature, dtype=np.float32), 0))
                next_track_id += 1
        tracks = [t for t in tracks if t.time_since_update <= 100]
        for track in tracks:
            if track.time_since_update == 0:
                x, y, w, h = [float(v) for v in track.tlwh]
                mot_rows.append({"frame": frame, "track_id": track.track_id, "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h})
        total = len(candidates)
        kept = len(retained)
        summary_rows.append({
            "sequence": sequence,
            "frame": frame,
            "candidate_count": total,
            "retained_count": kept,
            "removed_count": max(0, total - kept),
            "candidate_reduction": 1.0 - kept / total if total else 0.0,
            "track_count": len(active_tracks),
            "detection_count": len(detections),
            "selection_mode": mode,
        })
    return {"mot_rows": mot_rows, "candidate_rows": candidate_rows, "retained_rows": retained_rows, "removed_rows": removed_rows, "summary_rows": summary_rows}


def metric_row(method: str, sequence: str, metrics: dict[str, float], candidate_reduction: str | float) -> dict[str, Any]:
    return {
        "method": method,
        "sequence": sequence,
        "frames": metrics["frames_evaluated"],
        "MOTA": metrics["mota"],
        "IDF1": metrics["idf1"],
        "FP": metrics["num_false_positives"],
        "FN": metrics["num_misses"],
        "IDs": metrics["num_switches"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "candidate_reduction": candidate_reduction,
        "metric_status": "fresh_recomputed_stage37b_controlled",
    }


def aggregate_summary(rows: list[dict[str, Any]], method: str, candidate_reduction: str | float) -> dict[str, Any]:
    selected = [r for r in rows if r["method"] == method and r["sequence"] != "OVERALL"]
    agg = aggregate_metric_rows([
        {
            "frames_evaluated": r["frames"],
            "mota": r["MOTA"],
            "idf1": r["IDF1"],
            "idp": 0.0,
            "idr": 0.0,
            "precision": r["Precision"],
            "recall": r["Recall"],
            "motp": 0.0,
            "mostly_tracked": 0.0,
            "mostly_lost": 0.0,
            "num_false_positives": r["FP"],
            "num_misses": r["FN"],
            "num_switches": r["IDs"],
            "num_fragmentations": 0.0,
        }
        for r in selected
    ])
    return metric_row(method, "OVERALL", agg, candidate_reduction)


def evaluate_config(repo_root: Path, npy_root: Path, stage34a_dir: Path, sequences: list[str], config: dict[str, Any], method: str, output_tracking_root: Path | None = None, mode: str = "full_fidelity", retained_count_by_frame: dict[tuple[str, int], int] | None = None) -> dict[str, Any]:
    stage34a = load_stage34a_maps(stage34a_dir)
    gt_root = repo_root / "outputs" / "fgap_stage2h_motion_switch_control" / "gt"
    seq_rows = []
    all_summary = []
    candidate_rows = []
    retained_rows = []
    removed_rows = []
    for seq in sequences:
        detections = load_sequence_detections(str(npy_root), seq, min_confidence=0.0)
        result = run_tracker_sequence(seq, detections, stage34a, config, mode=mode, seed=3700 + len(seq) + len(method), retained_count_by_frame=retained_count_by_frame)
        all_summary.extend(result["summary_rows"])
        candidate_rows.extend(result["candidate_rows"])
        retained_rows.extend(result["retained_rows"])
        removed_rows.extend(result["removed_rows"])
        result_path = None
        if output_tracking_root is not None:
            result_path = output_tracking_root / method / "tracking_outputs" / f"{seq}.txt"
            write_mot(result_path, result["mot_rows"])
            write_csv(output_tracking_root / method / "candidate_associations" / f"{seq}.csv", result["candidate_rows"])
            write_csv(output_tracking_root / method / "retained_associations" / f"{seq}.csv", result["retained_rows"])
            write_csv(output_tracking_root / method / "removed_associations" / f"{seq}.csv", result["removed_rows"])
        else:
            tmp = ensure_dir(repo_root / "outputs" / "_stage37b_tmp_eval" / "tracking_outputs")
            result_path = tmp / f"{seq}.txt"
            write_mot(result_path, result["mot_rows"])
        metrics = evaluate_mot_style(str(gt_root / seq / "gt" / "gt.txt"), str(result_path), frames=FRAMES)
        seq_red = sequence_reduction(result["summary_rows"])
        seq_rows.append(metric_row(method, seq, metrics, seq_red))
    reduction = sequence_reduction(all_summary)
    overall = aggregate_summary(seq_rows, method, reduction)
    return {
        "sequence_rows": seq_rows,
        "overall": overall,
        "summary_rows": all_summary,
        "candidate_rows": candidate_rows,
        "retained_rows": retained_rows,
        "removed_rows": removed_rows,
        "candidate_reduction": reduction,
    }


def sequence_reduction(summary_rows: list[dict[str, Any]]) -> float:
    total = sum(int(r["candidate_count"]) for r in summary_rows)
    kept = sum(int(r["retained_count"]) for r in summary_rows)
    return 1.0 - kept / total if total else 0.0


def summary_subset_from_stage(rows: list[dict[str, str]], method: str, sequences: list[str], out_method: str | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seq_rows = []
    for row in rows:
        if row.get("method") == method and row.get("sequence") in sequences:
            copied = dict(row)
            if out_method:
                copied["method"] = out_method
            seq_rows.append(copied)
    overall = aggregate_summary(seq_rows, out_method or method, seq_rows[0].get("candidate_reduction", "") if seq_rows else "")
    if seq_rows and len({r.get("candidate_reduction", "") for r in seq_rows}) > 1:
        overall["candidate_reduction"] = "mixed_by_sequence"
    return seq_rows, overall
