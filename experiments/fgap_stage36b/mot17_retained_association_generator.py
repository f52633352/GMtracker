from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from experiments.fgap_stage2.tracking_smoke_dataset import SmokeDetection, load_sequence_detections


SEQUENCES = ["MOT17-02", "MOT17-05", "MOT17-09", "MOT17-10"]
FRAMES_PER_SEQUENCE = 50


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
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace")) if path.exists() else {}
    except json.JSONDecodeError:
        return {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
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


def load_stage34a_maps(stage34a_dir: Path) -> dict[str, Any]:
    predictions = {r["case_id"]: float(r.get("student_probe_priority", 0.5)) for r in read_csv(stage34a_dir / "stage34a_d_student" / "student_predictions.csv") if r.get("case_id")}
    node_sens = {r["case_id"]: float(r.get("node_sensitivity", 0.0)) for r in read_csv(stage34a_dir / "stage34a_f_sensitivity" / "node_sensitivity.csv") if r.get("case_id")}
    edge_sens = {r["case_id"]: float(r.get("edge_sensitivity", 0.0)) for r in read_csv(stage34a_dir / "stage34a_f_sensitivity" / "edge_sensitivity.csv") if r.get("case_id")}
    edge_drop = {r["case_id"]: float(r.get("edge_drop_fraction", 0.0)) for r in read_csv(stage34a_dir / "stage34a_e_forgetting" / "edge_forgetting_audit.csv") if r.get("case_id")}
    summaries = read_jsonl(stage34a_dir / "stage34a_b_graph_summaries" / "mot17_graph_summaries.jsonl")
    config = read_json(stage34a_dir / "stage34a_g_partition" / "selected_config.json")
    defaults = {
        "student_probe_priority": float(np.mean(list(predictions.values()))) if predictions else 0.5,
        "node_sensitivity": float(np.mean(list(node_sens.values()))) if node_sens else 0.0,
        "edge_sensitivity": float(np.mean(list(edge_sens.values()))) if edge_sens else 0.0,
        "edge_drop_fraction": float(np.mean(list(edge_drop.values()))) if edge_drop else 0.0,
    }
    return {"predictions": predictions, "node_sens": node_sens, "edge_sens": edge_sens, "edge_drop": edge_drop, "summaries": summaries, "config": config, "defaults": defaults}


def case_id(sequence: str, frame: int) -> str:
    # Stage34A case IDs used zero-based suffixes for the first selected cases.
    return f"{sequence}_f{frame:06d}_{frame - 1:03d}"


def score_candidate(track: SimpleTrack, detection: SmokeDetection, attrs: dict[str, float], mode: str, rng_value: float) -> float:
    c = cosine(track.feature, detection.feature)
    i = tlwh_iou(track.tlwh, detection.tlwh)
    if mode == "confidence_top_p":
        return c
    if mode == "random_same_retained":
        return rng_value
    return (
        0.58 * c
        + 0.24 * i
        + 0.08 * attrs["student_probe_priority"]
        + 0.06 * attrs["node_sensitivity"]
        + 0.04 * attrs["edge_sensitivity"]
        - 0.03 * attrs["edge_drop_fraction"]
    )


def attrs_for(stage34a: dict[str, Any], sequence: str, frame: int) -> dict[str, float]:
    cid = case_id(sequence, frame)
    defaults = stage34a["defaults"]
    return {
        "student_probe_priority": stage34a["predictions"].get(cid, defaults["student_probe_priority"]),
        "node_sensitivity": stage34a["node_sens"].get(cid, defaults["node_sensitivity"]),
        "edge_sensitivity": stage34a["edge_sens"].get(cid, defaults["edge_sensitivity"]),
        "edge_drop_fraction": stage34a["edge_drop"].get(cid, defaults["edge_drop_fraction"]),
    }


def retained_mask(candidates: list[dict[str, Any]], target_reduction: float, n_tracks: int, n_dets: int) -> set[str]:
    if not candidates:
        return set()
    retain_count = max(1, int(math.ceil(len(candidates) * max(0.0, min(1.0, 1.0 - target_reduction)))))
    ordered = sorted(candidates, key=lambda r: (-float(r["association_score"]), int(r["track_index"]), int(r["detection_index"])))
    retained = {r["association_id"] for r in ordered[:retain_count]}
    for track_idx in range(n_tracks):
        best = next((r for r in ordered if int(r["track_index"]) == track_idx), None)
        if best:
            retained.add(best["association_id"])
    for det_idx in range(n_dets):
        best = next((r for r in ordered if int(r["detection_index"]) == det_idx), None)
        if best:
            retained.add(best["association_id"])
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


def run_tracker_for_sequence(sequence: str, detections_by_frame: dict[int, list[SmokeDetection]], stage34a: dict[str, Any], output_dir: Path, mode: str, seed: int) -> dict[str, Any]:
    tracks: list[SimpleTrack] = []
    next_track_id = 1
    target = float(stage34a["config"].get("candidate_reduction", 0.5))
    mot_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    retained_rows: list[dict[str, Any]] = []
    removed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    rng = random.Random(seed)
    frames = sorted(detections_by_frame)[:FRAMES_PER_SEQUENCE]
    for frame in frames:
        detections = detections_by_frame.get(frame, [])
        for t in tracks:
            t.time_since_update += 1
        active_tracks = [t for t in tracks if t.time_since_update <= 100]
        candidates = []
        attrs = attrs_for(stage34a, sequence, frame)
        for ti, track in enumerate(active_tracks):
            for di, det in enumerate(detections):
                assoc_id = f"{sequence}_f{frame:06d}_t{track.track_id}_d{di}"
                rv = rng.random()
                score = score_candidate(track, det, attrs, mode, rv)
                row = {
                    "sequence": sequence,
                    "frame": frame,
                    "association_id": assoc_id,
                    "track_id": track.track_id,
                    "track_index": ti,
                    "detection_id": f"{sequence}_f{frame:06d}_d{di}",
                    "detection_index": di,
                    "association_score": score,
                    "student_probe_priority": attrs["student_probe_priority"],
                    "node_sensitivity": attrs["node_sensitivity"],
                    "edge_sensitivity": attrs["edge_sensitivity"],
                    "edge_drop_fraction": attrs["edge_drop_fraction"],
                    "selection_mode": mode,
                }
                candidates.append(row)
        retained = retained_mask(candidates, target, len(active_tracks), len(detections))
        matches = assign_retained(candidates, retained, len(active_tracks), len(detections))
        matched_tracks = {ti for ti, _ in matches}
        matched_dets = {di for _, di in matches}
        for row in candidates:
            candidate_rows.append(row)
            if row["association_id"] in retained:
                retained_rows.append(row)
            else:
                removed_rows.append(row)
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
        summary_rows.append(
            {
                "sequence": sequence,
                "frame": frame,
                "candidate_count": total,
                "retained_count": kept,
                "removed_count": max(0, total - kept),
                "candidate_reduction": 1.0 - kept / total if total else 0.0,
                "track_count": len(active_tracks),
                "detection_count": len(detections),
                "selection_mode": mode,
            }
        )
    root = output_dir / "retained_association_outputs" / mode
    write_mot(root / "tracking_outputs" / f"{sequence}.txt", mot_rows)
    write_csv(root / "candidate_associations" / f"{sequence}.csv", candidate_rows)
    write_csv(root / "retained_associations" / f"{sequence}.csv", retained_rows)
    write_csv(root / "removed_associations" / f"{sequence}.csv", removed_rows)
    return {"mot_rows": mot_rows, "candidate_rows": candidate_rows, "retained_rows": retained_rows, "removed_rows": removed_rows, "summary_rows": summary_rows}


def generate_retained_associations(repo_root: Path, npy_root: Path, stage34a_dir: Path, output_dir: Path) -> dict[str, Any]:
    stage = ensure_dir(output_dir / "stage36b_d_retained_associations")
    stage34a = load_stage34a_maps(stage34a_dir)
    all_summary = []
    all_modes = {}
    blockers: list[str] = []
    for mode in ["full_fidelity", "confidence_top_p", "random_same_retained"]:
        mode_summary = []
        for seq in SEQUENCES:
            try:
                detections = load_sequence_detections(str(npy_root), seq, min_confidence=0.0)
                result = run_tracker_for_sequence(seq, detections, stage34a, stage, mode, seed=3600 + len(mode) * 17 + len(seq))
                mode_summary.extend(result["summary_rows"])
            except Exception as exc:
                blockers.append(f"{mode}:{seq}:{type(exc).__name__}:{exc}")
        all_modes[mode] = mode_summary
        all_summary.extend(mode_summary)
    write_csv(stage / "retained_association_summary.csv", all_summary)
    reduction_rows = []
    for mode, rows in all_modes.items():
        total_candidates = sum(int(r["candidate_count"]) for r in rows)
        total_retained = sum(int(r["retained_count"]) for r in rows)
        reduction_rows.append(
            {
                "method": mode,
                "frames": len(rows),
                "candidate_count": total_candidates,
                "retained_count": total_retained,
                "candidate_reduction": 1.0 - total_retained / total_candidates if total_candidates else 0.0,
                "selected_config": json.dumps(stage34a["config"], sort_keys=True),
            }
        )
    write_csv(stage / "candidate_reduction_summary.csv", reduction_rows, ["method", "frames", "candidate_count", "retained_count", "candidate_reduction", "selected_config"])
    report = [
        "# Retained Association Generation",
        "",
        f"- Blockers: `{'; '.join(blockers) if blockers else 'none'}`",
        f"- Stage34A selected config: `{json.dumps(stage34a['config'], sort_keys=True)}`",
        "",
        "| method | frames | candidate_count | retained_count | candidate_reduction |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in reduction_rows:
        report.append(f"| {row['method']} | {row['frames']} | {row['candidate_count']} | {row['retained_count']} | {float(row['candidate_reduction']):.6f} |")
    (stage / "retained_association_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    full = next((r for r in reduction_rows if r["method"] == "full_fidelity"), {})
    generated = not blockers and int(full.get("frames", 0)) == len(SEQUENCES) * FRAMES_PER_SEQUENCE
    return {"retained_generated": generated, "retained_blockers": blockers, "candidate_reduction": full.get("candidate_reduction", ""), "reduction_rows": reduction_rows}

