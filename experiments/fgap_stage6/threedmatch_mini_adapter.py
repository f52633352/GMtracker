import csv
import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from experiments.fgap_stage4.scannet_mini_adapter import (
    assignment_agreement,
    assign_with_mask,
    candidate_mask,
    gt_metrics,
    gt_retention,
)
from experiments.fgap_stage6.threedmatch_feature_loader import (
    coordinate_features,
    load_descriptor_bin,
    load_keypoints_bin,
    load_ply_xyz,
    read_jsonl,
    resolve_existing_path,
)


@dataclass
class PointPairCase:
    pair_id: str
    scene: str
    cloud0: str
    cloud1: str
    points0: np.ndarray
    points1: np.ndarray
    features0: np.ndarray
    features1: np.ndarray
    matches0: Optional[np.ndarray]
    gt_transform: Optional[np.ndarray]
    feature_mode: str
    source_file: str
    threshold_m: float


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean(values: Iterable[object]) -> float:
    clean = []
    for value in values:
        try:
            f = float(value)
        except Exception:
            continue
        if np.isfinite(f):
            clean.append(f)
    return float(np.mean(clean)) if clean else float("nan")


def stable_seed(*parts: object) -> int:
    text = "::".join(str(part) for part in parts)
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)) % (2**32 - 1)


def load_manifest_cases(
    manifest_path: str,
    search_roots: Sequence[str],
    max_pairs: int,
    max_points: int,
) -> Tuple[List[PointPairCase], List[Dict[str, object]]]:
    records = round_robin_by_scene(read_jsonl(manifest_path, limit=None), max_pairs=None)
    cases: List[PointPairCase] = []
    failures: List[Dict[str, object]] = []
    for record in records:
        if len(cases) >= max_pairs:
            break
        try:
            src_keypoints = resolve_existing_path(str(record.get("source_keypoints", "")), search_roots)
            tgt_keypoints = resolve_existing_path(str(record.get("target_keypoints", "")), search_roots)
            src_desc = resolve_existing_path(str(record.get("source_descriptor", "")), search_roots)
            tgt_desc = resolve_existing_path(str(record.get("target_descriptor", "")), search_roots)
            src_fragment = resolve_existing_path(str(record.get("source_fragment", "")), search_roots) or str(record.get("source_fragment", ""))
            tgt_fragment = resolve_existing_path(str(record.get("target_fragment", "")), search_roots) or str(record.get("target_fragment", ""))
            if not all([src_keypoints, tgt_keypoints, src_desc, tgt_desc]):
                raise FileNotFoundError("missing keypoint or descriptor file")
            points0_full = load_keypoints_bin(src_keypoints)
            points1_full = load_keypoints_bin(tgt_keypoints)
            desc0_full = load_descriptor_bin(src_desc)
            desc1_full = load_descriptor_bin(tgt_desc)
            src_indices = np.asarray(record.get("source_indices", list(range(len(points0_full)))), dtype=np.int64)
            tgt_indices = np.asarray(record.get("target_indices", list(range(len(points1_full)))), dtype=np.int64)
            src_indices = src_indices[(src_indices >= 0) & (src_indices < len(points0_full))]
            tgt_indices = tgt_indices[(tgt_indices >= 0) & (tgt_indices < len(points1_full))]
            src_indices = src_indices[:max_points]
            tgt_indices = tgt_indices[:max_points]
            points0 = points0_full[src_indices]
            points1 = points1_full[tgt_indices]
            features0 = desc0_full[src_indices]
            features1 = desc1_full[tgt_indices]
            if not (
                np.isfinite(points0).all()
                and np.isfinite(points1).all()
                and np.isfinite(features0).all()
                and np.isfinite(features1).all()
            ):
                raise ValueError("non-finite point or descriptor values")
            matches0 = matches_from_correspondence_map(record.get("correspondence_map"), len(points0), len(points1))
            gt_transform = None
            if record.get("gt_transform") is not None:
                gt_transform = np.asarray(record["gt_transform"], dtype=np.float64).reshape(4, 4)
            cases.append(
                PointPairCase(
                    pair_id=str(record.get("pair_id", f"pair_{len(cases)}")),
                    scene=str(record.get("scene_id", "")),
                    cloud0=src_fragment,
                    cloud1=tgt_fragment,
                    points0=points0,
                    points1=points1,
                    features0=features0,
                    features1=features1,
                    matches0=matches0,
                    gt_transform=gt_transform,
                    feature_mode=f"descriptor_{record.get('descriptor_source', 'unknown')}",
                    source_file=manifest_path,
                    threshold_m=float(record.get("evaluation_correspondence_threshold_m", record.get("positive_distance_threshold_m", 0.2))),
                )
            )
        except Exception as exc:
            failures.append({"pair_id": record.get("pair_id", ""), "error": repr(exc)})
    return cases, failures


def round_robin_by_scene(records: Sequence[Dict[str, object]], max_pairs: Optional[int]) -> List[Dict[str, object]]:
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    order = []
    for record in records:
        scene = str(record.get("scene_id", ""))
        if scene not in groups:
            order.append(scene)
        groups[scene].append(record)
    selected = []
    offset = 0
    while max_pairs is None or len(selected) < max_pairs:
        added = False
        for scene in order:
            group = groups[scene]
            if offset < len(group):
                selected.append(group[offset])
                added = True
                if max_pairs is not None and len(selected) >= max_pairs:
                    break
        if not added:
            break
        offset += 1
    return selected


def parse_gt_log(path: str) -> Dict[Tuple[int, int], np.ndarray]:
    transforms: Dict[Tuple[int, int], np.ndarray] = {}
    if not path or not os.path.exists(path):
        return transforms
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    idx = 0
    while idx + 4 < len(lines):
        header = lines[idx].split()
        if len(header) < 2:
            idx += 1
            continue
        try:
            src = int(header[0])
            tgt = int(header[1])
            matrix = np.asarray([[float(v) for v in lines[idx + r].split()[:4]] for r in range(1, 5)], dtype=np.float64)
            transforms[(src, tgt)] = matrix
            idx += 5
        except Exception:
            idx += 1
    return transforms


def deterministic_sample(points: np.ndarray, max_points: int) -> np.ndarray:
    n = points.shape[0]
    if n <= max_points:
        return np.arange(n, dtype=np.int64)
    # Evenly spaced indices keep the fallback deterministic without using GT labels.
    return np.unique(np.linspace(0, n - 1, num=max_points, dtype=np.int64))[:max_points]


def transform_derived_matches(points0: np.ndarray, points1: np.ndarray, transform: Optional[np.ndarray], threshold_m: float) -> Optional[np.ndarray]:
    if transform is None:
        return None
    moved = transform_points(points0, transform)
    matches = np.full((points0.shape[0],), -1, dtype=np.int64)
    if points0.size == 0 or points1.size == 0:
        return matches
    diff = moved[:, None, :] - points1[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    nearest = np.argmin(dists, axis=1)
    nearest_dist = dists[np.arange(dists.shape[0]), nearest]
    for src, (tgt, dist) in enumerate(zip(nearest, nearest_dist)):
        if float(dist) <= threshold_m:
            matches[src] = int(tgt)
    return matches


def load_raw_scene_cases(
    scene_dirs: Sequence[str],
    max_pairs: int,
    max_points: int,
    threshold_m: float = 0.2,
) -> Tuple[List[PointPairCase], List[Dict[str, object]]]:
    cases: List[PointPairCase] = []
    failures: List[Dict[str, object]] = []
    for scene_dir in scene_dirs:
        if len(cases) >= max_pairs:
            break
        scene = os.path.basename(scene_dir)
        ply_files = sorted(
            os.path.join(scene_dir, name)
            for name in os.listdir(scene_dir)
            if name.startswith("cloud_bin_") and name.endswith(".ply")
        )
        if len(ply_files) < 2:
            continue
        eval_dir = os.path.join(os.path.dirname(scene_dir), scene + "-evaluation")
        transforms = parse_gt_log(os.path.join(eval_dir, "gt.log"))
        for idx in range(len(ply_files) - 1):
            if len(cases) >= max_pairs:
                break
            src_path = ply_files[idx]
            tgt_path = ply_files[idx + 1]
            try:
                src_id = int(os.path.splitext(os.path.basename(src_path))[0].split("_")[-1])
                tgt_id = int(os.path.splitext(os.path.basename(tgt_path))[0].split("_")[-1])
                points0_full = load_ply_xyz(src_path)
                points1_full = load_ply_xyz(tgt_path)
                idx0 = deterministic_sample(points0_full, max_points)
                idx1 = deterministic_sample(points1_full, max_points)
                points0 = points0_full[idx0]
                points1 = points1_full[idx1]
                transform = transforms.get((src_id, tgt_id))
                matches0 = transform_derived_matches(points0, points1, transform, threshold_m)
                feature_mode = "coordinate_geometric_fallback" if transform is not None else "coordinate_geometric_unlabeled"
                cases.append(
                    PointPairCase(
                        pair_id=f"{scene}__cloud_bin_{src_id}_cloud_bin_{tgt_id}",
                        scene=scene,
                        cloud0=src_path,
                        cloud1=tgt_path,
                        points0=points0,
                        points1=points1,
                        features0=coordinate_features(points0),
                        features1=coordinate_features(points1),
                        matches0=matches0,
                        gt_transform=transform,
                        feature_mode=feature_mode,
                        source_file=scene_dir,
                        threshold_m=threshold_m,
                    )
                )
            except Exception as exc:
                failures.append({"scene": scene, "cloud0": src_path, "cloud1": tgt_path, "error": repr(exc)})
    return cases, failures


def matches_from_correspondence_map(raw_map, n_src: int, n_tgt: int) -> Optional[np.ndarray]:
    if not raw_map:
        return None
    matches = np.full((n_src,), -1, dtype=np.int64)
    if isinstance(raw_map, dict):
        iterator = raw_map.items()
    else:
        iterator = raw_map
    for item in iterator:
        if isinstance(item, tuple):
            src, tgt = item
        elif isinstance(item, list) and len(item) >= 2:
            src, tgt = item[0], item[1]
        else:
            continue
        src_i = int(src)
        tgt_i = int(tgt)
        if 0 <= src_i < n_src and 0 <= tgt_i < n_tgt:
            matches[src_i] = tgt_i
    return matches


def case_metadata_rows(cases: Sequence[PointPairCase]) -> List[Dict[str, object]]:
    rows = []
    for case in cases:
        corr_count = int(np.sum(case.matches0 >= 0)) if case.matches0 is not None else 0
        rows.append(
            {
                "pair_id": case.pair_id,
                "scene": case.scene,
                "cloud0": case.cloud0,
                "cloud1": case.cloud1,
                "n_src": case.points0.shape[0],
                "n_tgt": case.points1.shape[0],
                "feature_mode": case.feature_mode,
                "has_gt_transform": case.gt_transform is not None,
                "has_gt_correspondence": case.matches0 is not None and corr_count > 0,
                "correspondence_count": corr_count,
                "source_file": case.source_file,
            }
        )
    return rows


def save_pairpacks(cases: Sequence[PointPairCase], output_dir: str) -> None:
    ensure_dir(output_dir)
    for case in cases:
        safe_id = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in case.pair_id)
        np.savez_compressed(
            os.path.join(output_dir, safe_id + ".npz"),
            points0=case.points0,
            points1=case.points1,
            features0=case.features0,
            features1=case.features1,
            matches0=case.matches0 if case.matches0 is not None else np.full((case.points0.shape[0],), -1, dtype=np.int64),
            gt_transform=case.gt_transform if case.gt_transform is not None else np.eye(4, dtype=np.float64),
            feature_mode=np.asarray(case.feature_mode),
        )


def affinity_matrix(case: PointPairCase) -> np.ndarray:
    return np.asarray(case.features0 @ case.features1.T, dtype=np.float64)


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    return pts @ transform[:3, :3].T + transform[:3, 3][None, :]


def inlier_ratio(assignments: np.ndarray, case: PointPairCase) -> float:
    if case.gt_transform is None or len(assignments) == 0:
        return float("nan")
    src = case.points0[np.asarray(assignments)[:, 0]]
    tgt = case.points1[np.asarray(assignments)[:, 1]]
    pred = transform_points(src, case.gt_transform)
    dists = np.linalg.norm(pred - tgt, axis=1)
    return float(np.mean(dists <= case.threshold_m)) if len(dists) else float("nan")


def gt_retained_count(mask: np.ndarray, matches0: Optional[np.ndarray]) -> Tuple[int, int]:
    if matches0 is None:
        return 0, 0
    retained = 0
    total = 0
    for src, tgt in enumerate(matches0):
        if int(tgt) < 0:
            continue
        total += 1
        if src < mask.shape[0] and int(tgt) < mask.shape[1] and bool(mask[src, int(tgt)]):
            retained += 1
    return retained, total


def evaluate_case_methods(case: PointPairCase, methods: Sequence[str], k_values: Sequence[int], probe_budget_nodes: int) -> List[Dict[str, object]]:
    affinity = affinity_matrix(case)
    full_mask, _ = candidate_mask("full_matching", affinity, k=1, seed=0, probe_budget_nodes=probe_budget_nodes)
    full_assignment = assign_with_mask(affinity, full_mask)
    rows: List[Dict[str, object]] = []
    for method in methods:
        ks = [0] if method == "full_matching" else list(k_values)
        for k in ks:
            start = time.perf_counter()
            mask, sensitivity_mode = candidate_mask(
                method,
                affinity,
                k=max(1, int(k)),
                seed=stable_seed(case.pair_id, method, k, probe_budget_nodes),
                probe_budget_nodes=probe_budget_nodes,
            )
            assignment = assign_with_mask(affinity, mask)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            gt = gt_metrics(assignment, case.matches0)
            retained, gt_total = gt_retained_count(mask, case.matches0)
            candidate_before = int(mask.shape[0] * mask.shape[1])
            candidate_after = int(mask.sum())
            rows.append(
                {
                    "pair_id": case.pair_id,
                    "scene": case.scene,
                    "method": method,
                    "k": int(k),
                    "probe_budget_nodes": int(probe_budget_nodes),
                    "n_src": int(case.points0.shape[0]),
                    "n_tgt": int(case.points1.shape[0]),
                    "candidate_before": candidate_before,
                    "candidate_after": candidate_after,
                    "candidate_reduction": float(1.0 - candidate_after / max(1, candidate_before)),
                    "correspondence_retention": gt_retention(mask, case.matches0),
                    "match_accuracy": gt["match_accuracy"],
                    "candidate_gt_retained": retained,
                    "candidate_gt_total": gt_total,
                    "candidate_gt_retention": float(retained / max(1, gt_total)),
                    "agreement_with_full": assignment_agreement(full_assignment, assignment),
                    "inlier_ratio": inlier_ratio(assignment, case),
                    "runtime_ms": elapsed_ms,
                    "feature_mode": case.feature_mode,
                    "sensitivity_mode": sensitivity_mode,
                    "has_gt_transform": case.gt_transform is not None,
                    "has_gt_correspondence": case.matches0 is not None and gt_total > 0,
                    "has_nan": bool(np.isnan(affinity).any()),
                    "has_inf": bool(np.isinf(affinity).any()),
                }
            )
    return rows


def summarize_rows(rows: Sequence[Dict[str, object]], group_keys: Sequence[str]) -> List[Dict[str, object]]:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group_keys)].append(row)
    out = []
    for key, group in sorted(groups.items()):
        base = {name: value for name, value in zip(group_keys, key)}
        gt_retained = int(sum(int(row.get("candidate_gt_retained", 0)) for row in group))
        gt_total = int(sum(int(row.get("candidate_gt_total", 0)) for row in group))
        base.update(
            {
                "num_pairs": len(set(row["pair_id"] for row in group)),
                "candidate_reduction": mean(row["candidate_reduction"] for row in group),
                "correspondence_retention": mean(row["correspondence_retention"] for row in group),
                "match_accuracy": mean(row["match_accuracy"] for row in group),
                "candidate_gt_retention": float(gt_retained / max(1, gt_total)),
                "agreement_with_full": mean(row["agreement_with_full"] for row in group),
                "inlier_ratio": mean(row["inlier_ratio"] for row in group),
                "runtime_ms": mean(row["runtime_ms"] for row in group),
                "has_nan": bool(any(bool(row["has_nan"]) for row in group)),
                "has_inf": bool(any(bool(row["has_inf"]) for row in group)),
            }
        )
        out.append(base)
    return out


def select_case_subset(cases: Sequence[PointPairCase], max_points: int) -> List[PointPairCase]:
    out = []
    for case in cases:
        n0 = min(max_points, case.points0.shape[0])
        n1 = min(max_points, case.points1.shape[0])
        matches0 = None
        if case.matches0 is not None:
            matches0 = np.full((n0,), -1, dtype=np.int64)
            for src in range(n0):
                tgt = int(case.matches0[src]) if src < len(case.matches0) else -1
                if 0 <= tgt < n1:
                    matches0[src] = tgt
        out.append(
            PointPairCase(
                pair_id=case.pair_id,
                scene=case.scene,
                cloud0=case.cloud0,
                cloud1=case.cloud1,
                points0=case.points0[:n0],
                points1=case.points1[:n1],
                features0=case.features0[:n0],
                features1=case.features1[:n1],
                matches0=matches0,
                gt_transform=case.gt_transform,
                feature_mode=case.feature_mode,
                source_file=case.source_file,
                threshold_m=case.threshold_m,
            )
        )
    return out


def estimate_rigid_transform(src: np.ndarray, tgt: np.ndarray) -> Optional[np.ndarray]:
    if src.shape[0] < 3 or tgt.shape[0] < 3:
        return None
    src_mean = np.mean(src, axis=0)
    tgt_mean = np.mean(tgt, axis=0)
    src_centered = src - src_mean
    tgt_centered = tgt - tgt_mean
    h = src_centered.T @ tgt_centered
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    t = tgt_mean - r @ src_mean
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = r
    transform[:3, 3] = t
    return transform


def transform_errors(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    r_delta = pred[:3, :3] @ gt[:3, :3].T
    trace = np.clip((np.trace(r_delta) - 1.0) / 2.0, -1.0, 1.0)
    rot_deg = float(np.degrees(np.arccos(trace)))
    trans = float(np.linalg.norm(pred[:3, 3] - gt[:3, 3]))
    return rot_deg, trans
