import csv
import os
import sys
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage4.scannet_mini_adapter import assign_with_mask, candidate_mask
from experiments.fgap_stage4.superglue_npz_adapter import feature_affinity, load_superglue_case


SCANNET_COLUMNS = [
    "setting",
    "method",
    "num_pairs",
    "max_keypoints",
    "k",
    "probe_budget_nodes",
    "AUC_5",
    "AUC_10",
    "AUC_20",
    "MatchPrecision",
    "MatchingScore",
    "candidate_reduction",
    "match_retention",
    "match_accuracy",
    "agreement_with_full",
    "metric_status",
    "metric_notes",
]


def read_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([{key: csv_safe(value) for key, value in row.items()} for row in rows])


def write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def as_float(value: object) -> float:
    try:
        if value in ("", "NA", None):
            return float("nan")
        return float(value)
    except Exception:
        return float("nan")


def csv_safe(value: object) -> object:
    if isinstance(value, float) and not np.isfinite(value):
        return "NA"
    return value


def mean(values: Iterable[object]) -> float:
    clean = [as_float(v) for v in values]
    clean = [v for v in clean if np.isfinite(v)]
    return float(np.mean(clean)) if clean else float("nan")


def fmt(value: object) -> str:
    f = as_float(value)
    return f"{f:.4f}" if np.isfinite(f) else "NA"


def stable_seed(*parts: object) -> int:
    text = "::".join(str(part) for part in parts)
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)) % (2**32 - 1)


def pair_id_from_names(image0: str, image1: str) -> str:
    return os.path.splitext(os.path.basename(image0))[0] + "_" + os.path.splitext(os.path.basename(image1))[0]


def normalize_pair_id(pair_id: str) -> str:
    return pair_id[:-8] if pair_id.endswith("_matches") else pair_id


def load_pair_geometry(pair_list: str) -> Dict[str, Dict[str, np.ndarray]]:
    out: Dict[str, Dict[str, np.ndarray]] = {}
    if not os.path.exists(pair_list):
        return out
    with open(pair_list, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 38:
                continue
            image0, image1 = parts[0], parts[1]
            values = [float(x) for x in parts[4:]]
            if len(values) < 34:
                continue
            k0 = np.asarray(values[0:9], dtype=np.float64).reshape(3, 3)
            k1 = np.asarray(values[9:18], dtype=np.float64).reshape(3, 3)
            t_0to1 = np.asarray(values[18:34], dtype=np.float64).reshape(4, 4)
            out[pair_id_from_names(image0, image1)] = {"K0": k0, "K1": k1, "T_0to1": t_0to1}
    return out


def pose_auc(errors: Sequence[float], thresholds: Sequence[float]) -> List[float]:
    if not errors:
        return [float("nan") for _ in thresholds]
    finite_or_cap = np.asarray([float(e) if np.isfinite(e) else 1e9 for e in errors], dtype=np.float64)
    out = []
    for threshold in thresholds:
        clipped = np.concatenate([[0.0], np.sort(finite_or_cap[finite_or_cap <= threshold]), [threshold]])
        if clipped.size <= 2:
            out.append(0.0)
            continue
        recall = np.linspace(0.0, float(np.sum(finite_or_cap <= threshold)) / len(finite_or_cap), clipped.size)
        out.append(float(np.trapz(recall, clipped) / threshold))
    return out


def rotation_error_deg(r_est: np.ndarray, r_gt: np.ndarray) -> float:
    r_delta = r_est @ r_gt.T
    trace = np.clip((np.trace(r_delta) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace)))


def translation_error_deg(t_est: np.ndarray, t_gt: np.ndarray) -> float:
    a = np.asarray(t_est, dtype=np.float64).reshape(-1)
    b = np.asarray(t_gt, dtype=np.float64).reshape(-1)
    if np.linalg.norm(a) < 1e-12 or np.linalg.norm(b) < 1e-12:
        return float("inf")
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    cos = np.clip(float(np.dot(a, b)), -1.0, 1.0)
    err = float(np.degrees(np.arccos(cos)))
    return min(err, 180.0 - err)


def estimate_pose_error(case, assignment: np.ndarray, geom: Dict[str, np.ndarray], cv2_module) -> Tuple[float, str]:
    if cv2_module is None:
        return float("nan"), "missing OpenCV; pose AUC not computed"
    if geom is None:
        return float("nan"), "missing GT pose/intrinsics for pair"
    if assignment is None or len(assignment) < 5:
        return float("inf"), "insufficient correspondences for essential matrix"
    pts0 = np.asarray(case.keypoints0[assignment[:, 0], :2], dtype=np.float64)
    pts1 = np.asarray(case.keypoints1[assignment[:, 1], :2], dtype=np.float64)
    try:
        pts0n = cv2_module.undistortPoints(pts0.reshape(-1, 1, 2), geom["K0"], None).reshape(-1, 2)
        pts1n = cv2_module.undistortPoints(pts1.reshape(-1, 1, 2), geom["K1"], None).reshape(-1, 2)
        essential, mask = cv2_module.findEssentialMat(
            pts0n,
            pts1n,
            focal=1.0,
            pp=(0.0, 0.0),
            method=cv2_module.RANSAC,
            prob=0.999,
            threshold=1e-3,
            maxIters=500,
        )
    except Exception as exc:
        return float("inf"), f"findEssentialMat failed: {repr(exc)[:80]}"
    if essential is None:
        return float("inf"), "findEssentialMat returned no model"
    if essential.ndim == 2 and essential.shape[0] > 3:
        essential = essential[:3, :]
    try:
        _, r_est, t_est, _ = cv2_module.recoverPose(essential, pts0n, pts1n, mask=mask)
    except Exception as exc:
        return float("inf"), f"recoverPose failed: {repr(exc)[:80]}"
    gt = geom["T_0to1"]
    r_err = rotation_error_deg(r_est, gt[:3, :3])
    t_err = translation_error_deg(t_est, gt[:3, 3])
    return max(r_err, t_err), "pose AUC best-effort from OpenCV essential matrix and sample-pair GT"


def evaluate_setting(
    cases,
    geometry: Dict[str, Dict[str, np.ndarray]],
    method: str,
    max_keypoints: int,
    k: int,
    probe_budget_nodes: int,
    cv2_module,
    compute_pose: bool,
) -> Dict[str, object]:
    pose_errors = []
    precisions = []
    matching_scores = []
    reductions = []
    retentions = []
    accuracies = []
    agreements = []
    notes = set()
    for npz_path in cases:
        case = load_superglue_case(npz_path, max_keypoints=max_keypoints)
        affinity = feature_affinity(case)
        full_mask, _ = candidate_mask("full_matching", affinity, k=1, seed=0, probe_budget_nodes=probe_budget_nodes)
        full_assignment = assign_with_mask(affinity, full_mask)
        method_k = 1 if method == "full_matching" else max(1, int(k))
        mask, _ = candidate_mask(
            method,
            affinity,
            k=method_k,
            seed=stable_seed(case.pair_id, method, k, probe_budget_nodes),
            probe_budget_nodes=probe_budget_nodes,
        )
        assignment = assign_with_mask(affinity, mask)
        before = int(mask.shape[0] * mask.shape[1])
        after = int(mask.sum())
        reductions.append(float(1.0 - after / max(1, before)))
        correct = 0
        gt_total = 0
        if case.matches0 is not None:
            gt_total = int(np.sum(case.matches0 >= 0))
            for src, tgt in assignment:
                if 0 <= int(src) < len(case.matches0) and int(case.matches0[int(src)]) == int(tgt):
                    correct += 1
            retained = []
            for src, tgt in enumerate(case.matches0):
                if int(tgt) >= 0:
                    retained.append(bool(mask[src, int(tgt)]))
            retentions.append(float(np.mean(retained)) if retained else float("nan"))
        accuracies.append(float(correct / max(1, gt_total)) if gt_total else float("nan"))
        precisions.append(float(correct / max(1, len(assignment))) if len(assignment) else float("nan"))
        matching_scores.append(float(correct / max(1, case.keypoints0.shape[0])))
        full_set = set((int(a), int(b)) for a, b in full_assignment)
        pred_set = set((int(a), int(b)) for a, b in assignment)
        agreements.append(float(len(full_set & pred_set) / max(1, len(full_set | pred_set))))
        if compute_pose:
            pose_error, note = estimate_pose_error(case, assignment, geometry.get(normalize_pair_id(case.pair_id)), cv2_module)
            if note:
                notes.add(note)
            pose_errors.append(pose_error)
    if compute_pose and cv2_module is not None:
        auc5, auc10, auc20 = pose_auc(pose_errors, [5.0, 10.0, 20.0])
        failed = sum(1 for err in pose_errors if not np.isfinite(err))
        if failed:
            notes.add(f"{failed}/{len(pose_errors)} pairs had failed or insufficient pose estimates")
    elif compute_pose:
        auc5, auc10, auc20 = float("nan"), float("nan"), float("nan")
        notes.add("AUC unavailable: OpenCV is not installed")
    else:
        auc5, auc10, auc20 = float("nan"), float("nan"), float("nan")
        notes.add("AUC not computed for ablation-only row; pose AUC restricted to max_keypoints=128, k=2, probe_budget_nodes=8")
    return {
        "setting": "stage4e_descriptor_ablation_best_effort_pose_auc",
        "method": method,
        "num_pairs": len(cases),
        "max_keypoints": max_keypoints,
        "k": 0 if method == "full_matching" else k,
        "probe_budget_nodes": probe_budget_nodes,
        "AUC_5": auc5,
        "AUC_10": auc10,
        "AUC_20": auc20,
        "MatchPrecision": mean(precisions),
        "MatchingScore": mean(matching_scores),
        "candidate_reduction": mean(reductions),
        "match_retention": mean(retentions),
        "match_accuracy": mean(accuracies),
        "agreement_with_full": mean(agreements),
        "metric_status": "partial_paper_aligned",
        "metric_notes": "; ".join(sorted(notes | {"controlled ScanNet-mini, not official benchmark", "MatchingScore uses correct_matches/source_keypoints controlled definition"})),
    }


def compute_scannet_paper_metrics(outputs_root: str, superglue_root: str, output_dir: str) -> List[Dict[str, object]]:
    try:
        import cv2  # type: ignore
    except Exception:
        cv2 = None
    descriptor_dir = os.path.join(outputs_root, "fgap_stage4d_scannet_descriptor_mini", "descriptor_npz")
    ablation_path = os.path.join(outputs_root, "fgap_stage4e_scannet_descriptor_ablation", "ablation_results.csv")
    pair_list = os.path.join(superglue_root, "assets", "scannet_sample_pairs_with_gt.txt")
    geometry = load_pair_geometry(pair_list)
    npz_files = sorted(os.path.join(descriptor_dir, name) for name in os.listdir(descriptor_dir) if name.endswith(".npz")) if os.path.exists(descriptor_dir) else []
    ablation_rows = read_csv(ablation_path)
    settings = sorted(
        set(
            (
                int(row["max_keypoints"]),
                int(row["k"]),
                int(row["probe_budget_nodes"]),
            )
            for row in ablation_rows
            if row.get("method") != "full_matching"
        )
    )
    if not settings:
        settings = [(128, 2, 8)]
    methods = ["full_matching", "random_topk", "affinity_topk", "sensitivity_topk"]
    rows: List[Dict[str, object]] = []
    for max_keypoints, k, probe in settings:
        for method in methods:
            compute_pose = max_keypoints == 128 and k == 2 and probe == 8
            rows.append(evaluate_setting(npz_files, geometry, method, max_keypoints, k, probe, cv2, compute_pose))
    write_csv(os.path.join(output_dir, "scannet_paper_metrics.csv"), SCANNET_COLUMNS, rows)
    write_report(os.path.join(output_dir, "scannet_paper_metrics_report.md"), descriptor_dir, pair_list, rows, cv2 is not None)
    return rows


def write_report(path: str, descriptor_dir: str, pair_list: str, rows: Sequence[Dict[str, object]], has_cv2: bool) -> None:
    default_rows = [row for row in rows if int(row["max_keypoints"]) == 128 and int(row["k"]) == 2 and int(row["probe_budget_nodes"]) == 8]
    lines = [
        "# ScanNet Paper-Metric Alignment",
        "",
        "This is a controlled ScanNet-mini evaluation, not an official ScanNet benchmark.",
        "",
        f"- Descriptor source: `{descriptor_dir}`",
        f"- Pair list: `{pair_list}`",
        f"- OpenCV pose estimation available: {str(has_cv2).lower()}",
        "- Pose AUC is best-effort from sample-pair intrinsics/GT pose and method-retained descriptor matches.",
        "- Match Precision and Matching Score use controlled GT-match labels from existing descriptor `.npz` files.",
        "",
        "| method | max kpts | k | probe | AUC@5 | AUC@10 | AUC@20 | precision | matching score | reduction | retention | accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in default_rows:
        lines.append(
            f"| {row['method']} | {row['max_keypoints']} | {row['k']} | {row['probe_budget_nodes']} | "
            f"{fmt(row['AUC_5'])} | {fmt(row['AUC_10'])} | {fmt(row['AUC_20'])} | "
            f"{fmt(row['MatchPrecision'])} | {fmt(row['MatchingScore'])} | {fmt(row['candidate_reduction'])} | "
            f"{fmt(row['match_retention'])} | {fmt(row['match_accuracy'])} |"
        )
    lines.extend(["", "## Caveat", "", "- controlled ScanNet-mini, not full benchmark."])
    write_text(path, "\n".join(lines))
