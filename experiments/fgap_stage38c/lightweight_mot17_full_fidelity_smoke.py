from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


SEQUENCES = ["MOT17-02", "MOT17-05", "MOT17-09", "MOT17-10"]


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def build_lightweight_split(frames_per_sequence: int, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    split = {
        "level": "LEVEL_2" if frames_per_sequence >= 20 else "LEVEL_1",
        "sequences": SEQUENCES,
        "frames_per_sequence": int(frames_per_sequence),
        "total_frames": int(frames_per_sequence) * len(SEQUENCES),
        "frame_ranges": {seq: [1, int(frames_per_sequence)] for seq in SEQUENCES},
        "selection_rule": "first_N_frames_from_stage33a_controlled_range_not_metric_based",
    }
    (output_dir / "lightweight_split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    report = [
        "# Stage 38C Lightweight Split",
        "",
        f"- Frames per sequence: `{frames_per_sequence}`",
        f"- Total frames: `{split['total_frames']}`",
        "- Includes MOT17-10.",
        "- No metric-based frame selection.",
    ]
    (output_dir / "lightweight_split_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return split


def run_baseline_stage33a(repo_root: Path, mot_root: Path, npy_root: Path, frames_per_sequence: int, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = output_dir / "lightweight_baseline_stage33a_summary.csv"
    if existing.exists():
        rows = read_csv(existing)
        baseline = next((r for r in rows if r.get("method") == "baseline_full_gm_adapter"), {})
        stage33a = next((r for r in rows if r.get("method") == "FGAP_adaptive_k_affinity_motion_union"), {})
        return {"passed": bool(baseline and stage33a), "baseline": baseline, "stage33a": stage33a, "runner_output": "reused_existing_lightweight_summary", "blockers": []}
    runner_out = output_dir / "stage2h_lightweight_runner"
    cmd = [
        sys.executable,
        "experiments/fgap_stage2/run_stage2h_motion_switch_control.py",
        "--mot_root",
        str(mot_root),
        "--npy_root",
        str(npy_root),
        "--sequences",
        *SEQUENCES,
        "--max_frames",
        str(frames_per_sequence),
        "--strategies",
        "adaptive_k_affinity_motion_union",
        "--output_dir",
        str(runner_out),
    ]
    proc = subprocess.run(cmd, cwd=str(repo_root), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    rows = read_csv(runner_out / "strategy_metric_results.csv")
    safety = read_csv(runner_out / "pruning_safety_summary.csv")
    overall = [r for r in rows if r.get("sequence") == "OVERALL"]
    baseline = next((r for r in overall if r.get("strategy") == "baseline_full_gm_adapter"), {})
    stage33a = next((r for r in overall if r.get("strategy") == "adaptive_k_affinity_motion_union"), {})
    # Stage2H metric columns use misses/switches/precision/recall.
    baseline_row = normalize_stage2h("baseline_full_gm_adapter", baseline, 0.0)
    red = mean_reduction([r for r in safety if r.get("strategy") == "adaptive_k_affinity_motion_union"])
    stage33a_row = normalize_stage2h("FGAP_adaptive_k_affinity_motion_union", stage33a, red)
    write_csv(output_dir / "lightweight_baseline_stage33a_summary.csv", [baseline_row, stage33a_row])
    passed = proc.returncode == 0 and bool(baseline) and bool(stage33a)
    report = [
        "# Stage 38C Baseline / Stage33A Lightweight Sanity",
        "",
        f"- Runner return code: `{proc.returncode}`",
        f"- Sanity passed: `{passed}`",
        f"- Baseline MOTA/IDF1/IDs: `{baseline_row.get('MOTA')}` / `{baseline_row.get('IDF1')}` / `{baseline_row.get('IDs')}`",
        f"- Stage33A MOTA/IDF1/IDs: `{stage33a_row.get('MOTA')}` / `{stage33a_row.get('IDF1')}` / `{stage33a_row.get('IDs')}`",
    ]
    if proc.returncode != 0:
        report.extend(["", "## stderr", "", proc.stderr[-2000:]])
    (output_dir / "lightweight_baseline_stage33a_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"passed": passed, "baseline": baseline_row, "stage33a": stage33a_row, "runner_output": str(runner_out), "blockers": [] if passed else ["BASELINE_STAGE33A_LIGHTWEIGHT_SANITY_FAILED"]}


def normalize_stage2h(method: str, row: Dict[str, str], candidate_reduction: float | str) -> Dict[str, object]:
    return {
        "method": method,
        "frames": row.get("frames_evaluated", ""),
        "MOTA": to_float(row.get("MOTA")),
        "IDF1": to_float(row.get("IDF1")),
        "FP": to_float(row.get("FP")),
        "FN": to_float(row.get("misses")),
        "IDs": to_float(row.get("switches")),
        "Precision": to_float(row.get("precision")),
        "Recall": to_float(row.get("recall")),
        "candidate_reduction": candidate_reduction,
        "metric_status": "fresh_lightweight_controlled",
    }


def run_stage36b_fixed_smoke(
    repo_root: Path,
    npy_root: Path,
    stage33a_dir: Path,
    stage34a_dir: Path,
    frames_per_sequence: int,
    output_dir: Path,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_summary = output_dir / "stage36b_e_metric_recompute" / "mot17_full_fidelity_summary.csv"
    existing_reduction = output_dir / "stage36b_d_retained_associations" / "candidate_reduction_summary.csv"
    if existing_summary.exists() and existing_reduction.exists():
        rows = read_csv(existing_summary)
        reductions = read_csv(existing_reduction)
        full = next((r for r in rows if r.get("method") == "MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B"), {})
        baseline = next((r for r in rows if r.get("method") == "baseline_full_gm_adapter"), {})
        stage33a = next((r for r in rows if r.get("method") == "FGAP_adaptive_k_affinity_motion_union"), {})
        conf = next((r for r in rows if r.get("method") == "confidence_top_p_same_retained"), {})
        rnd = next((r for r in rows if r.get("method") == "random_same_retained"), {})
        red = next((r for r in reductions if r.get("method") == "full_fidelity"), {})
        if not (output_dir / "lightweight_stage36b_summary.csv").exists():
            shutil.copyfile(existing_summary, output_dir / "lightweight_stage36b_summary.csv")
        if not (output_dir / "candidate_reduction_summary.csv").exists():
            shutil.copyfile(existing_reduction, output_dir / "candidate_reduction_summary.csv")
        return {
            "success": bool(full),
            "metrics": full,
            "candidate_reduction": red.get("candidate_reduction", full.get("candidate_reduction", "")),
            "baseline": baseline,
            "stage33a": stage33a,
            "confidence_top_p": conf,
            "random": rnd,
            "blockers": [] if full else ["LIGHTWEIGHT_STAGE36B_EXISTING_METRICS_MISSING_FULL_METHOD"],
        }
    import experiments.fgap_stage36b.mot17_retained_association_generator as gen
    import experiments.fgap_stage36b.mot17_fresh_metric_recompute as met

    old_frames_per_sequence = gen.FRAMES_PER_SEQUENCE
    old_metric_frames = met.FRAMES
    try:
        gen.FRAMES_PER_SEQUENCE = int(frames_per_sequence)
        met.FRAMES = list(range(1, int(frames_per_sequence) + 1))
        retained = gen.generate_retained_associations(repo_root, npy_root, stage34a_dir, output_dir)
        metrics = met.recompute_metrics(repo_root, stage33a_dir, output_dir, retained.get("candidate_reduction", ""))
    finally:
        gen.FRAMES_PER_SEQUENCE = old_frames_per_sequence
        met.FRAMES = old_metric_frames
    source_summary = output_dir / "stage36b_e_metric_recompute" / "mot17_full_fidelity_summary.csv"
    source_reduction = output_dir / "stage36b_d_retained_associations" / "candidate_reduction_summary.csv"
    if source_summary.exists():
        shutil.copyfile(source_summary, output_dir / "lightweight_stage36b_summary.csv")
    if source_reduction.exists():
        shutil.copyfile(source_reduction, output_dir / "candidate_reduction_summary.csv")
    retained_root = output_dir / "stage36b_d_retained_associations" / "retained_association_outputs"
    target_root = output_dir / "retained_association_outputs"
    if retained_root.exists() and not target_root.exists():
        shutil.copytree(retained_root, target_root)
    full = metrics.get("full_metrics", {})
    success = bool(retained.get("retained_generated")) and bool(full)
    blockers = list(retained.get("retained_blockers", [])) + list(metrics.get("metric_blockers", []))
    if not success and not blockers:
        blockers.append("LIGHTWEIGHT_STAGE36B_SMOKE_FAILED")
    report = [
        "# Stage 38C Stage36B Fixed Full-Fidelity Smoke",
        "",
        f"- Frames per sequence: `{frames_per_sequence}`",
        f"- Smoke success: `{success}`",
        f"- Candidate reduction: `{retained.get('candidate_reduction', '')}`",
        f"- Blockers: `{'; '.join(blockers) if blockers else 'none'}`",
    ]
    (output_dir / "full_fidelity_smoke_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {
        "success": success,
        "metrics": full,
        "candidate_reduction": retained.get("candidate_reduction", ""),
        "baseline": metrics.get("baseline_metrics", {}),
        "stage33a": metrics.get("stage33a_metrics", {}),
        "confidence_top_p": next((r for r in metrics.get("summary_rows", []) if r.get("method") == "confidence_top_p_same_retained"), {}),
        "random": next((r for r in metrics.get("summary_rows", []) if r.get("method") == "random_same_retained"), {}),
        "blockers": blockers,
    }


def to_float(value: object) -> float | str:
    try:
        if value in (None, ""):
            return ""
        return float(value)
    except (TypeError, ValueError):
        return ""


def mean_reduction(rows: List[Dict[str, str]]) -> float:
    vals = [to_float(r.get("candidate_reduction_ratio")) for r in rows]
    nums = [float(v) for v in vals if v != ""]
    return sum(nums) / len(nums) if nums else 0.0
