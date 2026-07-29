from __future__ import annotations

import csv
import json
import shutil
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


def resolve_sequence_root(mot_root: Path, sequence: str) -> Path:
    direct = mot_root / sequence
    if direct.exists():
        return direct
    for suffix in ["FRCNN", "DPM", "SDP"]:
        candidate = mot_root / f"{sequence}-{suffix}"
        if candidate.exists():
            return candidate
    matches = sorted(mot_root.glob(f"{sequence}-*"))
    return matches[0] if matches else direct


def validate_full200_split(mot_root: Path, npy_root: Path, stage33a_dir: Path, stage34a_dir: Path, stage38c_dir: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    checks: Dict[str, Path] = {
        "npytrain_gt": npy_root,
        "stage33a_metrics": stage33a_dir / "stage33a_c_metrics" / "mot17_metric_summary.csv",
        "stage34a_llm_labels": stage34a_dir / "stage34a_c_llm_teacher" / "mot17_llm_parsed.jsonl",
        "stage34a_student_model": stage34a_dir / "stage34a_d_student" / "student_model.pkl",
        "stage34a_student_predictions": stage34a_dir / "stage34a_d_student" / "student_predictions.csv",
        "stage34a_node_forgetting": stage34a_dir / "stage34a_e_forgetting" / "node_forgetting_audit.csv",
        "stage34a_edge_forgetting": stage34a_dir / "stage34a_e_forgetting" / "edge_forgetting_audit.csv",
        "stage34a_sensitivity": stage34a_dir / "stage34a_f_sensitivity" / "node_sensitivity.csv",
        "stage34a_partition_config": stage34a_dir / "stage34a_g_partition" / "selected_config.json",
        "stage38c_dashboard": stage38c_dir / "stage38c_dashboard.json",
    }
    rows: List[Dict[str, object]] = []
    for seq in SEQUENCES:
        root = resolve_sequence_root(mot_root, seq)
        checks[f"{seq}_sequence_root"] = root
        checks[f"{seq}_img1"] = root / "img1"
        checks[f"{seq}_det"] = root / "det"
        checks[f"{seq}_gt"] = root / "gt"
    for name, path in checks.items():
        rows.append({"component": name, "path": str(path), "exists": path.exists()})
    missing = [str(row["component"]) for row in rows if not row["exists"]]
    passed = not missing
    write_csv(output_dir / "full200_split_validation.csv", rows)
    report = [
        "# Stage 38D Full-200 Split Validation",
        "",
        f"- Split validated: `{passed}`",
        "- Sequences: `MOT17-02, MOT17-05, MOT17-09, MOT17-10`",
        "- Frames per sequence: `50`",
        "- Total frames: `200`",
        f"- Missing items: `{'; '.join(missing) if missing else 'none'}`",
    ]
    (output_dir / "full200_split_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"passed": passed, "missing": missing}


def rerun_fixed_full200(repo_root: Path, npy_root: Path, stage33a_dir: Path, stage34a_dir: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    import experiments.fgap_stage36b.mot17_retained_association_generator as gen
    import experiments.fgap_stage36b.mot17_fresh_metric_recompute as met

    old_frames_per_sequence = gen.FRAMES_PER_SEQUENCE
    old_metric_frames = met.FRAMES
    try:
        gen.FRAMES_PER_SEQUENCE = 50
        met.FRAMES = list(range(1, 51))
        retained = gen.generate_retained_associations(repo_root, npy_root, stage34a_dir, output_dir)
        metrics = met.recompute_metrics(repo_root, stage33a_dir, output_dir, retained.get("candidate_reduction", ""))
    finally:
        gen.FRAMES_PER_SEQUENCE = old_frames_per_sequence
        met.FRAMES = old_metric_frames
    source_summary = output_dir / "stage36b_e_metric_recompute" / "mot17_full_fidelity_summary.csv"
    source_sequence = output_dir / "stage36b_e_metric_recompute" / "mot17_full_fidelity_sequence_metrics.csv"
    source_reduction = output_dir / "stage36b_d_retained_associations" / "candidate_reduction_summary.csv"
    if source_summary.exists():
        shutil.copyfile(source_summary, output_dir / "full200_stage36b_summary.csv")
    if source_sequence.exists():
        shutil.copyfile(source_sequence, output_dir / "full200_stage36b_sequence_metrics.csv")
    if source_reduction.exists():
        shutil.copyfile(source_reduction, output_dir / "candidate_reduction_summary.csv")
    retained_root = output_dir / "stage36b_d_retained_associations" / "retained_association_outputs"
    target_root = output_dir / "retained_association_outputs"
    if retained_root.exists() and not target_root.exists():
        shutil.copytree(retained_root, target_root)
    full = metrics.get("full_metrics", {})
    blockers = list(retained.get("retained_blockers", [])) + list(metrics.get("metric_blockers", []))
    success = bool(retained.get("retained_generated")) and bool(full) and not blockers
    if not success and not blockers:
        blockers.append("FULL200_STAGE36B_RERUN_FAILED")
    report = [
        "# Stage 38D Full-200 Fixed Stage36B Rerun",
        "",
        f"- Rerun success: `{success}`",
        f"- Candidate reduction: `{retained.get('candidate_reduction', '')}`",
        f"- Blockers: `{'; '.join(blockers) if blockers else 'none'}`",
        "- No LLM API, no tuning, no Stage37B grid.",
    ]
    (output_dir / "full200_rerun_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {
        "success": success,
        "metrics": full,
        "candidate_reduction": retained.get("candidate_reduction", ""),
        "baseline": metrics.get("baseline_metrics", {}),
        "stage33a": metrics.get("stage33a_metrics", {}),
        "blockers": blockers,
    }

