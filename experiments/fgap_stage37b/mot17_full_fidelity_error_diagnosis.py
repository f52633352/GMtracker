from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from mot17_calibrated_eval import ensure_dir, read_csv, write_csv


def _float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def diagnose(stage33a_dir: Path, stage36b_dir: Path, output_dir: Path) -> dict[str, Any]:
    stage = ensure_dir(output_dir / "stage37b_c_error_diagnosis")
    stage33_seq = read_csv(stage33a_dir / "stage33a_c_metrics" / "mot17_sequence_metrics.csv")
    stage36_seq = read_csv(stage36b_dir / "stage36b_e_metric_recompute" / "mot17_full_fidelity_sequence_metrics.csv")
    stage36_summary = read_csv(stage36b_dir / "stage36b_d_retained_associations" / "retained_association_summary.csv")
    retained_root = stage36b_dir / "stage36b_d_retained_associations" / "retained_association_outputs" / "full_fidelity"
    removed_rows = []
    for path in (retained_root / "removed_associations").glob("*.csv"):
        removed_rows.extend(read_csv(path))
    diag = []
    for s33 in [r for r in stage33_seq if r.get("method") == "FGAP_adaptive_k_affinity_motion_union"]:
        seq = s33["sequence"]
        s36 = next((r for r in stage36_seq if r.get("method") == "MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B" and r.get("sequence") == seq), {})
        seq_frames = [r for r in stage36_summary if r.get("sequence") == seq and r.get("selection_mode") == "full_fidelity"]
        avg_red = sum(_float(r, "candidate_reduction") for r in seq_frames) / len(seq_frames) if seq_frames else 0.0
        diag.append({
            "sequence": seq,
            "stage33a_MOTA": s33.get("MOTA", ""),
            "stage36b_MOTA": s36.get("MOTA", ""),
            "delta_MOTA": _float(s36, "MOTA") - _float(s33, "MOTA"),
            "stage33a_IDs": s33.get("IDs", ""),
            "stage36b_IDs": s36.get("IDs", ""),
            "delta_IDs": _float(s36, "IDs") - _float(s33, "IDs"),
            "avg_candidate_reduction": avg_red,
            "diagnosis": "worse IDs correlate with aggressive full-fidelity pruning" if _float(s36, "IDs") > _float(s33, "IDs") else "no ID switch increase",
        })
    failure_frames = []
    for row in stage36_summary:
        if row.get("selection_mode") != "full_fidelity":
            continue
        reduction = _float(row, "candidate_reduction")
        retained = _float(row, "retained_count")
        tracks = max(1.0, _float(row, "track_count"))
        dets = max(1.0, _float(row, "detection_count"))
        if reduction >= 0.49 or retained / tracks < 2.0 or retained / dets < 2.0:
            failure_frames.append({
                "sequence": row.get("sequence"),
                "frame": row.get("frame"),
                "candidate_count": row.get("candidate_count"),
                "retained_count": row.get("retained_count"),
                "candidate_reduction": row.get("candidate_reduction"),
                "retained_per_track": retained / tracks,
                "retained_per_detection": retained / dets,
                "risk_factor": "high_reduction_or_low_retained_density",
            })
    removed_audit = []
    for row in removed_rows:
        identity = _float(row, "identity_score", _float(row, "association_score"))
        motion = _float(row, "motion_score", 0.0)
        sens = _float(row, "edge_sensitivity")
        if identity >= 0.80 or motion >= 0.10 or sens >= 0.5:
            removed_audit.append({
                "sequence": row.get("sequence"),
                "frame": row.get("frame"),
                "association_id": row.get("association_id"),
                "association_score": row.get("association_score"),
                "identity_score": row.get("identity_score", ""),
                "motion_score": row.get("motion_score", ""),
                "edge_sensitivity": row.get("edge_sensitivity"),
                "reason": "removed high-confidence/motion/sensitivity candidate",
            })
    write_csv(stage / "id_switch_diagnosis.csv", diag)
    write_csv(stage / "pruning_failure_frames.csv", failure_frames)
    write_csv(stage / "removed_good_candidate_audit.csv", removed_audit[:2000])
    report = [
        "# Stage36B ID-Switch Diagnosis",
        "",
        "GT is used here only for metric-level diagnosis, not for pruning or per-frame oracle config selection.",
        f"- Sequence diagnosis rows: `{len(diag)}`",
        f"- Pruning risk frames: `{len(failure_frames)}`",
        f"- Removed high-confidence/motion/sensitivity candidates sampled: `{min(len(removed_audit), 2000)}`",
        "",
        "Main diagnosis: Stage36B reaches about 0.5 candidate reduction, but the retained density and removed-candidate audit show plausible identity-continuity loss points. Stage37B therefore searches lower reduction targets and stronger identity/motion protections.",
    ]
    (stage / "error_diagnosis_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"diagnosis_rows": diag, "failure_frame_count": len(failure_frames), "removed_good_candidate_count": len(removed_audit)}

