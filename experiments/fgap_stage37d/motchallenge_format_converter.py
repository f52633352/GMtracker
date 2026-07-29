from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage37d.trackeval_feasibility_audit import read_csv, write_csv, write_text


SEQUENCES = ["MOT17-02", "MOT17-05", "MOT17-09", "MOT17-10"]


def method_paths(repo_root: Path, stage38d_dir: Path) -> Dict[str, Dict[str, Path]]:
    stage2h = repo_root / "outputs" / "fgap_stage2h_motion_switch_control"
    return {
        "baseline_full_gm_adapter": {
            "result_dir": stage2h / "results" / "baseline_full_gm_adapter",
            "gt_dir": stage2h / "gt",
        },
        "Stage33A_FGAP_adaptive_k_affinity_motion_union": {
            "result_dir": stage2h / "results" / "adaptive_k_affinity_motion_union",
            "gt_dir": stage2h / "gt",
        },
        "Stage36B_38D_full_fidelity": {
            "result_dir": stage38d_dir / "stage38d_b_full200_rerun" / "retained_association_outputs" / "full_fidelity" / "tracking_outputs",
            "gt_dir": stage2h / "gt",
        },
        "confidence_top_p_same_retained": {
            "result_dir": stage38d_dir / "stage38d_b_full200_rerun" / "retained_association_outputs" / "confidence_top_p" / "tracking_outputs",
            "gt_dir": stage2h / "gt",
        },
        "random_same_retained": {
            "result_dir": stage38d_dir / "stage38d_b_full200_rerun" / "retained_association_outputs" / "random_same_retained" / "tracking_outputs",
            "gt_dir": stage2h / "gt",
        },
    }


def _row_field_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                return len(line.split(","))
    return 0


def _has_frames_ids_boxes(path: Path) -> Dict[str, object]:
    fields = _row_field_count(path)
    return {
        "field_count": fields,
        "frame_id_available": fields >= 1,
        "object_id_available": fields >= 2,
        "bbox_available": fields >= 6,
        "confidence_available_or_defaultable": fields >= 7,
        "motchallenge_rows_formable": fields >= 6,
    }


def audit_output_format(repo_root: Path, output_dir: Path, stage38d_dir: Path) -> Dict[str, object]:
    stage = output_dir / "stage37d_b_format_audit"
    paths = method_paths(repo_root, stage38d_dir)
    rows: List[Dict[str, object]] = []
    conv_rows: List[Dict[str, object]] = []
    for method, info in paths.items():
        result_dir = info["result_dir"]
        gt_dir = info["gt_dir"]
        for seq in SEQUENCES:
            result_path = result_dir / f"{seq}.txt"
            gt_path = gt_dir / seq / "gt" / "gt.txt"
            result_fields = _has_frames_ids_boxes(result_path)
            gt_fields = _has_frames_ids_boxes(gt_path)
            row = {
                "method": method,
                "sequence": seq,
                "result_path": str(result_path.relative_to(repo_root)) if result_path.exists() else str(result_path),
                "track_output_exists": result_path.exists(),
                "gt_path": str(gt_path.relative_to(repo_root)) if gt_path.exists() else str(gt_path),
                "gt_exists": gt_path.exists(),
                **result_fields,
            }
            rows.append(row)
            convertible = bool(result_path.exists() and gt_path.exists() and result_fields["motchallenge_rows_formable"] and gt_fields["motchallenge_rows_formable"])
            reason = "OK" if convertible else "FORMAT_BLOCKED_MISSING_FIELDS"
            missing = []
            if not result_path.exists():
                missing.append("track_output")
            if not gt_path.exists():
                missing.append("gt")
            if not result_fields["bbox_available"]:
                missing.append("result_bbox")
            if not gt_fields["bbox_available"]:
                missing.append("gt_bbox")
            conv_rows.append({
                "method": method,
                "sequence": seq,
                "motchallenge_format_convertible": convertible,
                "reason": reason,
                "missing_fields": "|".join(missing),
            })
    write_csv(stage / "mot_output_format_audit.csv", rows)
    write_csv(stage / "conversion_feasibility.csv", conv_rows)
    convertible_all_core = all(r["motchallenge_format_convertible"] for r in conv_rows if r["method"] in {
        "baseline_full_gm_adapter",
        "Stage33A_FGAP_adaptive_k_affinity_motion_union",
        "Stage36B_38D_full_fidelity",
    })
    write_text(
        stage / "format_audit_report.md",
        "# MOT Output Format Audit\n\n"
        f"- core methods convertible: {convertible_all_core}\n"
        "- required fields: frame id, object id, bbox; confidence can be defaulted\n",
    )
    return {"rows": rows, "conversion_rows": conv_rows, "core_convertible": convertible_all_core, "paths": paths}

