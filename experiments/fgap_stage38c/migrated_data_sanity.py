from __future__ import annotations

import csv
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


def run_data_sanity(mot_root: Path, npy_root: Path, stage33a_dir: Path, stage34a_dir: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sequence_rows: List[Dict[str, object]] = []
    for seq in SEQUENCES:
        seq_root = resolve_sequence_root(mot_root, seq)
        checks = {
            "sequence_root": seq_root,
            "img1": seq_root / "img1",
            "det": seq_root / "det",
            "gt": seq_root / "gt",
        }
        for name, path in checks.items():
            sequence_rows.append({"sequence": seq, "component": name, "path": str(path), "exists": path.exists()})
    artifact_checks = {
        "npytrain_gt": npy_root,
        "stage33a_metrics": stage33a_dir / "stage33a_c_metrics" / "mot17_metric_summary.csv",
        "stage34a_llm_labels": stage34a_dir / "stage34a_c_llm_teacher" / "mot17_llm_parsed.jsonl",
        "stage34a_student_model": stage34a_dir / "stage34a_d_student" / "student_model.pkl",
        "stage34a_node_forgetting": stage34a_dir / "stage34a_e_forgetting" / "node_forgetting_audit.csv",
        "stage34a_edge_forgetting": stage34a_dir / "stage34a_e_forgetting" / "edge_forgetting_audit.csv",
        "stage34a_sensitivity": stage34a_dir / "stage34a_f_sensitivity" / "node_sensitivity.csv",
        "stage34a_partition": stage34a_dir / "stage34a_g_partition" / "selected_config.json",
    }
    sanity_rows = [{"component": name, "path": str(path), "exists": path.exists()} for name, path in artifact_checks.items()]
    write_csv(output_dir / "selected_sequence_file_check.csv", sequence_rows)
    write_csv(output_dir / "migrated_data_sanity.csv", sanity_rows)
    missing = [f"{r['sequence']}:{r['component']}" for r in sequence_rows if not r["exists"]]
    missing += [str(r["component"]) for r in sanity_rows if not r["exists"]]
    passed = not missing
    report = [
        "# Stage 38C Migrated Data Sanity",
        "",
        f"- Data sanity passed: `{passed}`",
        f"- Missing items: `{'; '.join(missing) if missing else 'none'}`",
        "- API key was not read or printed by this check.",
    ]
    (output_dir / "data_sanity_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"passed": passed, "missing": missing}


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
