from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from experiments.fgap_stage2.mot_style_metrics import aggregate_metric_rows, evaluate_mot_style


SEQUENCES = ["MOT17-02", "MOT17-05", "MOT17-09", "MOT17-10"]
FRAMES = list(range(1, 51))
STAGE33A_METHOD = "FGAP_adaptive_k_affinity_motion_union"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        return list(csv.DictReader(handle))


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


def metric_row(method: str, sequence: str, metrics: dict[str, float], candidate_reduction: str | float = "") -> dict[str, Any]:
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
        "metric_status": "fresh_recomputed_stage36b_controlled",
    }


def aggregate_method(rows: list[dict[str, Any]], method: str, candidate_reduction: str | float = "") -> dict[str, Any]:
    selected = [r for r in rows if r["method"] == method and r["sequence"] != "OVERALL"]
    agg = aggregate_metric_rows(
        [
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
        ]
    )
    return metric_row(method, "OVERALL", agg, candidate_reduction)


def authoritative_stage33a(stage33a_dir: Path, method: str) -> dict[str, Any]:
    rows = read_csv(stage33a_dir / "stage33a_c_metrics" / "mot17_metric_summary.csv")
    row = next((r for r in rows if r.get("method") == method and r.get("sequence") == "OVERALL"), {})
    return {
        "method": method,
        "sequence": "OVERALL",
        "frames": row.get("frames", ""),
        "MOTA": row.get("MOTA", ""),
        "IDF1": row.get("IDF1", ""),
        "FP": row.get("FP", ""),
        "FN": row.get("FN", ""),
        "IDs": row.get("IDs", ""),
        "Precision": row.get("Precision", ""),
        "Recall": row.get("Recall", ""),
        "candidate_reduction": row.get("candidate_reduction", ""),
        "metric_status": "authoritative_stage33a_controlled_metric",
    }


def recompute_metrics(repo_root: Path, stage33a_dir: Path, output_dir: Path, candidate_reduction: Any) -> dict[str, Any]:
    stage = ensure_dir(output_dir / "stage36b_e_metric_recompute")
    gt_root = repo_root / "outputs" / "fgap_stage2h_motion_switch_control" / "gt"
    assoc_root = output_dir / "stage36b_d_retained_associations" / "retained_association_outputs"
    methods = {
        "MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B": assoc_root / "full_fidelity" / "tracking_outputs",
        "confidence_top_p_same_retained": assoc_root / "confidence_top_p" / "tracking_outputs",
        "random_same_retained": assoc_root / "random_same_retained" / "tracking_outputs",
    }
    seq_rows = []
    blockers = []
    for method, result_root in methods.items():
        for seq in SEQUENCES:
            gt = gt_root / seq / "gt" / "gt.txt"
            result = result_root / f"{seq}.txt"
            if not gt.exists() or not result.exists():
                blockers.append(f"MISSING_METRIC_INPUT:{method}:{seq}")
                continue
            metrics = evaluate_mot_style(str(gt), str(result), frames=FRAMES)
            seq_rows.append(metric_row(method, seq, metrics, candidate_reduction if method.startswith("MOT17_FULL") else "same_retained"))
    summary = [
        authoritative_stage33a(stage33a_dir, "baseline_full_gm_adapter"),
        authoritative_stage33a(stage33a_dir, STAGE33A_METHOD),
    ]
    for method in methods:
        if any(r["method"] == method for r in seq_rows):
            summary.append(aggregate_method(seq_rows, method, candidate_reduction if method.startswith("MOT17_FULL") else "same_retained"))
    missing = [
        {"metric": "HOTA", "reason": "TOOL_UNAVAILABLE"},
        {"metric": "DetA", "reason": "TOOL_UNAVAILABLE"},
        {"metric": "AssA", "reason": "TOOL_UNAVAILABLE"},
        {"metric": "LocA", "reason": "TOOL_UNAVAILABLE"},
        {"metric": "MT", "reason": "NOT_EMITTED_BY_CONTROLLED_EVAL"},
        {"metric": "ML", "reason": "NOT_EMITTED_BY_CONTROLLED_EVAL"},
    ]
    fields = ["method", "sequence", "frames", "MOTA", "IDF1", "FP", "FN", "IDs", "Precision", "Recall", "candidate_reduction", "metric_status"]
    write_csv(stage / "mot17_full_fidelity_summary.csv", summary, fields)
    write_csv(stage / "mot17_full_fidelity_sequence_metrics.csv", seq_rows, fields)
    write_csv(stage / "same_retained_baselines.csv", [r for r in summary if "same_retained" in r["method"]], fields)
    write_csv(stage / "missing_mot_metrics.csv", missing, ["metric", "reason"])
    report = ["# Stage 36B MOT17 Metric Recompute", "", f"- Blockers: `{'; '.join(blockers) if blockers else 'none'}`", "", "| method | MOTA | IDF1 | FP | FN | IDs | Precision | Recall | Cand. Red. |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in summary:
        report.append(f"| {r['method']} | {r.get('MOTA','')} | {r.get('IDF1','')} | {r.get('FP','')} | {r.get('FN','')} | {r.get('IDs','')} | {r.get('Precision','')} | {r.get('Recall','')} | {r.get('candidate_reduction','')} |")
    (stage / "metric_recompute_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    full = next((r for r in summary if r["method"] == "MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B"), {})
    return {"metric_blockers": blockers, "summary_rows": summary, "sequence_rows": seq_rows, "full_metrics": full, "baseline_metrics": summary[0], "stage33a_metrics": summary[1], "missing_metrics": missing}

