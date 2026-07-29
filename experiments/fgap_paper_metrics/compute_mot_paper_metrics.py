import csv
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np


MOT_COLUMNS = [
    "setting",
    "method",
    "sequence",
    "frames",
    "MOTA",
    "IDF1",
    "HOTA",
    "FP",
    "FN",
    "IDs",
    "MT",
    "ML",
    "Frag",
    "Precision",
    "Recall",
    "candidate_reduction",
    "component_cost_reduction",
    "repair_rate",
    "invariant_pass_rate",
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
        writer.writerows(rows)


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


def fmt(value: object) -> str:
    f = as_float(value)
    return f"{f:.4f}" if np.isfinite(f) else "NA"


def pick_source(outputs_root: str) -> Tuple[str, str, str]:
    candidates = [
        (
            "stage2h_motion_switch_control",
            os.path.join(outputs_root, "fgap_stage2h_motion_switch_control", "strategy_metric_results.csv"),
            os.path.join(outputs_root, "fgap_stage2h_motion_switch_control", "pruning_safety_summary.csv"),
        ),
        (
            "stage3b_all7_summary",
            os.path.join(outputs_root, "fgap_stage3b_all7_summary", "all7_metric_results.csv"),
            os.path.join(outputs_root, "fgap_stage3b_all7_summary", "all7_pruning_summary.csv"),
        ),
        (
            "stage2f_metric_eval_larger",
            os.path.join(outputs_root, "fgap_stage2f_metric_eval_larger", "metric_results.csv"),
            os.path.join(outputs_root, "fgap_stage2f_metric_eval_larger", "pruning_tracking_summary.csv"),
        ),
    ]
    for setting, metric_path, pruning_path in candidates:
        if os.path.exists(metric_path):
            return setting, metric_path, pruning_path
    return candidates[0]


def normalize_method(raw: str) -> str:
    if raw == "adaptive_k_affinity_motion_union":
        return "FGAP_adaptive_k_affinity_motion_union"
    if raw == "baseline_full_gm_adapter":
        return "baseline_full_gm_adapter"
    return raw


def make_pruning_index(rows: Sequence[Dict[str, str]]) -> Dict[Tuple[str, str], Dict[str, str]]:
    out = {}
    for row in rows:
        method = row.get("strategy") or row.get("method") or "adaptive_k_affinity_motion_union"
        sequence = row.get("sequence", "")
        out[(method, sequence)] = row
    return out


def pruning_value(row: Dict[str, str], *names: str) -> str:
    for name in names:
        if name in row and row[name] not in ("", None):
            return row[name]
    return "NA"


def compute_mot_paper_metrics(outputs_root: str, output_dir: str) -> List[Dict[str, object]]:
    setting, metric_path, pruning_path = pick_source(outputs_root)
    metric_rows = read_csv(metric_path)
    pruning_index = make_pruning_index(read_csv(pruning_path))
    wanted = {"baseline_full_gm_adapter", "adaptive_k_affinity_motion_union"}
    rows: List[Dict[str, object]] = []
    for row in metric_rows:
        raw_method = row.get("strategy") or row.get("method") or ""
        if raw_method not in wanted:
            continue
        sequence = row.get("sequence", "")
        prune = pruning_index.get((raw_method, sequence), {})
        if raw_method == "baseline_full_gm_adapter":
            prune = pruning_index.get((raw_method, sequence), prune)
        notes = [
            "controlled internal MOT-style evaluation, not official MOTChallenge result",
            "HOTA unavailable in current controlled evaluator; motmetrics-style result only",
            "MT/ML unavailable because controlled evaluator did not emit mostly-tracked/lost trajectory counts",
        ]
        out = {
            "setting": setting,
            "method": normalize_method(raw_method),
            "sequence": sequence,
            "frames": row.get("frames_evaluated") or row.get("frames_processed") or "NA",
            "MOTA": row.get("MOTA", "NA"),
            "IDF1": row.get("IDF1", "NA"),
            "HOTA": "NA",
            "FP": row.get("FP", "NA"),
            "FN": row.get("misses", row.get("FN", "NA")),
            "IDs": row.get("switches", row.get("IDs", "NA")),
            "MT": "NA",
            "ML": "NA",
            "Frag": row.get("fragmentations", row.get("Frag", "NA")),
            "Precision": row.get("precision", row.get("Precision", "NA")),
            "Recall": row.get("recall", row.get("Recall", "NA")),
            "candidate_reduction": pruning_value(prune, "candidate_reduction_ratio", "candidate_reduction", "mean_candidate_reduction_ratio"),
            "component_cost_reduction": pruning_value(prune, "component_cost_reduction_ratio", "component_cost_reduction", "mean_component_cost_reduction_ratio"),
            "repair_rate": pruning_value(prune, "repair_frame_rate", "repair_rate"),
            "invariant_pass_rate": pruning_value(prune, "invariant_pass_rate"),
            "metric_status": "partial_paper_aligned",
            "metric_notes": "; ".join(notes),
        }
        rows.append(out)
    out_path = os.path.join(output_dir, "mot_paper_metrics.csv")
    write_csv(out_path, MOT_COLUMNS, rows)
    write_report(os.path.join(output_dir, "mot_paper_metrics_report.md"), setting, metric_path, pruning_path, rows)
    return rows


def write_report(path: str, setting: str, metric_path: str, pruning_path: str, rows: Sequence[Dict[str, object]]) -> None:
    by_seq: Dict[str, Dict[str, Dict[str, object]]] = {}
    for row in rows:
        by_seq.setdefault(str(row["sequence"]), {})[str(row["method"])] = row
    deltas = []
    for sequence, methods in sorted(by_seq.items()):
        base = methods.get("baseline_full_gm_adapter")
        fgap = methods.get("FGAP_adaptive_k_affinity_motion_union")
        if base and fgap:
            deltas.append(
                f"- {sequence}: delta MOTA {fmt(as_float(fgap['MOTA']) - as_float(base['MOTA']))}, "
                f"delta IDF1 {fmt(as_float(fgap['IDF1']) - as_float(base['IDF1']))}, "
                f"delta IDs {fmt(as_float(fgap['IDs']) - as_float(base['IDs']))}"
            )
    lines = [
        "# MOT Paper-Metric Alignment",
        "",
        "This is a controlled internal MOT-style evaluation, not an official MOTChallenge result.",
        "",
        f"- Result setting used: `{setting}`",
        f"- Metric source: `{metric_path}`",
        f"- Pruning source: `{pruning_path}`",
        "- Computed/collected: MOTA, IDF1, FP, FN/misses, IDs, fragments, precision, recall, candidate reduction, component cost reduction, repair rate, invariant pass rate.",
        "- NA: HOTA, MT, ML.",
        "- HOTA reason: HOTA unavailable in current controlled evaluator; motmetrics-style result only.",
        "- MT/ML reason: controlled evaluator did not emit mostly-tracked/lost trajectory counts.",
        "",
        "## Baseline vs FGAP Deltas",
        "",
    ]
    lines.extend(deltas or ["- No paired baseline/FGAP rows found."])
    lines.extend(
        [
            "",
            "## Caveat",
            "",
            "- controlled internal MOT-style evaluation, not official MOTChallenge result.",
        ]
    )
    write_text(path, "\n".join(lines))
