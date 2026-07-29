import csv
import os
from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np


THREED_COLUMNS = [
    "setting",
    "method",
    "num_pairs",
    "max_points",
    "k",
    "probe_budget_nodes",
    "RR",
    "RRE",
    "RTE",
    "IR",
    "FMR",
    "candidate_reduction",
    "correspondence_retention",
    "match_accuracy",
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


def mean(values: Sequence[object]) -> float:
    clean = [as_float(v) for v in values]
    clean = [v for v in clean if np.isfinite(v)]
    return float(np.mean(clean)) if clean else float("nan")


def fmt(value: object) -> str:
    f = as_float(value)
    return f"{f:.4f}" if np.isfinite(f) else "NA"


def compute_3dmatch_paper_metrics(outputs_root: str, output_dir: str) -> List[Dict[str, object]]:
    root = os.path.join(outputs_root, "fgap_stage6_3dmatch_all")
    matching_path = os.path.join(root, "stage6c_matching", "3dmatch_mini_results.csv")
    registration_path = os.path.join(root, "stage6e_registration", "registration_mini_results.csv")
    pair_path = os.path.join(root, "stage6b_pairs", "point_pair_cases.csv")
    matching = read_csv(matching_path)
    registration = read_csv(registration_path)
    pairs = read_csv(pair_path)
    match_groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in matching:
        if row.get("k") in ("0", "2"):
            match_groups[row.get("method", "")].append(row)
    reg_groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in registration:
        reg_groups[row.get("method", "")].append(row)
    methods = ["full_matching", "random_topk", "affinity_topk", "sensitivity_topk"]
    rows: List[Dict[str, object]] = []
    for method in methods:
        mg = match_groups.get(method, [])
        rg = reg_groups.get(method, [])
        notes = ["controlled 3DMatch-mini, not full benchmark"]
        if not rg:
            notes.append("RRE/RTE/RR unavailable for this method because registration-style Stage 6E did not evaluate it")
        if not mg:
            notes.append("matching metrics unavailable because Stage 6C rows were not found")
        if mg:
            k = mg[0].get("k", "NA")
            probe = mg[0].get("probe_budget_nodes", "NA")
            candidate_reduction = mean([row.get("candidate_reduction") for row in mg])
            retention = mean([row.get("correspondence_retention") for row in mg])
            accuracy = mean([row.get("match_accuracy") for row in mg])
            ir_matching = mean([row.get("inlier_ratio") for row in mg])
        else:
            k = "NA"
            probe = "NA"
            candidate_reduction = float("nan")
            retention = float("nan")
            accuracy = float("nan")
            ir_matching = float("nan")
        rr = mean([1.0 if str(row.get("registration_recall")).lower() == "true" else 0.0 for row in rg]) if rg else float("nan")
        rre = mean([row.get("rotation_error_deg") for row in rg])
        rte = mean([row.get("translation_error_m") for row in rg])
        ir = mean([row.get("inlier_ratio") for row in rg]) if rg else ir_matching
        # FMR is approximated as the fraction of pairs with positive inlier ratio under this controlled mini evaluator.
        if mg:
            fmr = mean([1.0 if as_float(row.get("inlier_ratio")) > 0.0 else 0.0 for row in mg])
            notes.append("FMR uses controlled proxy: fraction of evaluated pairs with positive inlier ratio; official 3DMatch FMR protocol was not run")
        else:
            fmr = float("nan")
            notes.append("FMR unavailable because Stage 6C inlier rows were not found")
        rows.append(
            {
                "setting": "stage6_controlled_3dmatch_mini",
                "method": method,
                "num_pairs": len(set(row.get("pair_id") for row in (mg or rg))) if (mg or rg) else len(pairs) or "NA",
                "max_points": 256,
                "k": k,
                "probe_budget_nodes": probe,
                "RR": rr,
                "RRE": rre,
                "RTE": rte,
                "IR": ir,
                "FMR": fmr,
                "candidate_reduction": candidate_reduction,
                "correspondence_retention": retention,
                "match_accuracy": accuracy,
                "metric_status": "partial_paper_aligned",
                "metric_notes": "; ".join(notes),
            }
        )
    write_csv(os.path.join(output_dir, "threedmatch_paper_metrics.csv"), THREED_COLUMNS, rows)
    write_report(os.path.join(output_dir, "threedmatch_paper_metrics_report.md"), matching_path, registration_path, rows)
    return rows


def write_report(path: str, matching_path: str, registration_path: str, rows: Sequence[Dict[str, object]]) -> None:
    lines = [
        "# 3DMatch Paper-Metric Alignment",
        "",
        "This is a controlled 3DMatch-mini evaluation, not a full 3DMatch benchmark.",
        "",
        f"- Matching source: `{matching_path}`",
        f"- Registration source: `{registration_path}`",
        "- Collected/computed: RR, RRE, RTE, IR, FMR proxy, candidate reduction, correspondence retention, match accuracy.",
        "- FMR note: uses a controlled proxy because the official 3DMatch FMR protocol was not run.",
        "",
        "| method | RR | RRE | RTE | IR | FMR | reduction | retention | accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {fmt(row['RR'])} | {fmt(row['RRE'])} | {fmt(row['RTE'])} | "
            f"{fmt(row['IR'])} | {fmt(row['FMR'])} | {fmt(row['candidate_reduction'])} | "
            f"{fmt(row['correspondence_retention'])} | {fmt(row['match_accuracy'])} |"
        )
    lines.extend(["", "## Caveat", "", "- controlled 3DMatch-mini, not full benchmark."])
    write_text(path, "\n".join(lines))
