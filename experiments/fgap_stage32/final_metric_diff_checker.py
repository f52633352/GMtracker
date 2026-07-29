from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or ["status"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def compare_3dmatch(stage30_ledger: Path, rerun_summary: Path, output_dir: Path, tol: float = 1e-6) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    ledger = read_csv(stage30_ledger)
    rerun = read_csv(rerun_summary)
    methods = {
        "GeoTransformer CPU-smoke baseline": "GeoTransformer CPU-smoke baseline",
        "LOCAL_PROXY_ONLY": "LOCAL_PROXY_ONLY",
        "Locked Stage28 LLM/Student": "LLM_STUDENT_LOCKED_STAGE28",
        "Stage27 fixed LLM/Student diagnostic": "LLM_STUDENT_STAGE27_FIXED_DIAGNOSTIC",
        "confidence top-p": "confidence_top_p",
        "random pruning": "random_pruning",
    }
    metrics = ["FMR", "IR", "RR", "RRE", "RTE", "candidate_reduction"]
    rows = []
    for ledger_method, rerun_method in methods.items():
        lrow = next((r for r in ledger if r.get("task") == "3DMatch" and r.get("method") == ledger_method), {})
        rrow = next((r for r in rerun if r.get("method") == rerun_method), {})
        for metric in metrics:
            source = lrow.get(metric, "")
            value = rrow.get(metric, "")
            diff = abs(to_float(source) - to_float(value)) if source != "" and value != "" else ""
            rows.append(
                {
                    "task": "3DMatch",
                    "method": ledger_method,
                    "metric": metric,
                    "source_value": source,
                    "rerun_value": value,
                    "abs_diff": diff,
                    "rel_diff": (diff / max(abs(to_float(source)), 1e-12)) if diff != "" else "",
                    "status": "PASS" if diff != "" and diff <= tol else "FAIL",
                }
            )
    passed = all(row["status"] == "PASS" for row in rows)
    write_csv(output_dir / "final_metric_diff.csv", rows)
    (output_dir / "final_metric_diff_report.md").write_text(
        f"# Final Metric Diff\n\n- 3DMatch metric diff passed: `{passed}`\n- Tolerance: `{tol}`\n",
        encoding="utf-8",
    )
    return {"passed": passed, "rows": rows}


def to_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0

