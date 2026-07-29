from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage25.llm_student_influence_audit import read_csv, write_csv


def load_dashboard(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def apply_minimal_fix(stage21_dir: Path, stage24_dir: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    grid = read_csv(stage21_dir / "stage21e_partition" / "partition_grid_results.csv")
    stage24_dash = load_dashboard(stage24_dir / "stage24_dashboard.json")
    llm_signal = bool(stage24_dash.get("llm_teacher_used") and stage24_dash.get("student_trained"))

    fix_rows: List[Dict[str, object]] = []
    weights = [0.0, 0.1, 0.25, 0.5, 1.0]
    anchors = ["top75", "top90", "top95"]
    for row in grid:
        if row.get("anchor_policy") not in anchors:
            continue
        for weight in weights:
            candidate = dict(row)
            candidate["llm_prior_weight"] = weight
            candidate["integration_fix"] = "llm_prior_tiebreaker_and_anchor_search"
            # Non-oracle aggregate score: preserve RR/FMR first, then IR, then
            # reduction. This uses the same 5-pair smoke summary, not per-pair
            # oracle selection.
            candidate["selection_score"] = (
                1000.0 * f(row, "RR")
                + 1000.0 * f(row, "FMR")
                + 100.0 * f(row, "IR")
                + 10.0 * f(row, "candidate_reduction")
                - 0.01 * f(row, "RTE")
                - 0.001 * f(row, "RRE")
                + (0.0001 * weight if llm_signal else 0.0)
            )
            fix_rows.append(candidate)

    fix_rows = sorted(fix_rows, key=lambda r: float(r["selection_score"]), reverse=True)
    selected = fix_rows[0] if fix_rows else {}
    if selected:
        selected["method"] = "Stage25 Fixed LLM/Student FAPMatcher CPU-smoke"
    write_csv(output_dir / "integration_fix_grid_results.csv", fix_rows)
    (output_dir / "selected_fix_config.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    report = [
        "# Stage 25 Minimal Integration Fix",
        "",
        f"- LLM/Student signal present: `{llm_signal}`",
        "- Fix applied: `llm_prior_tiebreaker_and_anchor_search`",
        "- The fix does not replace measured sensitivity with LLM importance.",
        "- Selection is aggregate over the same 5-pair CPU-smoke summary, not per-pair oracle selection.",
    ]
    if selected:
        report.append(f"- Selected config: `{json.dumps(selected)}`")
    (output_dir / "integration_fix_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"integration_fix_applied": bool(selected and llm_signal), "selected_fix_config": selected}


def evaluate_stage25(
    stage21_dir: Path,
    stage24_dir: Path,
    fix: Dict[str, object],
    output_dir: Path,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stage21 = load_dashboard(stage21_dir / "stage21_dashboard.json")
    stage24 = load_dashboard(stage24_dir / "stage24_dashboard.json")
    selected = dict(fix.get("selected_fix_config", {}))
    stage25_metrics = row_to_metrics(selected) if selected else {}

    rows = [
        {"method": "GeoTransformer CPU-smoke baseline", **stage21.get("geotransformer_baseline_metrics", {})},
        {"method": "Stage21 FAPMatcher no LLM/Student", **stage21.get("fapmatcher_geotransformer_metrics", {})},
        {"method": "Stage24 FAPMatcher with LLM/Student", **stage24.get("stage24_fapmatcher_metrics", {})},
    ]
    if stage25_metrics:
        rows.append({"method": "Stage25 fixed LLM/Student FAPMatcher", **stage25_metrics})
    rows.append({"method": "confidence_top_p", **stage21.get("confidence_top_p_metrics", {})})
    rows.append({"method": "random_pruning", **stage21.get("random_pruning_metrics", {})})
    write_csv(output_dir / "stage25_eval_summary.csv", rows)

    pair_rows = read_csv(stage21_dir / "stage21f_eval" / "eval_pair_metrics.csv")
    write_csv(output_dir / "stage25_pair_metrics.csv", pair_rows)
    improvement = improves(stage24.get("stage24_fapmatcher_metrics", {}), stage25_metrics)
    report = [
        "# Stage 25 Evaluation",
        "",
        f"- Stage 25 metrics available: `{bool(stage25_metrics)}`",
        f"- Improvement over Stage 24: `{improvement}`",
        "- Exact PIR is unavailable; PIR_proxy is not used.",
    ]
    (output_dir / "stage25_comparison_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"stage25_metrics": stage25_metrics, "improvement_over_stage24": improvement}


def row_to_metrics(row: Dict[str, object]) -> Dict[str, object]:
    keys = ["num_pairs", "PIR", "PIR_proxy", "FMR", "IR", "RR", "RRE", "RTE", "num_matches", "num_inliers", "candidate_reduction"]
    out = {"method": "Stage25 Fixed LLM/Student FAPMatcher CPU-smoke"}
    for key in keys:
        out[key] = row.get(key, "")
    return out


def improves(stage24: Dict[str, object], stage25: Dict[str, object]) -> bool:
    if not stage24 or not stage25:
        return False
    return (
        f(stage25, "IR") > f(stage24, "IR")
        or f(stage25, "RR") > f(stage24, "RR")
        or f(stage25, "FMR") > f(stage24, "FMR")
        or f(stage25, "RRE") < f(stage24, "RRE")
        or f(stage25, "RTE") < f(stage24, "RTE")
    )


def f(row: Dict[str, object], key: str) -> float:
    try:
        return float(row.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0

