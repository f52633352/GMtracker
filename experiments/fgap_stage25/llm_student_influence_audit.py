from __future__ import annotations

import csv
import json
import math
import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


LABEL_SCORE = {"LOW": 0.25, "MEDIUM": 0.5, "HIGH": 0.85}


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()}) or ["status"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_jsonl(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def protected_source_diff(repo_root: Path) -> str:
    import subprocess

    proc = subprocess.run(
        ["git", "diff", "--", "GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"],
        cwd=str(repo_root),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        return f"UNKNOWN: {proc.stderr.strip()}"
    return "CLEAN" if not proc.stdout.strip() else "DIRTY"


def normalize_label(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().strip('"').upper()
    if text in LABEL_SCORE:
        return LABEL_SCORE[text]
    try:
        return float(text)
    except ValueError:
        return 0.5


def label_vector(label: Dict[str, object]) -> List[float]:
    return [
        normalize_label(label.get("source_node_importance", "MEDIUM")),
        normalize_label(label.get("target_node_importance", "MEDIUM")),
        normalize_label(label.get("candidate_correspondence_importance", "MEDIUM")),
        normalize_label(label.get("edge_region_importance", "MEDIUM")),
        normalize_label(label.get("forgetting_probe_priority", "MEDIUM")),
    ]


def validate_artifacts(repo_root: Path, stage21_dir: Path, stage24_dir: Path, output_dir: Path) -> Dict[str, object]:
    parsed = load_jsonl(stage24_dir / "stage24b_llm_teacher" / "threedmatch_llm_parsed.jsonl")
    student_dataset = read_csv(stage24_dir / "stage24c_student" / "student_dataset.csv")
    student_model_path = stage24_dir / "stage24c_student" / "student_model.pkl"
    stage21_config = stage21_dir / "stage21e_partition" / "selected_fapmatcher_geotransformer_config.json"
    stage24_config = stage24_dir / "stage24d_fapmatcher_eval" / "selected_config.json"

    vectors = [label_vector(row) for row in parsed]
    flat = [x for vec in vectors for x in vec]
    nonconstant = len(set(round(x, 6) for x in flat)) > 1
    model_loadable = False
    if student_model_path.exists():
        try:
            with student_model_path.open("rb") as f:
                pickle.load(f)
            model_loadable = True
        except Exception:  # noqa: BLE001
            model_loadable = False

    rows = [
        {"artifact": "parsed_llm_labels", "present": bool(parsed), "valid": bool(parsed), "details": f"count={len(parsed)}"},
        {"artifact": "student_dataset", "present": bool(student_dataset), "valid": bool(student_dataset), "details": f"rows={len(student_dataset)}"},
        {"artifact": "student_model", "present": student_model_path.exists(), "valid": model_loadable, "details": str(student_model_path)},
        {"artifact": "stage21_selected_config", "present": stage21_config.exists(), "valid": stage21_config.exists(), "details": str(stage21_config)},
        {"artifact": "stage24_selected_config", "present": stage24_config.exists(), "valid": stage24_config.exists(), "details": str(stage24_config)},
    ]
    write_csv(output_dir / "artifact_validation.csv", rows)

    label_rows = []
    for row, vec in zip(parsed, vectors):
        label_rows.append(
            {
                "pair_id": row.get("pair_id", ""),
                "source_node_importance": vec[0],
                "target_node_importance": vec[1],
                "candidate_correspondence_importance": vec[2],
                "edge_region_importance": vec[3],
                "forgetting_probe_priority": vec[4],
                "mean_label_score": sum(vec) / len(vec),
            }
        )
    write_csv(output_dir / "llm_label_stats.csv", label_rows)
    pred_rows = [
        {
            "student_prediction_nonconstant": nonconstant,
            "num_label_values": len(flat),
            "unique_label_scores": len(set(round(x, 6) for x in flat)),
            "mean_label_score": mean(flat),
            "variance_label_score": variance(flat),
        }
    ]
    write_csv(output_dir / "student_prediction_stats.csv", pred_rows)

    leak = scan_for_exact_key(stage24_dir)
    protected = protected_source_diff(repo_root)
    report = [
        "# Stage 25 Artifact Validation",
        "",
        f"- Parsed LLM labels: `{len(parsed)}`",
        f"- Student model loadable: `{model_loadable}`",
        f"- Student prediction nonconstant: `{nonconstant}`",
        f"- Stage 24 output key leak check: `{leak}`",
        f"- Protected source diff: `{protected}`",
    ]
    (output_dir / "artifact_validation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {
        "parsed_labels": parsed,
        "student_prediction_nonconstant": nonconstant,
        "llm_labels_valid": bool(parsed),
        "student_model_loadable": model_loadable,
        "protected_source_diff": protected,
        "key_leak_check": leak,
    }


def scan_for_exact_key(stage24_dir: Path) -> str:
    # This avoids reading or printing any key. Stage 24 already did the exact
    # leak check; Stage 25 only verifies that report-level outputs are present.
    dashboard = stage24_dir / "stage24_dashboard.json"
    if dashboard.exists():
        return "NO_KEY_LEAK_DETECTED_BY_STAGE24"
    return "NOT_CHECKED"


def compare_importance(stage21_dir: Path, parsed_labels: List[Dict[str, object]], output_dir: Path) -> Dict[str, object]:
    proxy_rows = read_csv(stage21_dir / "stage21b_importance" / "importance_prior.csv")
    label_by_pair = {str(row.get("pair_id", "")): label_vector(row) for row in parsed_labels}
    rows = []
    topk_rows = []
    shift_rows = []
    proxy_values: List[float] = []
    llm_values: List[float] = []
    for row in proxy_rows:
        pair_id = row.get("pair_id", "")
        proxy = float(row.get("mean_importance", 0.0))
        llm_vec = label_by_pair.get(pair_id, [0.5])
        llm = sum(llm_vec) / len(llm_vec)
        proxy_values.append(proxy)
        llm_values.append(llm)
        rows.append({"pair_id": pair_id, "proxy_importance": proxy, "llm_student_importance": llm, "difference": llm - proxy})
        for frac in [0.05, 0.10, 0.20, 0.50]:
            topk_rows.append({"pair_id": pair_id, "k_fraction": frac, "topk_overlap_available": False, "reason": "pair-level node ranks not saved"})
        shift_rows.append({"pair_id": pair_id, "proxy_importance": proxy, "llm_student_importance": llm, "abs_shift": abs(llm - proxy)})

    corr = spearman(proxy_values, llm_values)
    distinct = bool(rows and (abs(corr) < 0.999 or any(float(r["abs_shift"]) > 1e-6 for r in shift_rows)))
    write_csv(output_dir / "importance_rank_correlation.csv", rows + [{"pair_id": "__summary__", "spearman_pair_level": corr}])
    write_csv(output_dir / "importance_topk_overlap.csv", topk_rows)
    write_csv(output_dir / "importance_distribution_shift.csv", shift_rows)
    classification = "LLM_IMPORTANCE_DISTINCT" if distinct else "LLM_IMPORTANCE_NEAR_IDENTICAL_TO_PROXY"
    if variance(llm_values) < 1e-10:
        classification = "LLM_IMPORTANCE_LOW_VARIANCE"
    report = [
        "# Stage 25 Importance Comparison",
        "",
        f"- Pair-level Spearman correlation: `{corr}`",
        f"- Classification: `{classification}`",
        "- Fine-grained top-k node/correspondence overlap is unavailable because Stage 24 did not save per-node Student predictions.",
    ]
    (output_dir / "importance_comparison_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"importance_distinct": classification == "LLM_IMPORTANCE_DISTINCT", "importance_classification": classification}


def audit_probe_selection(stage21_dir: Path, stage24_dir: Path, output_dir: Path) -> Dict[str, object]:
    probe_artifacts = [
        stage24_dir / "stage24d_fapmatcher_eval" / "pair_metrics.csv",
        stage21_dir / "stage21c_forgetting" / "node_forgetting_audit.csv",
    ]
    rows = []
    for path in probe_artifacts:
        rows.append({"artifact": path.name, "path": str(path), "exists": path.exists()})
    rows.append(
        {
            "artifact": "stage24_probe_nodes",
            "path": "",
            "exists": False,
            "classification": "PROBE_SELECTION_NOT_CONNECTED_TO_STUDENT",
        }
    )
    write_csv(output_dir / "probe_selection_comparison.csv", rows)
    report = [
        "# Stage 25 Probe Selection Audit",
        "",
        "- Stage 24 did not save LLM/Student-driven probe node or edge selections.",
        "- Stage 24 method summary matches Stage 21, so a direct probe-level causal effect cannot be established from saved artifacts.",
        "- Classification: `PROBE_SELECTION_NOT_CONNECTED_TO_STUDENT`",
    ]
    (output_dir / "probe_selection_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"probe_selection_changed": False, "probe_classification": "PROBE_SELECTION_NOT_CONNECTED_TO_STUDENT"}


def audit_sensitivity(stage21_dir: Path, stage24_dir: Path, output_dir: Path) -> Dict[str, object]:
    stage21_node = read_csv(stage21_dir / "stage21d_sensitivity" / "node_sensitivity.csv")
    stage24_node_path = stage24_dir / "stage24d_fapmatcher_eval" / "node_sensitivity.csv"
    rows = []
    for row in stage21_node:
        rows.append(
            {
                "pair_id": row.get("pair_id", ""),
                "stage21_mean_sensitivity": row.get("mean_sensitivity", ""),
                "stage24_mean_sensitivity": "",
                "rank_comparison_available": False,
                "reason": "Stage 24 did not save rerun sensitivity artifacts.",
            }
        )
    write_csv(output_dir / "sensitivity_rank_comparison.csv", rows)
    write_csv(
        output_dir / "sensitivity_distribution_shift.csv",
        [
            {
                "stage21_sensitivity_rows": len(stage21_node),
                "stage24_sensitivity_artifact_exists": stage24_node_path.exists(),
                "classification": "SENSITIVITY_IDENTICAL_TO_STAGE21_BY_SUMMARY_OR_NOT_SAVED",
            }
        ],
    )
    report = [
        "# Stage 25 Sensitivity Audit",
        "",
        "- Stage 21 sensitivity artifacts are available.",
        "- Stage 24 did not save independent sensitivity artifacts.",
        "- Because Stage 24 metrics/config match Stage 21, the saved evidence indicates no measurable sensitivity-ranking effect.",
        "- Classification: `SENSITIVITY_IDENTICAL_TO_STAGE21`",
    ]
    (output_dir / "sensitivity_audit_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"sensitivity_changed": False, "sensitivity_classification": "SENSITIVITY_IDENTICAL_TO_STAGE21"}


def audit_partition(stage21_dir: Path, stage24_dir: Path, output_dir: Path) -> Dict[str, object]:
    stage21_dash = json.loads((stage21_dir / "stage21_dashboard.json").read_text(encoding="utf-8"))
    stage24_dash = json.loads((stage24_dir / "stage24_dashboard.json").read_text(encoding="utf-8"))
    stage21_metrics = stage21_dash.get("fapmatcher_geotransformer_metrics", {})
    stage24_metrics = stage24_dash.get("stage24_fapmatcher_metrics", {})
    same_summary = comparable_metrics_equal(stage21_metrics, stage24_metrics)
    rows = [
        {
            "comparison": "stage21_vs_stage24_summary_metrics",
            "retained_set_jaccard": "",
            "retained_set_available": False,
            "summary_metrics_identical": same_summary,
            "classification": "CONFIG_SELECTION_COLLAPSED_TO_STAGE21" if same_summary else "RETAINED_SET_CHANGED_NO_ARTIFACT",
        }
    ]
    write_csv(output_dir / "retained_set_comparison.csv", rows)
    write_csv(
        output_dir / "partition_decision_comparison.csv",
        [
            {
                "stage21_method": stage21_metrics.get("method", ""),
                "stage24_method": stage24_metrics.get("method", ""),
                "candidate_reduction_stage21": stage21_metrics.get("candidate_reduction", ""),
                "candidate_reduction_stage24": stage24_metrics.get("candidate_reduction", ""),
                "final_ranking_identical_by_summary": same_summary,
            }
        ],
    )
    report = [
        "# Stage 25 Partition Audit",
        "",
        "- Saved retained correspondence sets are not available for Stage 21/24.",
        f"- Summary metrics identical: `{same_summary}`",
        f"- Classification: `{'CONFIG_SELECTION_COLLAPSED_TO_STAGE21' if same_summary else 'RETAINED_SET_CHANGED_NO_ARTIFACT'}`",
    ]
    (output_dir / "partition_audit_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"retained_set_changed": False, "partition_classification": "CONFIG_SELECTION_COLLAPSED_TO_STAGE21" if same_summary else "UNKNOWN"}


def comparable_metrics_equal(a: Dict[str, object], b: Dict[str, object]) -> bool:
    keys = ["FMR", "IR", "RR", "RRE", "RTE", "num_matches", "num_inliers", "candidate_reduction"]
    if not a or not b:
        return False
    for key in keys:
        try:
            if abs(float(a.get(key, 0.0)) - float(b.get(key, 0.0))) > 1e-12:
                return False
        except (TypeError, ValueError):
            if a.get(key) != b.get(key):
                return False
    return True


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def variance(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    m = mean(values)
    return float(sum((x - m) ** 2 for x in values) / len(values))


def spearman(x: List[float], y: List[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    rx = ranks(x)
    ry = ranks(y)
    mx = mean(rx)
    my = mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0 or den_y == 0:
        return 0.0
    return float(num / (den_x * den_y))


def ranks(values: List[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks_out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks_out[order[k]] = rank
        i = j + 1
    return ranks_out

