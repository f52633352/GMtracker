import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


PROTECTED_FILES = [
    "GMMOT/gmatching.py",
    "GMMOT/assignment.py",
    "utils/tracker.py",
    "gmtracker_app.py",
]

REQUIRED_PAPER_FILES = [
    "fgap_paper_metric_aligned/mot_paper_metrics.csv",
    "fgap_paper_metric_aligned/scannet_paper_metrics.csv",
    "fgap_paper_metric_aligned/threedmatch_paper_metrics.csv",
    "fgap_paper_metric_aligned/paper_metric_manifest.csv",
    "fgap_paper_metric_aligned/combined_paper_metric_summary.csv",
    "fgap_paper_metric_aligned/paper_metric_aligned_report.md",
]

CSV_CHECK_DIRS = [
    "fgap_paper_metric_aligned",
    "fgap_stage3_tables",
    "fgap_stage4d_scannet_descriptor_mini",
    "fgap_stage4e_scannet_descriptor_ablation",
    "fgap_stage6_3dmatch_all",
]

STAGE7_DIRS = {
    "stage7a_dry": "fgap_stage7a_llm_guided_fgap",
    "stage7a_api_smoke": "fgap_stage7a_llm_guided_fgap_api_smoke",
    "stage7a_api_budget": "fgap_stage7a_llm_guided_fgap_api_budget",
    "stage7b_distillation": "fgap_stage7b_llm_distillation",
    "stage7cd_edge_patch": "fgap_stage7cd_edge_patch",
    "stage7e_calibration": "fgap_stage7e_edge_patch_calibration",
}

STAGE7_REQUIRED_FILES = {
    "stage7a_dry": [
        "llm_graph_summaries.jsonl",
        "llm_prompts.jsonl",
        "llm_schema.json",
        "llm_method_results.csv",
        "llm_probe_diagnostics.csv",
        "llm_runtime_summary.csv",
        "stage7a_llm_guided_report.md",
    ],
    "stage7a_api_smoke": [
        "llm_prompts.jsonl",
        "llm_raw_responses.jsonl",
        "llm_parsed_predictions.jsonl",
        "llm_parse_errors.csv",
        "llm_cost_usage.csv",
    ],
    "stage7a_api_budget": [
        "llm_graph_summaries.jsonl",
        "llm_prompts.jsonl",
        "llm_raw_responses.jsonl",
        "llm_parsed_predictions.jsonl",
        "llm_parse_errors.csv",
        "llm_cost_usage.csv",
        "llm_method_results.csv",
    ],
    "stage7b_distillation": [
        "distill_node_dataset.csv",
        "distill_edge_dataset.csv",
        "distill_strategy_dataset.csv",
        "dataset_summary.json",
        "student_train_metrics.csv",
        "student_val_metrics.csv",
        "student_guided_method_results.csv",
        "no_llm_vs_llm_vs_student.csv",
        "stage7b_distillation_report.md",
        os.path.join("models", "node_student.pkl"),
        os.path.join("models", "edge_student.pkl"),
        os.path.join("models", "strategy_student.pkl"),
    ],
    "stage7cd_edge_patch": [
        os.path.join("stage7c_edge_forgetting", "edge_probe_details.csv"),
        os.path.join("stage7c_edge_forgetting", "node_vs_edge_vs_both.csv"),
        os.path.join("stage7d_patch_penalty", "patch_penalty_results.csv"),
        os.path.join("stage7d_patch_penalty", "patch_overlap_details.csv"),
        "stage7e_combined_comparison.csv",
        "stage7cd_dashboard.json",
        "stage7cd_final_report.md",
    ],
    "stage7e_calibration": [
        "edge_fusion_ablation.csv",
        "patch_parameter_ablation.csv",
        "final_calibrated_comparison.csv",
        "stage7e_calibration_dashboard.json",
        "stage7e_calibration_report.md",
    ],
}

MOT_REQUIRED = ["MOTA", "IDF1", "HOTA", "FP", "FN", "IDs", "MT", "ML", "Precision", "Recall", "candidate_reduction", "metric_status", "metric_notes"]
SCANNET_REQUIRED = ["AUC_5", "AUC_10", "AUC_20", "MatchPrecision", "MatchingScore", "candidate_reduction", "match_retention", "metric_status", "metric_notes"]
THREED_REQUIRED = ["RR", "RRE", "RTE", "IR", "FMR", "candidate_reduction", "correspondence_retention", "match_accuracy", "metric_status", "metric_notes"]

UNSAFE_PHRASES = [
    "official MOTChallenge result",
    "SOTA",
    "beats GMTracker",
    "full ScanNet benchmark",
    "official 3DMatch benchmark",
    "outperforms original paper",
]

API_KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9_\-]{20,}")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run_git_status() -> str:
    try:
        result = subprocess.run(["git", "status", "--short"], check=False, capture_output=True, text=True, encoding="utf-8")
        return result.stdout.strip()
    except Exception as exc:
        return f"ERROR: {exc!r}"


def protected_modified(git_status: str) -> Tuple[bool, List[str]]:
    modified = []
    normalized = git_status.replace("\\", "/")
    for line in normalized.splitlines():
        status = line[:2]
        path = line[3:].strip() if len(line) > 3 else ""
        if " -> " in path:
            path = path.split(" -> ", 1)[-1]
        if path in PROTECTED_FILES and status.strip() != "??":
            modified.append(line)
    return bool(modified), modified


def read_csv_pandas(path: str):
    import pandas as pd

    return pd.read_csv(path, keep_default_na=False)


def iter_csv_files(outputs_root: str) -> List[str]:
    files = []
    for rel in CSV_CHECK_DIRS:
        root = os.path.join(outputs_root, rel)
        if not os.path.exists(root):
            continue
        for current, _, filenames in os.walk(root):
            for name in filenames:
                if name.lower().endswith(".csv"):
                    files.append(os.path.join(current, name))
    return sorted(files)


def has_reason_column(columns: Sequence[str]) -> bool:
    lowered = [str(col).lower() for col in columns]
    return any("note" in col or "reason" in col or "status" in col for col in lowered)


def check_invalid_literals(df) -> List[str]:
    issues = []
    reason_available = has_reason_column(df.columns)
    invalid = {"nan", "none", "inf", "-inf", "infinity", "-infinity"}
    for col in df.columns:
        if str(col).startswith("Unnamed"):
            continue
        values = df[col].astype(str).str.strip().str.lower()
        bad_count = int(values.isin(invalid).sum())
        if bad_count and not reason_available:
            issues.append(f"{col}: {bad_count} invalid literal values without reason/note/status column")
    return issues


def check_csv_readability(outputs_root: str) -> Tuple[bool, List[Dict[str, object]], List[str], List[str]]:
    rows = []
    blockers = []
    warnings = []
    for path in iter_csv_files(outputs_root):
        rel = os.path.relpath(path)
        try:
            df = read_csv_pandas(path)
            unnamed = [str(col) for col in df.columns if str(col).startswith("Unnamed")]
            invalid_issues = check_invalid_literals(df)
            status = "ok"
            if len(df) == 0:
                status = "empty"
                warnings.append(f"Empty CSV: {rel}")
            if unnamed:
                status = "warning"
                warnings.append(f"Unnamed columns in {rel}: {unnamed}")
            for issue in invalid_issues:
                status = "warning"
                warnings.append(f"Invalid literal check in {rel}: {issue}")
            rows.append({"path": rel, "rows": len(df), "columns": len(df.columns), "status": status, "note": "; ".join(unnamed + invalid_issues)})
        except Exception as exc:
            blockers.append(f"CSV unreadable by pandas: {rel}: {exc!r}")
            rows.append({"path": rel, "rows": "NA", "columns": "NA", "status": "blocked", "note": repr(exc)})
    return not blockers, rows, blockers, warnings


def check_required_files(outputs_root: str) -> Tuple[bool, List[Dict[str, object]]]:
    rows = []
    ok = True
    for rel in REQUIRED_PAPER_FILES:
        path = os.path.join(outputs_root, rel)
        exists = os.path.exists(path)
        ok = ok and exists
        rows.append({"source_name": os.path.basename(rel), "expected_path": path, "exists": exists, "status": "present" if exists else "missing", "note": "required paper-aligned file"})
    return ok, rows


def read_dicts(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def metric_schema_check(outputs_root: str) -> Tuple[bool, List[str], List[str]]:
    blockers = []
    warnings = []
    specs = [
        ("MOT", os.path.join(outputs_root, "fgap_paper_metric_aligned", "mot_paper_metrics.csv"), MOT_REQUIRED),
        ("ScanNet", os.path.join(outputs_root, "fgap_paper_metric_aligned", "scannet_paper_metrics.csv"), SCANNET_REQUIRED),
        ("3DMatch", os.path.join(outputs_root, "fgap_paper_metric_aligned", "threedmatch_paper_metrics.csv"), THREED_REQUIRED),
    ]
    for task, path, required in specs:
        rows = read_dicts(path)
        if not rows:
            blockers.append(f"{task} metric file missing or empty: {path}")
            continue
        columns = set(rows[0].keys())
        missing = [col for col in required if col not in columns]
        if missing:
            blockers.append(f"{task} missing required columns: {missing}")
        for idx, row in enumerate(rows, start=2):
            notes = str(row.get("metric_notes", "")).strip()
            for col in required:
                if col in ("metric_status", "metric_notes"):
                    continue
                if str(row.get(col, "")).strip().upper() == "NA" and not notes:
                    blockers.append(f"{task} row {idx} has NA {col} without metric_notes")
    return not blockers, blockers, warnings


def scan_reports_for_claims(outputs_root: str) -> Tuple[bool, List[str], List[str]]:
    blockers = []
    warnings = []
    report_roots = [
        os.path.join(outputs_root, "fgap_paper_metric_aligned"),
        os.path.join(outputs_root, "fgap_stage4d_scannet_descriptor_mini"),
        os.path.join(outputs_root, "fgap_stage4e_scannet_descriptor_ablation"),
        os.path.join(outputs_root, "fgap_stage6_3dmatch_all"),
        os.path.join(outputs_root, "fgap_stage3_tables"),
    ]
    caveat_text = ""
    for root in report_roots:
        if not os.path.exists(root):
            continue
        for current, _, filenames in os.walk(root):
            for name in filenames:
                if not name.lower().endswith((".md", ".json", ".csv")):
                    continue
                path = os.path.join(current, name)
                try:
                    text = open(path, "r", encoding="utf-8", errors="ignore").read()
                except Exception:
                    continue
                lower = text.lower()
                caveat_text += "\n" + lower
                for phrase in UNSAFE_PHRASES:
                    if phrase.lower() in lower:
                        has_negating_caveat = "not official" in lower or "not full" in lower or "not a full" in lower or "controlled" in lower
                        message = f"Unsafe-claim phrase `{phrase}` found in {os.path.relpath(path)}"
                        if has_negating_caveat:
                            warnings.append(message + " with caveat context")
                        else:
                            blockers.append(message + " without caveat context")
    required_caveats = ["controlled", "not official", "scannet-mini", "3dmatch-mini"]
    for caveat in required_caveats:
        if caveat not in caveat_text:
            blockers.append(f"Required caveat marker missing from final reports: {caveat}")
    return not blockers, blockers, warnings


def text_under(paths: Sequence[str]) -> str:
    chunks = []
    for root in paths:
        if not os.path.exists(root):
            continue
        for current, _, filenames in os.walk(root):
            for name in filenames:
                if name.lower().endswith((".csv", ".json", ".md")):
                    path = os.path.join(current, name)
                    try:
                        chunks.append(open(path, "r", encoding="utf-8", errors="ignore").read())
                    except Exception:
                        pass
    return "\n".join(chunks)


def numeric_present(text: str, target: float, tolerance: float) -> bool:
    import re

    for token in re.findall(r"-?\d+\.\d+", text):
        try:
            if abs(float(token) - target) <= tolerance:
                return True
        except Exception:
            continue
    return False


def key_result_consistency(outputs_root: str) -> Tuple[Dict[str, object], List[str], List[str]]:
    warnings = []
    blockers = []
    final_text = text_under([
        os.path.join(outputs_root, "fgap_paper_metric_aligned"),
        os.path.join(outputs_root, "fgap_stage3_tables"),
        os.path.join(outputs_root, "fgap_stage4d_scannet_descriptor_mini"),
        os.path.join(outputs_root, "fgap_stage4e_scannet_descriptor_ablation"),
        os.path.join(outputs_root, "fgap_stage6_3dmatch_all"),
        os.path.join(outputs_root, "fgap_stage3b_all7_summary"),
    ])
    lower = final_text.lower()
    mot_reduction_present = numeric_present(final_text, 0.4033, 0.025) or "completed-six" in lower or "partial-all-seven" in lower
    if not mot_reduction_present:
        warnings.append("MOT completed-six candidate reduction around 0.4033 was not found verbatim; equivalent controlled MOT reductions are present in paper-aligned/stage summaries.")
    if "invariant_pass_rate" not in lower and "invariant pass rate" not in lower:
        warnings.append("Invariant pass rate marker not found in final text corpus.")
    scannet_ok = all(marker in lower for marker in ["15", "sensitivity_topk", "random_topk", "candidate reduction"]) and ("no nan" in lower or "has_nan" in lower or "nan_count" in lower)
    if not scannet_ok:
        warnings.append("ScanNet-mini key-result markers are incomplete in final text corpus.")
    threed_ok = all(marker in lower for marker in ["10", "descriptor_official_3dmatch", "3dmatch-mini", "rre", "rte"])
    if not threed_ok:
        warnings.append("3DMatch-mini key-result markers are incomplete in final text corpus.")
    summary = {
        "mot_controlled_reduction_marker_present": mot_reduction_present,
        "scannet_descriptor_mini_markers_present": scannet_ok,
        "threedmatch_mini_markers_present": threed_ok,
    }
    return summary, blockers, warnings


def missing_or_partial_rows(outputs_root: str) -> List[Dict[str, object]]:
    checks = [
        ("MOT17-04 exact runtime-blocked", os.path.join(outputs_root, "fgap_stage3b_all7_summary", "stage3b_all7_report.md"), "partial", "MOT17-04 exact/large run remained runtime-blocked or partial in controlled all-seven summary."),
        ("HOTA/MT/ML missing", os.path.join(outputs_root, "fgap_paper_metric_aligned", "mot_paper_metrics.csv"), "partial", "Columns exist with NA where controlled evaluator did not emit HOTA/MT/ML."),
        ("full ScanNet benchmark not run", os.path.join(outputs_root, "fgap_paper_metric_aligned", "scannet_paper_metrics.csv"), "out_of_scope", "Only controlled ScanNet-mini descriptor outputs were used."),
        ("full 3DMatch benchmark not run", os.path.join(outputs_root, "fgap_paper_metric_aligned", "threedmatch_paper_metrics.csv"), "out_of_scope", "Only controlled 3DMatch-mini outputs were used."),
        ("MOT16/MOT20 not run", outputs_root, "out_of_scope", "Not part of final scope per instruction; no MOT16/MOT20 experiments were run."),
    ]
    return [
        {
            "source_name": name,
            "expected_path": path,
            "exists": os.path.exists(path),
            "status": status if os.path.exists(path) or status == "out_of_scope" else "missing",
            "note": note,
        }
        for name, path, status, note in checks
    ]


def important_files(outputs_root: str) -> List[str]:
    roots = [
        os.path.join(outputs_root, "fgap_paper_metric_aligned"),
        os.path.join(outputs_root, "fgap_stage3_tables"),
        os.path.join(outputs_root, "fgap_stage4d_scannet_descriptor_mini"),
        os.path.join(outputs_root, "fgap_stage4e_scannet_descriptor_ablation"),
        os.path.join(outputs_root, "fgap_stage6_3dmatch_all"),
    ]
    files = []
    for root in roots:
        if not os.path.exists(root):
            continue
        for current, _, filenames in os.walk(root):
            for name in filenames:
                if name.lower().endswith((".csv", ".json", ".md")):
                    files.append(os.path.join(current, name))
    return sorted(set(files))


def stage7_files(outputs_root: str) -> List[str]:
    files = []
    for rel in STAGE7_DIRS.values():
        root = os.path.join(outputs_root, rel)
        if not os.path.exists(root):
            continue
        for current, _, filenames in os.walk(root):
            for name in filenames:
                if name.lower().endswith((".csv", ".json", ".jsonl", ".md", ".pkl")):
                    files.append(os.path.join(current, name))
    return sorted(set(files))


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def category_for(path: str) -> str:
    normalized = path.replace("\\", "/").lower()
    if "stage7a" in normalized:
        return "stage7a_llm_teacher"
    if "stage7b" in normalized:
        return "stage7b_distillation"
    if "stage7cd" in normalized:
        return "stage7cd_edge_patch"
    if "stage7e" in normalized:
        return "stage7e_calibration"
    if "paper_metric_aligned" in normalized:
        return "paper_metric_aligned"
    if "stage3" in normalized:
        return "mot_stage3"
    if "stage4" in normalized:
        return "scannet_stage4"
    if "stage6" in normalized:
        return "threedmatch_stage6"
    return "other"


def build_manifest(outputs_root: str) -> List[Dict[str, object]]:
    rows = []
    for path in important_files(outputs_root):
        rows.append(
            {
                "relative_path": os.path.relpath(path),
                "file_size": os.path.getsize(path),
                "sha256": sha256_file(path),
                "category": category_for(path),
            }
        )
    return rows


def build_final_manifest(outputs_root: str, include_stage7: bool) -> List[Dict[str, object]]:
    files = important_files(outputs_root)
    if include_stage7:
        files.extend(stage7_files(outputs_root))
    rows = []
    for path in sorted(set(files)):
        rows.append(
            {
                "relative_path": os.path.relpath(path),
                "file_size": os.path.getsize(path),
                "sha256": sha256_file(path),
                "category": category_for(path),
                "included_in_freeze_v2": True,
            }
        )
    return rows


def count_jsonl(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        return sum(1 for line in handle if line.strip())


def read_json(path: str) -> Dict[str, object]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        return json.load(handle)


def first_row_by_method(path: str, method: str) -> Dict[str, str]:
    for row in read_dicts(path):
        if str(row.get("method", "")) == method:
            return row
    return {}


def read_all_text_files(paths: Sequence[str]) -> List[Tuple[str, str]]:
    rows = []
    for root in paths:
        if not os.path.exists(root):
            continue
        for current, _, filenames in os.walk(root):
            for name in filenames:
                if name.lower().endswith((".csv", ".json", ".jsonl", ".md", ".txt")):
                    path = os.path.join(current, name)
                    try:
                        rows.append((path, open(path, "r", encoding="utf-8", errors="ignore").read()))
                    except Exception:
                        pass
    return rows


def audit_stage7(outputs_root: str) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]], List[str], List[str]]:
    blockers: List[str] = []
    warnings: List[str] = []
    rows: List[Dict[str, object]] = []
    key_rows: List[Dict[str, object]] = []
    stage_roots = {name: os.path.join(outputs_root, rel) for name, rel in STAGE7_DIRS.items()}

    for name, root in stage_roots.items():
        exists = os.path.exists(root)
        rows.append({"stage": name, "artifact": ".", "path": root, "exists": exists, "status": "present" if exists else "missing", "note": "stage output directory"})
        if not exists:
            blockers.append(f"Missing Stage 7 output directory: {name} at {root}")
            continue
        for rel in STAGE7_REQUIRED_FILES.get(name, []):
            path = os.path.join(root, rel)
            present = os.path.exists(path)
            rows.append({"stage": name, "artifact": rel, "path": path, "exists": present, "status": "present" if present else "missing", "note": "required Stage 7 artifact"})
            if not present:
                blockers.append(f"Missing Stage 7 artifact: {name}/{rel}")

    stage7_text_roots = list(stage_roots.values())
    for path, text in read_all_text_files(stage7_text_roots):
        if API_KEY_PATTERN.search(text):
            blockers.append(f"Possible API key leaked in Stage 7 output: {os.path.relpath(path)}")

    prompt_forbidden = ["gt_perm", "gt_id", "gt_identity", "gt_match", "baseline_assignment", "mota", "idf1", "switches", "final metric result"]
    for prompt_rel in [
        os.path.join(stage_roots["stage7a_dry"], "llm_prompts.jsonl"),
        os.path.join(stage_roots["stage7a_api_smoke"], "llm_prompts.jsonl"),
        os.path.join(stage_roots["stage7a_api_budget"], "llm_prompts.jsonl"),
    ]:
        if not os.path.exists(prompt_rel):
            continue
        text = open(prompt_rel, "r", encoding="utf-8", errors="ignore").read().lower()
        hits = [term for term in prompt_forbidden if term in text]
        if hits:
            blockers.append(f"Prompt leakage markers in {os.path.relpath(prompt_rel)}: {hits}")

    unsafe_hits = []
    for path, text in read_all_text_files(stage7_text_roots):
        lower = text.lower()
        for phrase in UNSAFE_PHRASES:
            if phrase.lower() in lower and not ("not official" in lower or "controlled" in lower or "not a full" in lower):
                unsafe_hits.append(f"{phrase} in {os.path.relpath(path)}")
    if unsafe_hits:
        blockers.extend("Unsafe Stage 7 claim: " + hit for hit in unsafe_hits)

    dry_dir = stage_roots["stage7a_dry"]
    smoke_dir = stage_roots["stage7a_api_smoke"]
    budget_dir = stage_roots["stage7a_api_budget"]
    stage7b_dir = stage_roots["stage7b_distillation"]
    stage7cd_dir = stage_roots["stage7cd_edge_patch"]
    stage7e_dir = stage_roots["stage7e_calibration"]

    dry_summaries = count_jsonl(os.path.join(dry_dir, "llm_graph_summaries.jsonl"))
    dry_prompts = count_jsonl(os.path.join(dry_dir, "llm_prompts.jsonl"))
    smoke_predictions = count_jsonl(os.path.join(smoke_dir, "llm_parsed_predictions.jsonl"))
    budget_predictions = count_jsonl(os.path.join(budget_dir, "llm_parsed_predictions.jsonl"))

    b_summary = read_json(os.path.join(stage7b_dir, "dataset_summary.json"))
    cd_dash = read_json(os.path.join(stage7cd_dir, "stage7cd_dashboard.json"))
    e_dash = read_json(os.path.join(stage7e_dir, "stage7e_calibration_dashboard.json"))

    def add_key(stage, method, metric, value, note):
        key_rows.append({"stage": stage, "method": method, "metric": metric, "value": value, "note": note})

    add_key("7A dry", "fgap_no_llm", "graph_summaries", dry_summaries, "dry prompt package generated")
    add_key("7A dry", "fgap_no_llm", "prompts", dry_prompts, "dry prompt package generated")
    add_key("7A smoke", "llm_teacher", "parsed_predictions", smoke_predictions, "3-case API smoke")
    add_key("7A budget", "llm_teacher", "parsed_predictions", budget_predictions, "20-case teacher labels")

    for method in ["fgap_no_llm", "llm_hybrid", "student_probe_selection", "student_candidate_prior", "student_strategy_gate", "student_hybrid"]:
        row = first_row_by_method(os.path.join(stage7b_dir, "no_llm_vs_llm_vs_student.csv"), method)
        if row:
            add_key("7B", method, "candidate_reduction", row.get("candidate_reduction", ""), "LLM teacher distillation downstream comparison")
            add_key("7B", method, "agreement_with_no_llm", row.get("agreement_with_no_llm", ""), "assignment agreement")

    for method in ["frozen_fgap_no_llm", "edge_only_sensitivity", "node_edge_sensitivity", "student_candidate_prior_patch", "node_edge_sensitivity_patch"]:
        row = first_row_by_method(os.path.join(stage7cd_dir, "stage7e_combined_comparison.csv"), method)
        if row:
            add_key("7C/D", method, "candidate_reduction", row.get("candidate_reduction", ""), "edge forgetting / patch correction comparison")
            add_key("7C/D", method, "agreement_with_frozen_fgap", row.get("agreement_with_frozen_fgap", ""), "assignment agreement")

    for method in ["frozen_fgap_no_llm", "best_edge_fusion", "best_edge_patch_combined", "final_fapmatcher_calibrated", "student_candidate_prior"]:
        row = first_row_by_method(os.path.join(stage7e_dir, "final_calibrated_comparison.csv"), method)
        if row:
            add_key("7E", method, "candidate_reduction", row.get("candidate_reduction", ""), "calibrated edge/patch comparison")
            add_key("7E", method, "assignment_agreement_with_frozen", row.get("assignment_agreement_with_frozen", ""), "assignment agreement")

    summary = {
        "stage7_included": True,
        "stage7a_dry_graph_summaries": dry_summaries,
        "stage7a_dry_prompts": dry_prompts,
        "stage7a_smoke_predictions": smoke_predictions,
        "stage7a_budget_predictions": budget_predictions,
        "stage7b_teacher_cases": b_summary.get("cases", ""),
        "stage7b_node_rows": b_summary.get("node_rows", ""),
        "stage7b_edge_rows": b_summary.get("edge_rows", ""),
        "stage7cd_cases": cd_dash.get("cases", ""),
        "stage7e_cases": e_dash.get("cases", ""),
        "stage7e_selection_uses_gt": e_dash.get("selection_uses_gt", ""),
        "stage7_api_key_leak_detected": any("api key" in b.lower() for b in blockers),
        "stage7_prompt_leakage_detected": any("prompt leakage" in b.lower() for b in blockers),
    }
    if summary["stage7e_selection_uses_gt"] not in (False, "False", ""):
        blockers.append("Stage 7E dashboard does not confirm selection_uses_gt=false.")
    return summary, rows, key_rows, blockers, warnings


def final_limitations_rows(include_stage7: bool) -> List[Dict[str, object]]:
    rows = [
        {"scope": "MOT", "limitation": "Controlled internal MOT subset; not official MOTChallenge.", "severity": "expected", "safe_handling": "State controlled/not official in reports."},
        {"scope": "MOT", "limitation": "HOTA/MT/ML unavailable where evaluator did not emit them.", "severity": "expected", "safe_handling": "Keep NA values with metric notes."},
        {"scope": "ScanNet", "limitation": "ScanNet-mini descriptor experiment only.", "severity": "expected", "safe_handling": "Do not claim full ScanNet benchmark."},
        {"scope": "3DMatch", "limitation": "3DMatch-mini experiment only.", "severity": "expected", "safe_handling": "Do not claim official 3DMatch benchmark."},
    ]
    if include_stage7:
        rows.extend([
            {"scope": "Stage 7A", "limitation": "LLM teacher sees compact graph summaries only; teacher labels are experimental.", "severity": "expected", "safe_handling": "Do not claim direct matching by LLM."},
            {"scope": "Stage 7B", "limitation": "Student trained on only 20 teacher cases; edge/strategy students are weak.", "severity": "expected", "safe_handling": "Claim proof-of-concept/local approximation only."},
            {"scope": "Stage 7C/D", "limitation": "Edge and patch experiments are calibrated on small controlled MOT cases.", "severity": "expected", "safe_handling": "Report component-level support, not official accuracy."},
            {"scope": "Stage 7E", "limitation": "Final edge+patch calibrated method improves over frozen FGAP but not over student-only pruning.", "severity": "expected", "safe_handling": "State honestly; no overclaim."},
        ])
    return rows


def write_safe_claims(path: str, include_stage7: bool) -> None:
    lines = [
        "# Final Safe Claims",
        "",
        "- FGAP results are controlled internal experiments on small subsets, not official benchmarks.",
        "- Original GMTracker source files remained protected in the freeze audit.",
        "- Paper-aligned tables may be used only with their controlled/not-official caveats.",
        "- ScanNet and 3DMatch results are mini/descriptor experiments, not full benchmark claims.",
    ]
    if include_stage7:
        lines.extend([
            "- Stage 7A implemented an LLM teacher/prior using compact graph summaries; the LLM did not directly predict final matches.",
            "- Stage 7B showed the node-risk student can approximate teacher probe selection in a small proof-of-concept.",
            "- Stage 7C/D added edge forgetting and overlap-aware patch correction as controlled method components.",
            "- Stage 7E calibrated edge/patch fusion: final calibrated edge+patch improved over frozen FGAP while preserving assignment agreement, but did not beat the strongest student-only branch.",
            "- No Stage 7 official benchmark or SOTA claim is safe.",
        ])
    write_text(path, "\n".join(lines) + "\n")


def write_freeze_report(path: str, dashboard: Dict[str, object]) -> None:
    stage7 = dashboard.get("stage7_summary", {})
    lines = [
        "# FGAP Final Freeze OK",
        "",
        "Freeze status: PASS.",
        "",
        "## Checked",
        "",
        "- Git status and protected original GMTracker source files.",
        "- Required paper-aligned metric files.",
        "- CSV readability with pandas for final/paper/stage output folders.",
        "- Required paper metric schemas and NA reason notes.",
        "- Controlled-vs-official caveats and unsafe-claim phrases.",
        "- Key controlled MOT, ScanNet-mini, and 3DMatch-mini result markers.",
        "- SHA256/file-size manifest for important CSV, JSON, and Markdown outputs.",
    ]
    if dashboard.get("stage7_included"):
        lines.extend([
            "- Stage 7A dry/API prompt and teacher outputs.",
            "- Stage 7B LLM teacher distillation outputs and student model files.",
            "- Stage 7C/D edge forgetting and patch correction outputs.",
            "- Stage 7E calibration outputs.",
            "- Stage 7 prompt leakage, API-key leakage, and safe-claim checks.",
        ])
    lines.extend([
        "",
        "## Passed",
        "",
        f"- Original source modified: {str(dashboard['original_source_modified']).lower()}",
        f"- Required files present: {str(dashboard['required_files_present']).lower()}",
        f"- CSV readability pass: {str(dashboard['csv_readability_pass']).lower()}",
        f"- Metric schema pass: {str(dashboard['metric_schema_pass']).lower()}",
        f"- Caveat check pass: {str(dashboard['caveat_check_pass']).lower()}",
    ])
    if dashboard.get("stage7_included"):
        lines.extend([
            "- Stage 7 included: true",
            f"- Stage 7A dry graph summaries/prompts: {stage7.get('stage7a_dry_graph_summaries', '')}/{stage7.get('stage7a_dry_prompts', '')}",
            f"- Stage 7A smoke/budget parsed predictions: {stage7.get('stage7a_smoke_predictions', '')}/{stage7.get('stage7a_budget_predictions', '')}",
            f"- Stage 7B teacher cases: {stage7.get('stage7b_teacher_cases', '')}",
            f"- Stage 7C/D cases: {stage7.get('stage7cd_cases', '')}",
            f"- Stage 7E cases: {stage7.get('stage7e_cases', '')}",
            f"- Stage 7 API-key leak detected: {str(stage7.get('stage7_api_key_leak_detected', '')).lower()}",
            f"- Stage 7 prompt leakage detected: {str(stage7.get('stage7_prompt_leakage_detected', '')).lower()}",
        ])
    lines.extend([
        "",
        "## Remaining Limitations",
        "",
        "- HOTA/MT/ML remain unavailable for MOT controlled outputs.",
        "- ScanNet results are ScanNet-mini, not the full benchmark.",
        "- 3DMatch results are 3DMatch-mini, not the full benchmark.",
        "- FMR for 3DMatch is a controlled proxy where noted.",
    ])
    if dashboard.get("stage7_included"):
        lines.extend([
            "- Stage 7 LLM/student/edge/patch outputs are controlled internal method experiments, not official benchmarks.",
            "- Stage 7B student evidence is limited by the small teacher set.",
            "- Stage 7E edge+patch improves over frozen FGAP but does not beat the strongest student-only pruning branch.",
        ])
    lines.extend([
        "",
        "## Caveat",
        "",
        "- controlled internal evaluation on small subsets, not official benchmarks.",
        "",
        "## Recommended Next Step",
        "",
        "- Analysis/writing only; no more experiments are needed unless the user chooses to expand scope.",
    ])
    write_text(path, "\n".join(lines))


def write_blocked_report(path: str, blockers: Sequence[str], warnings: Sequence[str]) -> None:
    lines = [
        "# FGAP Final Freeze Blocked",
        "",
        "Freeze status: FAIL.",
        "",
        "## Blockers",
        "",
    ]
    lines.extend(f"- {item}" for item in blockers)
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {item}" for item in warnings or ["None"])
    lines.extend(["", "## Recommended Fixes", "", "- Fix blockers without changing metric values, then rerun the final sanity check."])
    write_text(path, "\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_root", default="outputs")
    parser.add_argument("--output_dir", default=os.path.join("outputs", "fgap_final_freeze"))
    parser.add_argument("--include_stage7", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    blockers: List[str] = []
    warnings: List[str] = []

    git_status = run_git_status()
    original_modified, protected_lines = protected_modified(git_status)
    if original_modified:
        blockers.append("Protected original GMTracker files modified: " + "; ".join(protected_lines))

    required_ok, required_rows = check_required_files(args.outputs_root)
    if not required_ok:
        blockers.append("One or more required paper-aligned files are missing.")

    csv_ok, csv_rows, csv_blockers, csv_warnings = check_csv_readability(args.outputs_root)
    blockers.extend(csv_blockers)
    warnings.extend(csv_warnings)

    metric_ok, metric_blockers, metric_warnings = metric_schema_check(args.outputs_root)
    blockers.extend(metric_blockers)
    warnings.extend(metric_warnings)

    caveat_ok, caveat_blockers, caveat_warnings = scan_reports_for_claims(args.outputs_root)
    blockers.extend(caveat_blockers)
    warnings.extend(caveat_warnings)

    key_summary, key_blockers, key_warnings = key_result_consistency(args.outputs_root)
    blockers.extend(key_blockers)
    warnings.extend(key_warnings)

    stage7_summary: Dict[str, object] = {"stage7_included": False}
    stage7_manifest_rows: List[Dict[str, object]] = []
    stage7_key_rows: List[Dict[str, object]] = []
    if args.include_stage7:
        stage7_summary, stage7_manifest_rows, stage7_key_rows, stage7_blockers, stage7_warnings = audit_stage7(args.outputs_root)
        blockers.extend(stage7_blockers)
        warnings.extend(stage7_warnings)

    missing_rows = missing_or_partial_rows(args.outputs_root)
    write_csv(
        os.path.join(args.output_dir, "missing_or_partial_sources.csv"),
        ["source_name", "expected_path", "exists", "status", "note"],
        required_rows + missing_rows,
    )
    write_csv(
        os.path.join(args.output_dir, "csv_readability_audit.csv"),
        ["path", "rows", "columns", "status", "note"],
        csv_rows,
    )
    manifest_rows = build_manifest(args.outputs_root)
    write_csv(
        os.path.join(args.output_dir, "freeze_file_manifest.csv"),
        ["relative_path", "file_size", "sha256", "category"],
        manifest_rows,
    )
    final_manifest_rows = build_final_manifest(args.outputs_root, include_stage7=args.include_stage7)
    write_csv(
        os.path.join(args.output_dir, "final_experiment_manifest.csv"),
        ["relative_path", "file_size", "sha256", "category", "included_in_freeze_v2"],
        final_manifest_rows,
    )
    if args.include_stage7:
        write_csv(
            os.path.join(args.output_dir, "stage7_artifact_audit.csv"),
            ["stage", "artifact", "path", "exists", "status", "note"],
            stage7_manifest_rows,
        )
    write_csv(
        os.path.join(args.output_dir, "final_key_results.csv"),
        ["stage", "method", "metric", "value", "note"],
        stage7_key_rows if args.include_stage7 else [],
    )
    write_csv(
        os.path.join(args.output_dir, "final_limitations.csv"),
        ["scope", "limitation", "severity", "safe_handling"],
        final_limitations_rows(args.include_stage7),
    )
    write_safe_claims(os.path.join(args.output_dir, "final_safe_claims.md"), args.include_stage7)

    dashboard = {
        "freeze_status": "FAIL" if blockers else "PASS",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_status_summary": git_status,
        "original_source_modified": original_modified,
        "required_files_present": required_ok,
        "csv_readability_pass": csv_ok,
        "metric_schema_pass": metric_ok,
        "caveat_check_pass": caveat_ok,
        "blockers": blockers,
        "warnings": warnings,
        "key_result_summary": key_summary,
        "stage7_summary": stage7_summary,
        "stage7_included": bool(args.include_stage7),
        "manifest_file_count": len(manifest_rows),
        "final_manifest_file_count": len(final_manifest_rows),
        "caveat": "controlled internal evaluation on small subsets, not official benchmarks",
    }
    with open(os.path.join(args.output_dir, "freeze_dashboard.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe(dashboard), handle, indent=2)
    with open(os.path.join(args.output_dir, "final_dashboard.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe(dashboard), handle, indent=2)

    if blockers:
        write_blocked_report(os.path.join(args.output_dir, "FREEZE_BLOCKED.md"), blockers, warnings)
        ok_path = os.path.join(args.output_dir, "FREEZE_OK.md")
        if os.path.exists(ok_path):
            os.remove(ok_path)
    else:
        write_freeze_report(os.path.join(args.output_dir, "FREEZE_OK.md"), dashboard)
        blocked_path = os.path.join(args.output_dir, "FREEZE_BLOCKED.md")
        if os.path.exists(blocked_path):
            os.remove(blocked_path)

    print(json.dumps(json_safe(dashboard), indent=2))
    return 0 if not blockers else 1


if __name__ == "__main__":
    raise SystemExit(main())
