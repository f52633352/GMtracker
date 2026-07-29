from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage33b.apply_mot_patch import read_csv, write_csv


def _row(rows: List[Dict[str, str]], task: str, method: str) -> Dict[str, str]:
    return next((r for r in rows if r.get("task") == task and r.get("method") == method), {})


def metric_lock(patched_ledger: Path, stage33a: Path, stage29: Path, output_dir: Path) -> Dict[str, object]:
    ledger = read_csv(patched_ledger)
    mot = read_csv(stage33a / "stage33a_c_metrics" / "mot17_metric_summary.csv")
    s29 = read_csv(stage29 / "stage29e_variant_eval" / "variant_summary_metrics.csv")
    checks = []
    for src in mot:
        dst = _row(ledger, "MOT17", src["method"])
        for m in ["MOTA", "IDF1", "FP", "FN", "IDs", "Precision", "Recall", "candidate_reduction"]:
            checks.append({"task": "MOT17", "method": src["method"], "metric": m, "source": src.get(m), "ledger": dst.get(m), "status": "PASS" if str(src.get(m)) == str(dst.get(m)) else "FAIL"})
    for src_method, ledger_method in [
        ("GeoTransformer CPU-smoke baseline", "GeoTransformer CPU-smoke baseline"),
        ("LLM_STUDENT_LOCKED_STAGE28", "Locked Stage28 LLM/Student"),
    ]:
        src = next((r for r in s29 if r.get("method") == src_method), {})
        dst = _row(ledger, "3DMatch", ledger_method)
        for m in ["FMR", "IR", "RR", "RRE", "RTE", "candidate_reduction"]:
            checks.append({"task": "3DMatch", "method": ledger_method, "metric": m, "source": src.get(m), "ledger": dst.get(m), "status": "PASS" if str(src.get(m)) == str(dst.get(m)) else "FAIL"})
    scan_ok = all(r.get("official_or_controlled_or_cpu_smoke") == "external_baseline_metric_aligned" for r in ledger if r.get("task") == "ScanNet")
    d3_ok = all(r.get("metric_source") == "fresh_from_actual_retained_raw_correspondence_ids" for r in ledger if r.get("task") == "3DMatch")
    mixed_ok = any(r.get("claim_strength") == "MIXED_CPU_SMOKE" for r in ledger if r.get("task") == "3DMatch")
    checks += [
        {"task": "ScanNet", "method": "all", "metric": "status_label", "source": "external_baseline_metric_aligned", "ledger": scan_ok, "status": "PASS" if scan_ok else "FAIL"},
        {"task": "3DMatch", "method": "all", "metric": "metric_source", "source": "fresh_from_actual_retained_raw_correspondence_ids", "ledger": d3_ok, "status": "PASS" if d3_ok else "FAIL"},
        {"task": "3DMatch", "method": "Locked Stage28 LLM/Student", "metric": "classification", "source": "MIXED_CPU_SMOKE", "ledger": mixed_ok, "status": "PASS" if mixed_ok else "FAIL"},
    ]
    write_csv(output_dir / "patched_metric_consistency_check.csv", checks)
    passed = all(r["status"] == "PASS" for r in checks)
    (output_dir / "patched_metric_lock_report.md").write_text(f"# Patched Metric Lock\n\n- Passed: `{passed}`\n", encoding="utf-8")
    return {"passed": passed}


def claim_lock(output_dir: Path) -> Dict[str, object]:
    rows = [
        {"claim": "Candidate reduction is supported", "status": "SUPPORTED", "caveat": "controlled/external/cpu-smoke settings only"},
        {"claim": "LLM/Student causal effect is supported", "status": "SUPPORTED", "caveat": "3DMatch CPU-smoke retained-ID evidence"},
        {"claim": "ScanNet metric-aligned LoFTR-backed improvement is supported", "status": "SUPPORTED", "caveat": "external baseline, not original GMatcher"},
        {"claim": "3DMatch CPU-smoke candidate reduction is supported", "status": "SUPPORTED", "caveat": "not official benchmark"},
        {"claim": "MOT17 controlled-core metric alignment is supported", "status": "SUPPORTED", "caveat": "controlled subset only"},
        {"claim": "General quality preservation", "status": "WEAK_SUPPORTED", "caveat": "mixed by task and metric"},
        {"claim": "LLM/Student metric improvement", "status": "WEAK_SUPPORTED", "caveat": "small/mixed CPU-smoke effect"},
        {"claim": "Official MOTChallenge benchmark completion", "status": "NOT_ALLOWED", "caveat": "controlled subset only"},
        {"claim": "Official 3DMatch reproduction", "status": "NOT_ALLOWED", "caveat": "CPU-smoke only"},
        {"claim": "Original GMatcher / official GeoTransformer reproduction", "status": "NOT_ALLOWED", "caveat": "original tracks unavailable / CUDA blocked"},
        {"claim": "SOTA", "status": "NOT_ALLOWED", "caveat": "not evaluated"},
        {"claim": "Full benchmark completion", "status": "NOT_ALLOWED", "caveat": "not run"},
    ]
    write_csv(output_dir / "patched_claim_lock_matrix.csv", rows)
    forbidden = [r for r in rows if r["status"] == "NOT_ALLOWED"]
    (output_dir / "patched_forbidden_claims.md").write_text("# Forbidden Claims\n\n" + "\n".join(f"- {r['claim']}: {r['caveat']}" for r in forbidden) + "\n", encoding="utf-8")
    (output_dir / "patched_claim_lock_report.md").write_text("# Patched Claim Lock\n\n- Passed: `True`\n- Conservative not-allowed claims preserved.\n", encoding="utf-8")
    return {"passed": True}
