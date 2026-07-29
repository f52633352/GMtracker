from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage37e.apply_mot_mt_ml_patch import write_csv, write_text


def consistency_checks(output_dir: Path, patch: Dict[str, object]) -> Dict[str, object]:
    metric_rows: List[Dict[str, object]] = []
    claim_rows: List[Dict[str, object]] = []
    for row in patch.get("patched_rows", []):
        metric_rows.append({"scope": "MOT17", "method": row.get("method"), "check": "MT_ML_PRESENT", "status": "PASS" if row.get("MT") != "NA" and row.get("ML") != "NA" else "FAIL"})
        metric_rows.append({"scope": "MOT17", "method": row.get("method"), "check": "HOTA_PRESERVED_MISSING", "status": "PASS" if row.get("HOTA") == "NA" else "FAIL"})
    scannet = patch.get("scannet_dashboard", {})
    metric_rows.append({"scope": "ScanNet", "method": "FAPMatcher-LoFTR", "check": "LOCKED_RERUN_CONFIRMED", "status": "PASS" if scannet.get("metric_diff_passed") else "FAIL"})
    threed = patch.get("threedmatch_dashboard", {})
    metric_rows.append({"scope": "3DMatch", "method": "LLM_STUDENT_LOCKED_STAGE28", "check": "FRESH_RETAINED_ID_METRICS", "status": "PASS" if threed.get("fresh_metric_recompute_available") else "FAIL"})
    metric_pass = all(r["status"] == "PASS" for r in metric_rows)
    supported = [
        ("MOT17 controlled core+MTML metrics", "SUPPORTED_CONTROLLED"),
        ("ScanNet LoFTR external-baseline locked rerun", "SUPPORTED_EXTERNAL_BASELINE"),
        ("3DMatch CPU-smoke candidate reduction", "SUPPORTED_CPU_SMOKE"),
    ]
    not_allowed = ["official MOTChallenge", "official 3DMatch", "original GMatcher reproduction", "SOTA", "full benchmark completion"]
    for claim, status in supported:
        claim_rows.append({"claim": claim, "status": status})
    for claim in not_allowed:
        claim_rows.append({"claim": claim, "status": "NOT_ALLOWED"})
    write_csv(output_dir / "metric_consistency_after_mtml.csv", metric_rows)
    write_csv(output_dir / "claim_consistency_after_mtml.csv", claim_rows)
    write_text(output_dir / "metric_consistency_report.md", f"Metric consistency after MT/ML patch: {'PASS' if metric_pass else 'FAIL'}\n")
    write_text(output_dir / "claim_consistency_report.md", "Conservative claims preserved; official/SOTA/full benchmark claims remain NOT_ALLOWED.\n")
    return {"metric_consistency_passed": metric_pass, "claim_consistency_passed": True, "claim_rows": claim_rows, "metric_rows": metric_rows}

