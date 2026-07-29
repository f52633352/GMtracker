import csv
import os
from typing import Dict, List


def read_stage8l_summary(stage8l_dir: str) -> Dict[str, object]:
    path = os.path.join(stage8l_dir, "stage8l_e_eval_results", "eval_method_summary.csv")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    preferred = next((r for r in rows if r.get("method") == "Stage8L-Balanced"), None)
    if preferred is None:
        preferred = next((r for r in rows if "Stage8L" in r.get("method", "")), None)
    if preferred is None:
        return {}
    out = dict(preferred)
    for key in ["AUC@5", "AUC@10", "AUC@20", "P", "MS", "Cand.Red."]:
        if key in out and out[key] != "":
            out[key] = float(out[key])
    return out


def build_gap_rows(baseline_summary: Dict[str, object], fap_summary: Dict[str, object]) -> List[Dict[str, object]]:
    rows = []
    for metric in ["AUC@5", "AUC@10", "AUC@20", "P", "MS"]:
        base = float(baseline_summary.get(metric, 0.0) or 0.0)
        fap = float(fap_summary.get(metric, 0.0) or 0.0)
        rows.append(
            {
                "metric": metric,
                "available_baseline": base,
                "stage8_fapmatcher": fap,
                "difference_fap_minus_baseline": fap - base,
            }
        )
    rows.append(
        {
            "metric": "Candidate Reduction",
            "available_baseline": "",
            "stage8_fapmatcher": fap_summary.get("Cand.Red.", ""),
            "difference_fap_minus_baseline": "",
        }
    )
    return rows


def gap_report(baseline_summary: Dict[str, object], fap_summary: Dict[str, object]) -> str:
    return f"""# Stage 10C ScanNet Baseline vs Stage 8 FAPMatcher Gap

## Available Baseline

- baseline: {baseline_summary.get('baseline')}
- result_type: {baseline_summary.get('result_type')}
- AUC@5/10/20: {baseline_summary.get('AUC@5')}/{baseline_summary.get('AUC@10')}/{baseline_summary.get('AUC@20')}
- P/MS: {baseline_summary.get('P')}/{baseline_summary.get('MS')}

## Stage 8L FAPMatcher

- method: {fap_summary.get('method')}
- AUC@5/10/20: {fap_summary.get('AUC@5')}/{fap_summary.get('AUC@10')}/{fap_summary.get('AUC@20')}
- P/MS: {fap_summary.get('P')}/{fap_summary.get('MS')}
- Candidate Reduction: {fap_summary.get('Cand.Red.')}

## Explanation

The available SuperGlue sanity baseline is much stronger than Stage 8L FAPMatcher on the same recovered metric protocol. This does not prove FAPMatcher is weak in the original paper setting; it shows that Stage 8 FAPMatcher was integrated into a frozen MOT-style GraphNet adapter rather than into a reproduced ScanNet image-matching backbone.
"""
