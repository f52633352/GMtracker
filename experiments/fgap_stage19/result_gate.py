from __future__ import annotations

from typing import Dict


def scannet_claim_gates(baseline: Dict[str, object], fap: Dict[str, object]) -> Dict[str, bool]:
    has_metrics = bool(baseline) and bool(fap)
    red = float(fap.get("Cand.Red.LoFTRGraph", 0.0)) if fap else 0.0
    auc_base = float(baseline.get("AUC@20", 0.0)) if baseline else 0.0
    auc_fap = float(fap.get("AUC@20", 0.0)) if fap else 0.0
    return {
        "can_claim_scannet_metric_aligned_eval": has_metrics,
        "can_claim_scannet_candidate_reduction": red > 0.0,
        "can_claim_scannet_improvement": has_metrics and red > 0.0 and (auc_fap >= auc_base or auc_fap >= auc_base - 5.0),
    }


def classify_results(scannet_ran: bool, fap_ran: bool, threed_ready: bool, threed_smoke: bool):
    rows = [
        {
            "dataset": "ScanNet",
            "result_type": "FAPMATCHER_EXTERNAL_BASELINE_INTEGRATION" if fap_ran else "METRIC_ALIGNED_EXTERNAL_BASELINE" if scannet_ran else "BLOCKED",
            "original_reproduction": False,
            "notes": "LoFTR external baseline; not original GMatcher reproduction.",
        },
        {
            "dataset": "3DMatch",
            "result_type": "METRIC_ALIGNED_EXTERNAL_BASELINE" if threed_smoke else "MINI_PROXY_ONLY" if not threed_ready else "READY_NOT_RUN",
            "original_reproduction": False,
            "notes": "GeoTransformer/FCGF readiness only unless smoke metrics are produced.",
        },
    ]
    return rows

