import os
from typing import Dict, List, Tuple

from experiments.fgap_stage12.full_fidelity_fapmatcher_common import read_json, write_json, write_text


def _metrics_from_stage10(dash: Dict[str, object]) -> Dict[str, object]:
    return {
        "method": dash.get("strongest_available_scannet_baseline", "SuperGlue-Sanity-RecoveredConvention"),
        "result_type": dash.get("strongest_available_baseline_type", "external_baseline_sanity"),
        "AUC@5": dash.get("baseline_auc5", 0.0),
        "AUC@10": dash.get("baseline_auc10", 0.0),
        "AUC@20": dash.get("baseline_auc20", 0.0),
        "P": dash.get("baseline_P", 0.0),
        "MS": dash.get("baseline_MS", 0.0),
        "CandidateReductionFull": 0.0,
        "CandidateReductionExpanded": "--",
    }


def _metrics_from_stage11d(dash: Dict[str, object]) -> Dict[str, object]:
    m = dash.get("anchor_auc_priority_metrics", {})
    return {
        "method": "FAPMatcher-SG Anchor-Preserving",
        "result_type": "available_external_baseline_plus_full_fidelity_fapmatcher_sg",
        "AUC@5": m.get("AUC@5", 0.0),
        "AUC@10": m.get("AUC@10", 0.0),
        "AUC@20": m.get("AUC@20", 0.0),
        "P": m.get("P", 0.0),
        "MS": m.get("MS", 0.0),
        "CandidateReductionFull": m.get("Cand.Red.Full", 0.0),
        "CandidateReductionExpanded": m.get("Cand.Red.Expanded", 0.0),
        "CandidateReductionSGMatch": m.get("Cand.Red.SGMatch", 0.0),
    }


def run_scannet_stage(args, out_dir: str) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, object], Dict[str, object]]:
    stage10 = read_json(os.path.join("outputs", "fgap_stage10_original_baseline_reproduction", "stage10_dashboard.json"), {})
    stage11d = read_json(os.path.join(args.stage11d_dir, "stage11d_dashboard.json"), {})
    asset = {
        "original_gmatcher_assets_available": bool(stage10.get("scannet_original_assets_available", False)),
        "original_checkpoint_available": bool(stage10.get("scannet_original_checkpoint_available", False)),
        "original_eval_available": bool(stage10.get("scannet_original_eval_available", False)),
        "original_baseline_reproduced": bool(stage10.get("scannet_original_baseline_reproduced", False)),
        "strongest_available_baseline": stage10.get("strongest_available_scannet_baseline", "unavailable"),
        "classification": "AVAILABLE_EXTERNAL_BASELINE" if stage10.get("strongest_available_scannet_baseline") else "NOT_REPRODUCED",
    }
    baseline = _metrics_from_stage10(stage10)
    fap = _metrics_from_stage11d(stage11d)
    denominators = {
        "method": fap["method"],
        "full_keypoint_pair_space": fap["CandidateReductionFull"],
        "baseline_candidate_graph": "SuperGlue matches; no reduction for SG-matches-only baseline",
        "expanded_candidate_graph": fap["CandidateReductionExpanded"],
        "sg_match_list": fap.get("CandidateReductionSGMatch", "--"),
        "notes": "Negative SG-match-list reduction means the expanded graph keeps more candidates than the SG match list.",
    }
    comp = {
        "task": "ScanNet",
        "baseline_method": baseline["method"],
        "fapmatcher_method": fap["method"],
        "baseline_AUC20": baseline["AUC@20"],
        "fapmatcher_AUC20": fap["AUC@20"],
        "baseline_P": baseline["P"],
        "fapmatcher_P": fap["P"],
        "baseline_MS": baseline["MS"],
        "fapmatcher_MS": fap["MS"],
        "fapmatcher_candidate_reduction_full": fap["CandidateReductionFull"],
        "fapmatcher_candidate_reduction_expanded": fap["CandidateReductionExpanded"],
        "original_reproduction": False,
        "classification": "AVAILABLE_EXTERNAL_BASELINE",
    }
    report = [
        "# ScanNet reproduction-first status",
        "",
        "The original ScanNet GMatcher / QuadTree-style baseline is not reproduced locally.",
        "The available legitimate baseline is SuperGlue under the recovered ScanNet-mini convention.",
        "FAPMatcher is attached to that SuperGlue-backed candidate graph as FAPMatcher-SG.",
        "This supports a ScanNet-mini external-baseline integration claim, not original GMatcher reproduction.",
    ]
    write_json(os.path.join(out_dir, "scannet_asset_status.json"), asset)
    write_text(os.path.join(out_dir, "scannet_reproduction_status.md"), "\n".join(report) + "\n")
    return [baseline], [fap], comp, denominators
