import os
from typing import Dict, List, Tuple

from experiments.fgap_stage12.full_fidelity_fapmatcher_common import as_float, read_csv, write_json, write_text


def _pick(rows: List[Dict[str, str]], method: str) -> Dict[str, str]:
    for row in rows:
        if row.get("method") == method:
            return row
    return {}


def _convert(row: Dict[str, str], method_name: str, result_type: str) -> Dict[str, object]:
    return {
        "method": method_name,
        "result_type": result_type,
        "num_pairs": as_float(row.get("num_pairs")),
        "PIR": row.get("PIR", "NA"),
        "PIR_proxy": as_float(row.get("PIR_proxy")),
        "FMR": as_float(row.get("FMR")),
        "IR": as_float(row.get("mean_IR")),
        "RR": as_float(row.get("RR")),
        "RRE": as_float(row.get("mean_RRE")),
        "RTE": as_float(row.get("mean_RTE")),
        "CandidateReduction": as_float(row.get("candidate_reduction")),
        "Retention": as_float(row.get("correspondence_retention")),
        "metric_status": row.get("metric_status", "unknown"),
        "metric_notes": row.get("metric_notes", ""),
    }


def run_3dmatch_stage(args, out_dir: str) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, object], Dict[str, object]]:
    source = os.path.join(args.repo_root, "outputs", "fgap_stage6g_3dmatch_paper_metrics", "summary_3dmatch_paper_metrics.csv")
    rows = read_csv(source)
    full = _convert(_pick(rows, "full_matching"), "Full Matching mini baseline", "MINI_PROXY_ONLY")
    fap_row = _pick(rows, "sensitivity_topk") or _pick(rows, "best_sensitivity_setting")
    fap = _convert(fap_row, "FAPMatcher 3DMatch-mini proxy", "MINI_PROXY_ONLY")
    asset = {
        "geotransformer_code_or_checkpoint_available": False,
        "official_3dmatch_full_data_available": False,
        "official_patch_overlap_labels_available": False,
        "exact_PIR_available": False,
        "classification": "MINI_PROXY_ONLY",
        "source": source,
    }
    comp = {
        "task": "3DMatch",
        "baseline_method": full["method"],
        "fapmatcher_method": fap["method"],
        "baseline_RR": full["RR"],
        "fapmatcher_RR": fap["RR"],
        "baseline_IR": full["IR"],
        "fapmatcher_IR": fap["IR"],
        "baseline_candidate_reduction": full["CandidateReduction"],
        "fapmatcher_candidate_reduction": fap["CandidateReduction"],
        "official_reproduction": False,
        "classification": "MINI_PROXY_ONLY",
    }
    report = [
        "# 3DMatch reproduction-first status",
        "",
        "Original GeoTransformer / graph matching benchmark assets are not available in this local run.",
        "The available values are controlled 3DMatch-mini proxy results.",
        "Exact PIR is unavailable; PIR_proxy is reported instead.",
    ]
    write_json(os.path.join(out_dir, "threedmatch_asset_status.json"), asset)
    write_text(os.path.join(out_dir, "threedmatch_reproduction_status.md"), "\n".join(report) + "\n")
    return [full], [fap], comp, asset
