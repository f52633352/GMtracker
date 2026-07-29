import csv
import os
from typing import Dict, Iterable, List, Tuple

from experiments.fgap_stage8.scannet_superglue_eval_adapter import evaluate_existing_superglue_npz, summarize_metrics


def read_valid_pair_ids(stage8ij_dir: str) -> List[str]:
    path = os.path.join(stage8ij_dir, "stage8i_d_valid_pairs", "valid_pair_candidates.csv")
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["pair_id"] for r in rows if str(r.get("valid_pair")).lower() == "true"]


def run_available_scannet_baseline(args, asset_inventory: Dict[str, object]) -> Tuple[List[Dict[str, object]], Dict[str, object], str]:
    valid_ids = set(read_valid_pair_ids(args.stage8ij_dir))
    all_rows, _ = evaluate_existing_superglue_npz(
        args.pair_list,
        args.image_root,
        args.superglue_root,
        args.superglue_npz_dir,
        max_pairs=-1,
        confidence_threshold=0.0,
    )
    rows = [dict(r, baseline="SuperGlue-Sanity-RecoveredConvention") for r in all_rows if r["pair_id"] in valid_ids]
    summary = summarize_metrics(rows, args.superglue_root)
    summary["baseline"] = "SuperGlue-Sanity-RecoveredConvention"
    summary["num_valid_pairs"] = len(rows)
    if asset_inventory["asset_status"] == "SCANNET_ORIGINAL_BASELINE_ASSETS_AVAILABLE":
        result_type = "official_original_reproduction_candidate_not_executed"
    else:
        result_type = "external_baseline_sanity"
    summary["result_type"] = result_type
    return rows, summary, result_type


def baseline_report(summary: Dict[str, object], result_type: str, asset_status: str) -> str:
    return f"""# Stage 10B ScanNet Available Baseline

- baseline: {summary.get('baseline')}
- result_type: {result_type}
- asset_status: {asset_status}
- num_valid_pairs: {summary.get('num_valid_pairs')}
- AUC@5: {summary.get('AUC@5')}
- AUC@10: {summary.get('AUC@10')}
- AUC@20: {summary.get('AUC@20')}
- P: {summary.get('P')}
- MS: {summary.get('MS')}

This run is a legitimate available local baseline on recovered valid ScanNet-mini pairs. It is not labeled as original GMatcher/QuadTree reproduction unless the original baseline assets are present and used.
"""
