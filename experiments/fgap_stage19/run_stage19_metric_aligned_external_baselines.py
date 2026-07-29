from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

REPO_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FOR_IMPORTS))

from experiments.fgap_stage19.external_baseline_classifier import scannet_status, threedmatch_status
from experiments.fgap_stage19.result_gate import classify_results, scannet_claim_gates
from experiments.fgap_stage19.scannet_metric_aligned_eval import run_scannet_metric_aligned
from experiments.fgap_stage19.threedmatch_metric_aligned_eval import collect_threedmatch_readiness


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys or ["empty"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def protected_diff_status(repo_root: Path) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo_root), text=True, capture_output=True, timeout=30)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def percent_dict(d: Dict[str, object]) -> Dict[str, object]:
    return {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in d.items()}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", required=True)
    p.add_argument("--skip_mot17", action="store_true")
    p.add_argument("--scannet_task", action="store_true")
    p.add_argument("--threedmatch_task", action="store_true")
    p.add_argument("--loftr_root", required=True)
    p.add_argument("--loftr_checkpoint", required=True)
    p.add_argument("--scannet_image_root", required=True)
    p.add_argument("--scannet_pair_list", required=True)
    p.add_argument("--scannet_valid_pairs_dir", required=True)
    p.add_argument("--scannet_metric_convention", required=True)
    p.add_argument("--stage16_dir", required=True)
    p.add_argument("--threedmatch_root", required=True)
    p.add_argument("--geotransformer_root", required=True)
    p.add_argument("--fcgf_root", required=True)
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--no_large_downloads_without_approval", action="store_true")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    repo_root = Path(args.repo_root).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    ensure_dir(output_dir)
    protected = protected_diff_status(repo_root)

    stage_a = output_dir / "stage19a_status_matrix"
    status_rows = [
        scannet_status(args.loftr_root, args.loftr_checkpoint, args.stage16_dir),
        threedmatch_status(args.threedmatch_root, args.geotransformer_root, args.fcgf_root),
    ]
    write_csv(stage_a / "metric_aligned_status_matrix.csv", status_rows)
    write_text(stage_a / "metric_aligned_status_report.md", "# Metric-Aligned Status Matrix\n\n" + "\n".join(f"- {r['dataset']}: {r['metric_alignment_status']} ({r['remaining_blockers']})" for r in status_rows) + "\n")

    scannet_result = {}
    gates = {"can_claim_scannet_metric_aligned_eval": False, "can_claim_scannet_candidate_reduction": False, "can_claim_scannet_improvement": False}
    if args.scannet_task:
        scannet_result = run_scannet_metric_aligned(args, str(output_dir))
        stage_b = output_dir / "stage19b_scannet"
        split_rows = [
            {"pair_id": pid, "split": "tune"} for pid in scannet_result["tune_pairs"]
        ] + [
            {"pair_id": pid, "split": "heldout_eval"} for pid in scannet_result["eval_pairs"]
        ]
        write_csv(stage_b / "scannet_valid_pair_split.csv", split_rows)
        write_csv(stage_b / "loftr_baseline_pair_metrics.csv", scannet_result["eval_baseline_rows"])
        write_csv(stage_b / "loftr_baseline_eval_summary.csv", [scannet_result["baseline_summary"]])
        write_csv(stage_b / "fapmatcher_loftr_pair_metrics.csv", scannet_result["fap_rows"])
        write_csv(stage_b / "fapmatcher_loftr_eval_summary.csv", [scannet_result["fap_summary"]])
        write_csv(stage_b / "same_retained_baseline_summary.csv", [scannet_result["confidence_summary"], scannet_result["random_summary"]])
        write_csv(stage_b / "same_retained_pair_metrics.csv", [*scannet_result["confidence_rows"], *scannet_result["random_rows"]])
        write_csv(stage_b / "candidate_graph_stats.csv", scannet_result["candidate_stats"])
        write_csv(stage_b / "node_sensitivity.csv", scannet_result["node_rows"])
        write_csv(stage_b / "edge_sensitivity.csv", scannet_result["edge_rows"])
        comparison = [
            scannet_result["baseline_summary"],
            scannet_result["fap_summary"],
            scannet_result["confidence_summary"],
            scannet_result["random_summary"],
        ]
        write_csv(stage_b / "scannet_metric_aligned_comparison.csv", comparison)
        gates = scannet_claim_gates(scannet_result["baseline_summary"], scannet_result["fap_summary"])
        write_text(stage_b / "scannet_metric_aligned_report.md", json.dumps({"selected_config": scannet_result["selected_config"], **gates}, indent=2))

    threed_rows, threed_missing = collect_threedmatch_readiness(args.threedmatch_root, args.geotransformer_root, args.fcgf_root)
    stage_c = output_dir / "stage19c_3dmatch_readiness"
    write_csv(stage_c / "threedmatch_baseline_readiness.csv", threed_rows)
    write_csv(stage_c / "threedmatch_missing_assets.csv", threed_missing)
    write_text(stage_c / "threedmatch_metric_alignment_status.md", "# 3DMatch Metric Alignment\n\nBaseline smoke is blocked unless repo, checkpoint, data, eval, and exact/declared PIR assets are ready.\n")
    write_text(stage_c / "threedmatch_readiness_report.md", json.dumps({"readiness": threed_rows, "missing": threed_missing}, indent=2))

    stage_d = output_dir / "stage19d_3dmatch_smoke"
    write_text(stage_d / "threedmatch_smoke_report.md", "3DMatch smoke was not run because readiness is incomplete or requires asset approval.\n")
    write_csv(stage_d / "threedmatch_baseline_pair_metrics.csv", [])
    write_csv(stage_d / "threedmatch_baseline_summary.csv", [])

    threed_ready = any(r.get("status") == "READY_FOR_MANUAL_SMOKE" for r in threed_rows)
    result_rows = classify_results(bool(scannet_result), bool(scannet_result), threed_ready, False)
    stage_e = output_dir / "stage19e_result_classification"
    write_csv(stage_e / "result_classification.csv", result_rows)
    write_text(stage_e / "result_classification_report.md", "# Result Classification\n\n" + "\n".join(f"- {r['dataset']}: {r['result_type']}" for r in result_rows) + "\n")

    baseline = scannet_result.get("baseline_summary", {}) if scannet_result else {}
    fap = scannet_result.get("fap_summary", {}) if scannet_result else {}
    dashboard = {
        "protected_source_diff": protected,
        "mot_skipped": bool(args.skip_mot17),
        "scannet_baseline": "LoFTR corrected",
        "scannet_eval_pair_count": len(scannet_result.get("eval_pairs", [])) if scannet_result else 0,
        "scannet_baseline_auc5": baseline.get("AUC@5", None),
        "scannet_baseline_auc10": baseline.get("AUC@10", None),
        "scannet_baseline_auc20": baseline.get("AUC@20", None),
        "scannet_baseline_P": baseline.get("P", None),
        "scannet_baseline_MS": baseline.get("MS", None),
        "scannet_fapmatcher_auc5": fap.get("AUC@5", None),
        "scannet_fapmatcher_auc10": fap.get("AUC@10", None),
        "scannet_fapmatcher_auc20": fap.get("AUC@20", None),
        "scannet_fapmatcher_P": fap.get("P", None),
        "scannet_fapmatcher_MS": fap.get("MS", None),
        "scannet_candidate_reduction_loftr_graph": fap.get("Cand.Red.LoFTRGraph", None),
        "scannet_candidate_reduction_full_space": fap.get("Cand.Red.Full", None),
        **gates,
        "threedmatch_baseline_status": "READY_FOR_MANUAL_SMOKE" if threed_ready else "BLOCKED_ASSET_READINESS",
        "threedmatch_checkpoint_needed": any(m["asset"] == "checkpoint" for m in threed_missing),
        "threedmatch_data_needed": any(m["asset"] == "3DMatch data root" for m in threed_missing),
        "threedmatch_exact_pir_available": False,
        "threedmatch_smoke_run": False,
        "threedmatch_metrics": {},
        "can_claim_3dmatch_metric_aligned_eval": False,
        "result_classification": result_rows,
        "approvals_needed": sorted({m["asset"] for m in threed_missing}),
        "next_recommended_action": "Use ScanNet held-out results if gates pass; resolve GeoTransformer/FCGF checkpoints, 3DMatch data, and exact PIR labels before 3DMatch metric-aligned claims.",
    }
    write_json(output_dir / "stage19_dashboard.json", dashboard)
    write_text(output_dir / "stage19_report.md", json.dumps(dashboard, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
