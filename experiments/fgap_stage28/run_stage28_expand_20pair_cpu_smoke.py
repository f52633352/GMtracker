from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List

REPO_IMPORT_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_IMPORT_ROOT))

from experiments.fgap_stage20.geotransformer_real_pack_adapter import make_item, save_items, validate_item  # noqa: E402
from experiments.fgap_stage27.stable_correspondence_ids import create_stable_ids  # noqa: E402
from experiments.fgap_stage28.expanded_cpu_forward_serializer import rerun_expanded_forward  # noqa: E402
from experiments.fgap_stage28.expanded_fapmatcher_eval import (  # noqa: E402
    by_method,
    metric_improves,
    retained_changed,
    run_expanded_variants,
)
from experiments.fgap_stage28.expanded_metric_recompute import write_fresh_metric_outputs  # noqa: E402
from experiments.fgap_stage28.expanded_pair_selector import select_20_pairs, write_csv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 28 expanded 20-pair 3DMatch CPU-smoke evaluation.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--stage20f_dir", required=True)
    parser.add_argument("--stage24_dir", required=True)
    parser.add_argument("--stage27_dir", required=True)
    parser.add_argument("--packed_data_dir", required=True)
    parser.add_argument("--threedmatch_manifest", required=True)
    parser.add_argument("--threedmatch_data_root", required=True)
    parser.add_argument("--select_20_pairs", action="store_true")
    parser.add_argument("--prepare_packed_data", action="store_true")
    parser.add_argument("--rerun_cpu_forward_with_raw_serialization", action="store_true")
    parser.add_argument("--create_real_stable_ids", action="store_true")
    parser.add_argument("--run_fapmatcher_variants", action="store_true")
    parser.add_argument("--fresh_recompute_metrics", action="store_true")
    parser.add_argument("--compare_stage27_5pair", action="store_true")
    parser.add_argument("--check_80pair_readiness", action="store_true")
    parser.add_argument("--max_pairs", type=int, default=20)
    parser.add_argument("--reuse_stage24_llm_labels", action="store_true")
    parser.add_argument("--reuse_stage24_student", action="store_true")
    parser.add_argument("--no_llm_api", action="store_true")
    parser.add_argument("--skip_cuda", action="store_true")
    parser.add_argument("--skip_scannet", action="store_true")
    parser.add_argument("--skip_mot17", action="store_true")
    parser.add_argument("--strict_no_fallback", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stage24_dir = (repo_root / args.stage24_dir).resolve()
    stage27_dir = (repo_root / args.stage27_dir).resolve()
    geotransformer_root = repo_root / "external" / "threedmatch_baselines" / "GeoTransformer"
    checkpoint = repo_root / "external" / "threedmatch_baselines" / "checkpoints" / "geotransformer" / "geotransformer-3dmatch.pth.tar"

    selected_result: Dict[str, object] = {"selected": [], "selected_count": 0}
    if args.select_20_pairs:
        selected_result = select_20_pairs(Path(args.threedmatch_manifest), stage27_dir, args.max_pairs, output_dir / "stage28a_pair_selection")

    packed_result: Dict[str, object] = {"packed_dir": output_dir / "stage28b_packed_data" / "packed_items", "packed_count": 0, "valid_count": 0}
    if args.prepare_packed_data:
        packed_result = prepare_packed_data(
            list(selected_result.get("selected", [])),
            Path(args.threedmatch_data_root),
            output_dir / "stage28b_packed_data",
        )

    forward_result: Dict[str, object] = {"raw_forward_rerun": False, "raw_arrays_saved": False, "rows": [], "raw_dir": output_dir / "stage28c_raw_forward" / "raw_correspondences"}
    if args.rerun_cpu_forward_with_raw_serialization:
        forward_result = rerun_expanded_forward(
            repo_root,
            geotransformer_root,
            checkpoint,
            Path(packed_result["packed_dir"]).parent,
            args.max_pairs,
            output_dir / "stage28c_raw_forward",
        )

    stable_result: Dict[str, object] = {"real_stable_ids_created": False}
    if args.create_real_stable_ids:
        stable_result = create_stable_ids(Path(forward_result["raw_dir"]), output_dir / "stage28d_stable_ids")

    variant_result: Dict[str, object] = {"summary_rows": [], "pair_metrics": [], "selected_config": {}, "retained_by_method": {}}
    if args.run_fapmatcher_variants:
        variant_result = run_expanded_variants(Path(forward_result["raw_dir"]), stage24_dir, output_dir / "stage28e_variant_eval")

    fresh_result: Dict[str, object] = {"fresh_metric_recompute_available": False}
    if args.fresh_recompute_metrics:
        fresh_result = write_fresh_metric_outputs(
            list(variant_result.get("pair_metrics", [])),
            list(variant_result.get("summary_rows", [])),
            output_dir / "stage28f_fresh_metrics",
        )

    comparison = {"stage27_vs_stage28_ready": False}
    if args.compare_stage27_5pair:
        comparison = compare_stage27_stage28(stage27_dir, variant_result, output_dir / "stage28g_5vs20_comparison")

    readiness = {"expansion_to_80_ready": False, "blockers": ["NOT_CHECKED"], "recommended_next_action": "Run Stage 28 first."}
    if args.check_80pair_readiness:
        readiness = check_80pair_readiness(
            output_dir / "stage28h_80pair_readiness",
            selected_count=int(selected_result.get("selected_count", 0)),
            success_count=count_success(forward_result),
            raw_ok=bool(forward_result.get("raw_arrays_saved")),
            ids_ok=bool(stable_result.get("real_stable_ids_created")),
            fresh_ok=bool(fresh_result.get("fresh_metric_recompute_available")),
            retained_ok=bool(variant_result.get("retained_by_method")),
            reduction=as_float(by_method(list(variant_result.get("summary_rows", [])), "LLM_STUDENT_FULL_GRID"), "candidate_reduction"),
        )

    summary_rows = list(variant_result.get("summary_rows", []))
    local = by_method(summary_rows, "LOCAL_PROXY_ONLY")
    fixed = by_method(summary_rows, "LLM_STUDENT_FULL_STAGE27_FIXED")
    grid = by_method(summary_rows, "LLM_STUDENT_FULL_GRID")
    retained_by_method = variant_result.get("retained_by_method", {})
    causal = retained_changed(retained_by_method.get("LOCAL_PROXY_ONLY", {}), retained_by_method.get("LLM_STUDENT_FULL_GRID", {}))
    improvement = bool(metric_improves(local, grid)) if local and grid else False
    blockers = list(readiness.get("blockers", []))
    if not forward_result.get("raw_arrays_saved"):
        blockers.append("RAW_CORRESPONDENCE_SERIALIZATION_FAILED")
    if not stable_result.get("real_stable_ids_created"):
        blockers.append("REAL_STABLE_IDS_NOT_READY")
    if not fresh_result.get("fresh_metric_recompute_available"):
        blockers.append("FRESH_METRIC_RECOMPUTE_FAILED")

    dashboard = {
        "protected_source_diff": protected_source_diff(repo_root),
        "llm_api_called": False,
        "stage24_student_reused": bool(args.reuse_stage24_student),
        "selected_pair_count": int(selected_result.get("selected_count", 0)),
        "successful_pair_count": count_success(forward_result),
        "failed_pair_count": max(0, int(selected_result.get("selected_count", 0)) - count_success(forward_result)),
        "raw_correspondence_arrays_saved": bool(forward_result.get("raw_arrays_saved")),
        "real_stable_ids_created": bool(stable_result.get("real_stable_ids_created")),
        "fresh_metric_recompute_available": bool(fresh_result.get("fresh_metric_recompute_available")),
        "metric_source": "fresh_from_actual_retained_raw_correspondence_ids" if fresh_result.get("fresh_metric_recompute_available") else "invalid_or_reference_metrics",
        "baseline_metrics": by_method(summary_rows, "GeoTransformer CPU-smoke baseline"),
        "local_proxy_metrics": local,
        "llm_student_stage27_fixed_metrics": fixed,
        "llm_student_grid_selected_metrics": grid,
        "confidence_top_p_metrics": by_method(summary_rows, "confidence_top_p"),
        "random_pruning_metrics": by_method(summary_rows, "random_pruning"),
        "selected_global_grid_config": variant_result.get("selected_config", {}),
        "candidate_reduction": as_float(grid, "candidate_reduction") if grid else "",
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "can_claim_expanded_cpu_smoke_candidate_reduction": bool(as_float(grid, "candidate_reduction") > 0 and variant_result.get("retained_by_method")),
        "can_claim_expanded_cpu_smoke_llm_student_causal_effect": bool(causal),
        "can_claim_expanded_cpu_smoke_metric_improvement": improvement,
        "expansion_to_80_ready": bool(readiness.get("expansion_to_80_ready")),
        "blockers": sorted(set(blockers)),
        "recommended_next_action": readiness.get("recommended_next_action", ""),
    }
    (output_dir / "stage28_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    write_report(output_dir, dashboard)


def prepare_packed_data(selected: List[Dict[str, object]], data_root: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    packed_dir = output_dir / "packed_items"
    if packed_dir.exists():
        shutil.rmtree(packed_dir)
    packed_dir.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, object]] = []
    status_rows: List[Dict[str, object]] = []
    validation_rows: List[Dict[str, object]] = []
    for row in selected:
        try:
            item, audit = make_item(row, data_root)
            validation = validate_item(item)
            items.append(item)
            status = dict(audit)
            status["packed"] = bool(validation["valid"])
            status["error"] = ""
            status_rows.append(status)
            validation_rows.append(validation)
        except Exception as exc:  # noqa: BLE001
            status_rows.append({"pair_id": row.get("pair_id", ""), "packed": False, "error": f"{type(exc).__name__}: {exc}"})
    paths = save_items(items, packed_dir)
    manifest_rows = [{"pair_id": item.get("pair_id", ""), "path": str(path)} for item, path in zip(items, paths)]
    write_csv(output_dir / "packed_data_status.csv", status_rows)
    write_csv(output_dir / "packed_data_validation.csv", validation_rows)
    write_csv(output_dir / "packed_pair_manifest.csv", manifest_rows)
    report = [
        "# Stage 28 Packed Data",
        "",
        f"- Selected pairs: `{len(selected)}`",
        f"- Packed items written: `{len(paths)}`",
        f"- Valid packed items: `{sum(1 for row in validation_rows if row.get('valid'))}`",
        "- Required keys: `ref_points`, `src_points`, `ref_feats`, `src_feats`, `transform`.",
    ]
    (output_dir / "packed_data_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"packed_dir": packed_dir, "packed_count": len(paths), "valid_count": sum(1 for row in validation_rows if row.get("valid"))}


def compare_stage27_stage28(stage27_dir: Path, variant_result: Dict[str, object], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stage27_summary = read_csv(stage27_dir / "stage27e_fresh_comparison" / "fresh_comparison_summary.csv")
    stage28_summary = list(variant_result.get("summary_rows", []))
    rows = []
    for method28, method27 in [
        ("GeoTransformer CPU-smoke baseline", "GeoTransformer CPU-smoke baseline"),
        ("LOCAL_PROXY_ONLY", "LOCAL_PROXY_ONLY"),
        ("LLM_STUDENT_FULL_STAGE27_FIXED", "STAGE26_SELECTED"),
        ("LLM_STUDENT_FULL_GRID", "STAGE26_SELECTED"),
    ]:
        s27 = by_method(stage27_summary, method27)
        s28 = by_method(stage28_summary, method28)
        row = {"stage27_method": method27, "stage28_method": method28}
        for key in ["FMR", "IR", "RR", "RRE", "RTE", "candidate_reduction"]:
            row[f"stage27_{key}"] = s27.get(key, "")
            row[f"stage28_{key}"] = s28.get(key, "")
            row[f"delta_{key}"] = as_float(s28, key) - as_float(s27, key)
        rows.append(row)
    write_csv(output_dir / "stage27_vs_stage28_summary.csv", rows)
    pair_rows = list(variant_result.get("pair_metrics", []))
    write_csv(output_dir / "per_pair_delta_analysis.csv", per_pair_delta(pair_rows))
    local = by_method(stage28_summary, "LOCAL_PROXY_ONLY")
    grid = by_method(stage28_summary, "LLM_STUDENT_FULL_GRID")
    report = [
        "# Stage 28 5-vs-20 Stability",
        "",
        f"- IR improvement over LOCAL_PROXY_ONLY persists: `{as_float(grid, 'IR') > as_float(local, 'IR')}`",
        f"- RRE improvement over LOCAL_PROXY_ONLY persists: `{as_float(grid, 'RRE') < as_float(local, 'RRE')}`",
        f"- RTE degradation relative to LOCAL_PROXY_ONLY persists: `{as_float(grid, 'RTE') > as_float(local, 'RTE')}`",
        f"- RR/FMR preserved: `{as_float(grid, 'RR') >= as_float(local, 'RR') and as_float(grid, 'FMR') >= as_float(local, 'FMR')}`",
        f"- Candidate reduction positive: `{as_float(grid, 'candidate_reduction') > 0}`",
    ]
    (output_dir / "stability_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"stage27_vs_stage28_ready": True, "rows": rows}


def per_pair_delta(pair_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_pair_method: Dict[str, Dict[str, Dict[str, object]]] = {}
    for row in pair_rows:
        by_pair_method.setdefault(str(row.get("pair_id", "")), {})[str(row.get("method", ""))] = row
    out = []
    for pair_id, methods in sorted(by_pair_method.items()):
        local = methods.get("LOCAL_PROXY_ONLY", {})
        grid = methods.get("LLM_STUDENT_FULL_GRID", {})
        if not local or not grid:
            continue
        out.append(
            {
                "pair_id": pair_id,
                "delta_IR": as_float(grid, "IR") - as_float(local, "IR"),
                "delta_RRE": as_float(grid, "RRE") - as_float(local, "RRE"),
                "delta_RTE": as_float(grid, "RTE") - as_float(local, "RTE"),
                "IR_win": as_float(grid, "IR") > as_float(local, "IR"),
                "RRE_win": as_float(grid, "RRE") < as_float(local, "RRE"),
                "RTE_win": as_float(grid, "RTE") < as_float(local, "RTE"),
            }
        )
    return out


def check_80pair_readiness(output_dir: Path, selected_count: int, success_count: int, raw_ok: bool, ids_ok: bool, fresh_ok: bool, retained_ok: bool, reduction: float) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    blockers: List[str] = []
    if success_count < 15:
        blockers.append("FEWER_THAN_15_PAIRS_EVALUATED")
    if not raw_ok:
        blockers.append("RAW_SERIALIZATION_NOT_READY")
    if not ids_ok:
        blockers.append("STABLE_IDS_NOT_READY")
    if not fresh_ok:
        blockers.append("FRESH_METRICS_NOT_READY")
    if not retained_ok:
        blockers.append("RETAINED_IDS_NOT_SAVED")
    if reduction <= 0:
        blockers.append("CANDIDATE_REDUCTION_NOT_POSITIVE")
    ready = not blockers
    write_csv(
        output_dir / "expansion_to_80_readiness.csv",
        [
            {
                "selected_pair_count": selected_count,
                "successful_pair_count": success_count,
                "raw_serialization": raw_ok,
                "stable_ids": ids_ok,
                "fresh_metrics": fresh_ok,
                "retained_ids": retained_ok,
                "candidate_reduction": reduction,
                "expansion_to_80_ready": ready,
                "blockers": ";".join(blockers),
            }
        ],
    )
    next_action = "Stage 29 = expand CPU-smoke evaluation to all recovered 80 pairs." if ready else "Fix Stage 28 blockers before any 80-pair run."
    (output_dir / "expansion_to_80_plan.md").write_text(f"# Stage 28 80-Pair Readiness\n\n- Ready: `{ready}`\n- Next action: {next_action}\n", encoding="utf-8")
    return {"expansion_to_80_ready": ready, "blockers": blockers, "recommended_next_action": next_action}


def count_success(forward_result: Dict[str, object]) -> int:
    return sum(1 for row in forward_result.get("rows", []) if row.get("forward_success"))


def protected_source_diff(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "diff", "--", "GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"],
        cwd=str(repo_root),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def write_report(output_dir: Path, dashboard: Dict[str, object]) -> None:
    report = [
        "# Stage 28 Expanded 20-Pair CPU-Smoke Evaluation",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- LLM API called: `{dashboard['llm_api_called']}`",
        f"- Selected / successful / failed pairs: `{dashboard['selected_pair_count']}` / `{dashboard['successful_pair_count']}` / `{dashboard['failed_pair_count']}`",
        f"- Raw correspondence arrays saved: `{dashboard['raw_correspondence_arrays_saved']}`",
        f"- Real stable IDs created: `{dashboard['real_stable_ids_created']}`",
        f"- Fresh metric recompute available: `{dashboard['fresh_metric_recompute_available']}`",
        f"- Metric source: `{dashboard['metric_source']}`",
        f"- Candidate reduction: `{dashboard['candidate_reduction']}`",
        f"- Exact PIR available: `{dashboard['exact_pir_available']}`",
        f"- PIR_proxy used: `{dashboard['pir_proxy_used']}`",
        f"- Expanded metric improvement supported: `{dashboard['can_claim_expanded_cpu_smoke_metric_improvement']}`",
        f"- Expansion to 80 ready: `{dashboard['expansion_to_80_ready']}`",
        f"- Blockers: `{', '.join(dashboard['blockers']) or 'none'}`",
        "",
        f"Recommended next action: {dashboard['recommended_next_action']}",
    ]
    (output_dir / "stage28_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def read_csv(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def as_float(row: Dict[str, object], key: str) -> float:
    try:
        return float(row.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


if __name__ == "__main__":
    main()

