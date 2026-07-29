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
from experiments.fgap_stage28.expanded_fapmatcher_eval import as_float, by_method, metric_improves, retained_changed  # noqa: E402
from experiments.fgap_stage29.all_pair_selector import select_all_pairs, write_csv  # noqa: E402
from experiments.fgap_stage29.allpair_cpu_forward_serializer import rerun_allpair_forward  # noqa: E402
from experiments.fgap_stage29.allpair_fapmatcher_eval import LOCKED_STAGE28_CONFIG, run_locked_variants  # noqa: E402
from experiments.fgap_stage29.allpair_metric_recompute import write_fresh_metric_outputs  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 29 all-recovered 80-pair CPU-smoke locked-config evaluation.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--stage20f_dir", required=True)
    parser.add_argument("--stage24_dir", required=True)
    parser.add_argument("--stage27_dir", required=True)
    parser.add_argument("--stage28_dir", required=True)
    parser.add_argument("--packed_data_dir", required=True)
    parser.add_argument("--threedmatch_manifest", required=True)
    parser.add_argument("--threedmatch_data_root", required=True)
    parser.add_argument("--select_all_recovered_pairs", action="store_true")
    parser.add_argument("--prepare_packed_data", action="store_true")
    parser.add_argument("--rerun_cpu_forward_with_raw_serialization", action="store_true")
    parser.add_argument("--create_real_stable_ids", action="store_true")
    parser.add_argument("--run_locked_fapmatcher_variants", action="store_true")
    parser.add_argument("--fresh_recompute_metrics", action="store_true")
    parser.add_argument("--compare_scale_results", action="store_true")
    parser.add_argument("--classify_claims", action="store_true")
    parser.add_argument("--max_pairs", type=int, default=80)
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
    stage28_dir = (repo_root / args.stage28_dir).resolve()
    geotransformer_root = repo_root / "external" / "threedmatch_baselines" / "GeoTransformer"
    checkpoint = repo_root / "external" / "threedmatch_baselines" / "checkpoints" / "geotransformer" / "geotransformer-3dmatch.pth.tar"

    selected_result: Dict[str, object] = {"selected": [], "selected_count": 0}
    if args.select_all_recovered_pairs:
        selected_result = select_all_pairs(Path(args.threedmatch_manifest), stage28_dir, args.max_pairs, output_dir / "stage29a_pair_selection")

    packed_result: Dict[str, object] = {"packed_dir": output_dir / "stage29b_packed_data" / "packed_items", "packed_count": 0, "valid_count": 0}
    if args.prepare_packed_data:
        packed_result = prepare_packed_data(
            list(selected_result.get("selected", [])),
            Path(args.threedmatch_data_root),
            output_dir / "stage29b_packed_data",
        )

    forward_result: Dict[str, object] = {"raw_arrays_saved": False, "rows": [], "raw_dir": output_dir / "stage29c_raw_forward" / "raw_correspondences"}
    if args.rerun_cpu_forward_with_raw_serialization:
        forward_result = rerun_allpair_forward(
            repo_root,
            geotransformer_root,
            checkpoint,
            Path(packed_result["packed_dir"]).parent,
            args.max_pairs,
            output_dir / "stage29c_raw_forward",
        )

    stable_result: Dict[str, object] = {"real_stable_ids_created": False}
    if args.create_real_stable_ids:
        stable_result = create_stable_ids(Path(forward_result["raw_dir"]), output_dir / "stage29d_stable_ids")

    variant_result: Dict[str, object] = {"summary_rows": [], "pair_metrics": [], "retained_by_method": {}}
    if args.run_locked_fapmatcher_variants:
        variant_result = run_locked_variants(Path(forward_result["raw_dir"]), stage24_dir, output_dir / "stage29e_variant_eval")

    fresh_result: Dict[str, object] = {"fresh_metric_recompute_available": False}
    if args.fresh_recompute_metrics:
        fresh_result = write_fresh_metric_outputs(
            list(variant_result.get("pair_metrics", [])),
            list(variant_result.get("summary_rows", [])),
            output_dir / "stage29f_fresh_metrics",
        )

    if args.compare_scale_results:
        compare_scale(stage27_dir, stage28_dir, variant_result, output_dir / "stage29g_scale_comparison")

    summary_rows = list(variant_result.get("summary_rows", []))
    local = by_method(summary_rows, "LOCAL_PROXY_ONLY")
    locked = by_method(summary_rows, "LLM_STUDENT_LOCKED_STAGE28")
    retained_by_method = variant_result.get("retained_by_method", {})
    causal = retained_changed(retained_by_method.get("LOCAL_PROXY_ONLY", {}), retained_by_method.get("LLM_STUDENT_LOCKED_STAGE28", {}))
    improvement = bool(metric_improves(local, locked)) if local and locked else False
    claim_result = {"claim_strength": "UNSUPPORTED", "claim_rows": []}
    if args.classify_claims:
        claim_result = classify_claims(output_dir / "stage29h_claim_classification", summary_rows, causal, improvement, bool(fresh_result.get("fresh_metric_recompute_available")))

    blockers: List[str] = []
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
        "llm_student_locked_stage28_metrics": locked,
        "stage27_fixed_llm_student_metrics": by_method(summary_rows, "LLM_STUDENT_STAGE27_FIXED_DIAGNOSTIC"),
        "confidence_top_p_metrics": by_method(summary_rows, "confidence_top_p"),
        "random_pruning_metrics": by_method(summary_rows, "random_pruning"),
        "candidate_reduction": as_float(locked, "candidate_reduction") if locked else "",
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "can_claim_allpair_cpu_smoke_candidate_reduction": bool(as_float(locked, "candidate_reduction") > 0 and variant_result.get("retained_by_method")),
        "can_claim_allpair_cpu_smoke_llm_student_causal_effect": bool(causal),
        "can_claim_allpair_cpu_smoke_metric_improvement": improvement,
        "claim_strength": claim_result["claim_strength"],
        "blockers": blockers,
        "recommended_next_action": recommended_next_action(claim_result["claim_strength"], blockers),
    }
    (output_dir / "stage29_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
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
            if validation.get("valid"):
                items.append(item)
            status = dict(audit)
            status["packed"] = bool(validation.get("valid"))
            status["error"] = ""
            status_rows.append(status)
            validation_rows.append(validation)
        except Exception as exc:  # noqa: BLE001
            status_rows.append({"pair_id": row.get("pair_id", ""), "packed": False, "error": f"{type(exc).__name__}: {exc}"})
    paths = save_items(items, packed_dir)
    write_csv(output_dir / "packed_data_status.csv", status_rows)
    write_csv(output_dir / "packed_data_validation.csv", validation_rows)
    write_csv(output_dir / "packed_pair_manifest.csv", [{"pair_id": item.get("pair_id", ""), "path": str(path)} for item, path in zip(items, paths)])
    report = [
        "# Stage 29 Packed Data",
        "",
        f"- Selected pairs: `{len(selected)}`",
        f"- Packed items written: `{len(paths)}`",
        f"- Valid packed items: `{sum(1 for row in validation_rows if row.get('valid'))}`",
        "- Required keys: `ref_points`, `src_points`, `ref_feats`, `src_feats`, `transform`.",
    ]
    (output_dir / "packed_data_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"packed_dir": packed_dir, "packed_count": len(paths), "valid_count": sum(1 for row in validation_rows if row.get("valid"))}


def compare_scale(stage27_dir: Path, stage28_dir: Path, variant_result: Dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stage27 = read_csv(stage27_dir / "stage27e_fresh_comparison" / "fresh_comparison_summary.csv")
    stage28 = read_csv(stage28_dir / "stage28e_variant_eval" / "variant_summary_metrics.csv")
    stage29 = list(variant_result.get("summary_rows", []))
    mapping = [
        ("baseline", "GeoTransformer CPU-smoke baseline", "GeoTransformer CPU-smoke baseline", "GeoTransformer CPU-smoke baseline"),
        ("local_proxy", "LOCAL_PROXY_ONLY", "LOCAL_PROXY_ONLY", "LOCAL_PROXY_ONLY"),
        ("llm_student", "STAGE26_SELECTED", "LLM_STUDENT_FULL_GRID", "LLM_STUDENT_LOCKED_STAGE28"),
        ("confidence_top_p", "confidence_top_p", "confidence_top_p", "confidence_top_p"),
        ("random", "random_pruning", "random_pruning", "random_pruning"),
    ]
    rows = []
    for label, m27, m28, m29 in mapping:
        r27 = by_method(stage27, m27)
        r28 = by_method(stage28, m28)
        r29 = by_method(stage29, m29)
        row = {"label": label, "stage27_method": m27, "stage28_method": m28, "stage29_method": m29}
        for key in ["FMR", "IR", "RR", "RRE", "RTE", "candidate_reduction"]:
            row[f"stage27_{key}"] = r27.get(key, "")
            row[f"stage28_{key}"] = r28.get(key, "")
            row[f"stage29_{key}"] = r29.get(key, "")
        rows.append(row)
    write_csv(output_dir / "stage27_stage28_stage29_summary.csv", rows)
    pair_rows = list(variant_result.get("pair_metrics", []))
    write_csv(output_dir / "per_pair_delta_analysis.csv", per_pair_delta(pair_rows))
    local = by_method(stage29, "LOCAL_PROXY_ONLY")
    locked = by_method(stage29, "LLM_STUDENT_LOCKED_STAGE28")
    confidence = by_method(stage29, "confidence_top_p")
    random = by_method(stage29, "random_pruning")
    report = [
        "# Stage 29 Scale Stability",
        "",
        f"- IR improvement over LOCAL_PROXY_ONLY persists: `{as_float(locked, 'IR') > as_float(local, 'IR')}`",
        f"- RR/FMR preserved: `{as_float(locked, 'RR') >= as_float(local, 'RR') and as_float(locked, 'FMR') >= as_float(local, 'FMR')}`",
        f"- Candidate reduction positive: `{as_float(locked, 'candidate_reduction') > 0}`",
        f"- RRE degradation relative to LOCAL_PROXY_ONLY: `{as_float(locked, 'RRE') > as_float(local, 'RRE')}`",
        f"- RTE degradation relative to LOCAL_PROXY_ONLY: `{as_float(locked, 'RTE') > as_float(local, 'RTE')}`",
        f"- Confidence top-p beats locked method on IR: `{as_float(confidence, 'IR') > as_float(locked, 'IR')}`",
        f"- Random beats locked method on RTE: `{as_float(random, 'RTE') < as_float(locked, 'RTE')}`",
    ]
    (output_dir / "stability_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def per_pair_delta(pair_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_pair: Dict[str, Dict[str, Dict[str, object]]] = {}
    for row in pair_rows:
        by_pair.setdefault(str(row.get("pair_id", "")), {})[str(row.get("method", ""))] = row
    out = []
    for pair_id, methods in sorted(by_pair.items()):
        local = methods.get("LOCAL_PROXY_ONLY", {})
        locked = methods.get("LLM_STUDENT_LOCKED_STAGE28", {})
        if not local or not locked:
            continue
        out.append(
            {
                "pair_id": pair_id,
                "delta_IR": as_float(locked, "IR") - as_float(local, "IR"),
                "delta_RRE": as_float(locked, "RRE") - as_float(local, "RRE"),
                "delta_RTE": as_float(locked, "RTE") - as_float(local, "RTE"),
                "IR_win": as_float(locked, "IR") > as_float(local, "IR"),
                "RRE_win": as_float(locked, "RRE") < as_float(local, "RRE"),
                "RTE_win": as_float(locked, "RTE") < as_float(local, "RTE"),
            }
        )
    return out


def classify_claims(output_dir: Path, summary_rows: List[Dict[str, object]], causal: bool, improves: bool, fresh_ok: bool) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    local = by_method(summary_rows, "LOCAL_PROXY_ONLY")
    locked = by_method(summary_rows, "LLM_STUDENT_LOCKED_STAGE28")
    reduction = as_float(locked, "candidate_reduction") > 0
    preserves = as_float(locked, "FMR") >= as_float(local, "FMR") and as_float(locked, "RR") >= as_float(local, "RR")
    meaningful = (as_float(locked, "IR") > as_float(local, "IR")) or (as_float(locked, "RRE") < as_float(local, "RRE")) or (as_float(locked, "RTE") < as_float(local, "RTE"))
    if not fresh_ok:
        strength = "UNSUPPORTED"
    elif reduction and preserves and meaningful:
        strength = "STRONG_CPU_SMOKE"
    elif reduction and improves:
        strength = "MIXED_CPU_SMOKE"
    elif reduction:
        strength = "REDUCTION_ONLY_CPU_SMOKE"
    else:
        strength = "UNSUPPORTED"
    rows = [
        {"claim": "official_geotransformer_benchmark", "supported": False, "reason": "CPU-smoke adapter path only"},
        {"claim": "official_3dmatch_benchmark", "supported": False, "reason": "CPU-smoke local recovered pairs only"},
        {"claim": "candidate_reduction", "supported": reduction and fresh_ok, "reason": "positive reduction from retained raw correspondence IDs"},
        {"claim": "llm_student_causal_effect", "supported": causal and fresh_ok, "reason": "retained IDs differ from local proxy"},
        {"claim": "metric_improvement", "supported": improves and fresh_ok, "reason": "fresh metrics compared against LOCAL_PROXY_ONLY"},
        {"claim": "claim_strength", "supported": strength, "reason": "conservative CPU-smoke classification"},
    ]
    write_csv(output_dir / "claim_matrix.csv", rows)
    report = [
        "# Stage 29 Claim Classification",
        "",
        f"- Claim strength: `{strength}`",
        "- Official GeoTransformer / official 3DMatch / original-paper reproduction claims are not allowed from this stage.",
        "- All allowed claims are CPU-smoke only.",
    ]
    (output_dir / "claim_classification_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"claim_strength": strength, "claim_rows": rows}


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


def count_success(forward_result: Dict[str, object]) -> int:
    return sum(1 for row in forward_result.get("rows", []) if row.get("forward_success"))


def recommended_next_action(claim_strength: str, blockers: List[str]) -> str:
    if blockers:
        return "Fix Stage 29 blockers before any claim update."
    if claim_strength in {"STRONG_CPU_SMOKE", "MIXED_CPU_SMOKE"}:
        return "Prepare final CPU-smoke 3DMatch result table with caveats, or next resolve official CUDA/PIR if stronger claims are needed."
    if claim_strength == "REDUCTION_ONLY_CPU_SMOKE":
        return "Report candidate reduction only, or investigate metric trade-offs before further scaling."
    return "Do not make metric claims; inspect retained-set and metric adapter artifacts."


def write_report(output_dir: Path, dashboard: Dict[str, object]) -> None:
    report = [
        "# Stage 29 All-Recovered CPU-Smoke Locked Evaluation",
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
        f"- All-pair metric improvement supported: `{dashboard['can_claim_allpair_cpu_smoke_metric_improvement']}`",
        f"- Claim strength: `{dashboard['claim_strength']}`",
        f"- Blockers: `{', '.join(dashboard['blockers']) or 'none'}`",
        "",
        f"Recommended next action: {dashboard['recommended_next_action']}",
    ]
    (output_dir / "stage29_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def read_csv(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    main()

