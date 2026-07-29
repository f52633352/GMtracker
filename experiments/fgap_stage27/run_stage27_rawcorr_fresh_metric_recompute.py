from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO_IMPORT_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_IMPORT_ROOT))

from experiments.fgap_stage27.fapmatcher_serialized_cpu_smoke_eval import run_variants, write_fresh_comparison  # noqa: E402
from experiments.fgap_stage27.fresh_3dmatch_metric_recompute import compute_metrics_from_npz, summarize  # noqa: E402
from experiments.fgap_stage27.geotransformer_cpu_forward_serializer import rerun_forward_serialize, write_csv  # noqa: E402
from experiments.fgap_stage27.stable_correspondence_ids import create_stable_ids  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 27 raw correspondence serialization and fresh metric recompute.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--stage20f_dir", required=True)
    parser.add_argument("--stage21_dir", required=True)
    parser.add_argument("--stage24_dir", required=True)
    parser.add_argument("--stage26_dir", required=True)
    parser.add_argument("--packed_data_dir", required=True)
    parser.add_argument("--threedmatch_manifest", required=True)
    parser.add_argument("--threedmatch_data_root", required=True)
    parser.add_argument("--rerun_cpu_forward_with_raw_serialization", action="store_true")
    parser.add_argument("--create_real_stable_ids", action="store_true")
    parser.add_argument("--build_fresh_metric_adapter", action="store_true")
    parser.add_argument("--rerun_fapmatcher_variants", action="store_true")
    parser.add_argument("--fresh_recompute_metrics", action="store_true")
    parser.add_argument("--compare_fresh_results", action="store_true")
    parser.add_argument("--check_expansion_readiness", action="store_true")
    parser.add_argument("--max_pairs", type=int, default=5)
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
    geotransformer_root = repo_root / "external" / "threedmatch_baselines" / "GeoTransformer"
    checkpoint = repo_root / "external" / "threedmatch_baselines" / "checkpoints" / "geotransformer" / "geotransformer-3dmatch.pth.tar"
    packed_data_dir = (repo_root / args.packed_data_dir).resolve()
    stage21_dir = (repo_root / args.stage21_dir).resolve()
    stage24_dir = (repo_root / args.stage24_dir).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    forward_result: Dict[str, object] = {"raw_forward_rerun": False, "raw_arrays_saved": False, "raw_dir": output_dir / "stage27a_raw_forward" / "raw_correspondences"}
    if args.rerun_cpu_forward_with_raw_serialization:
        forward_result = rerun_forward_serialize(
            repo_root,
            geotransformer_root,
            checkpoint,
            packed_data_dir,
            args.max_pairs,
            output_dir / "stage27a_raw_forward",
        )

    stable_result: Dict[str, object] = {"real_stable_ids_created": False}
    if args.create_real_stable_ids:
        stable_result = create_stable_ids(Path(forward_result["raw_dir"]), output_dir / "stage27b_stable_ids")

    adapter_result: Dict[str, object] = {"fresh_metric_recompute_available": False, "baseline_fresh_metrics": {}}
    if args.build_fresh_metric_adapter:
        adapter_result = validate_metric_adapter(Path(forward_result["raw_dir"]), stage21_dir, output_dir / "stage27c_metric_adapter")

    variant_result: Dict[str, object] = {"summary_rows": [], "pair_metrics": [], "retained_by_variant": {}}
    if args.rerun_fapmatcher_variants or args.fresh_recompute_metrics:
        variant_result = run_variants(Path(forward_result["raw_dir"]), stage24_dir, output_dir / "stage27d_variant_eval")

    comparison: Dict[str, object] = {"causal": False, "improves": False}
    if args.compare_fresh_results:
        comparison = write_fresh_comparison(variant_result, output_dir / "stage27e_fresh_comparison")

    expansion = write_expansion_readiness(
        output_dir / "stage27f_expansion_readiness",
        bool(forward_result.get("raw_arrays_saved")),
        bool(stable_result.get("real_stable_ids_created")),
        bool(adapter_result.get("fresh_metric_recompute_available")),
        bool(variant_result.get("summary_rows")),
    )

    summary_by_method = {row.get("method"): row for row in variant_result.get("summary_rows", [])}
    dashboard = {
        "protected_source_diff": protected_source_diff(repo_root),
        "llm_api_called": False,
        "raw_forward_rerun": bool(forward_result.get("raw_forward_rerun")),
        "raw_correspondence_arrays_saved": bool(forward_result.get("raw_arrays_saved")),
        "real_stable_ids_created": bool(stable_result.get("real_stable_ids_created")),
        "fresh_metric_recompute_available": bool(adapter_result.get("fresh_metric_recompute_available")),
        "metric_source": "fresh_from_actual_retained_raw_correspondence_ids" if adapter_result.get("fresh_metric_recompute_available") else "invalid_or_reference_metrics",
        "baseline_fresh_metrics": adapter_result.get("baseline_fresh_metrics", summary_by_method.get("GeoTransformer CPU-smoke baseline", {})),
        "local_proxy_fresh_metrics": summary_by_method.get("LOCAL_PROXY_ONLY", {}),
        "llm_student_fresh_metrics": summary_by_method.get("LLM_STUDENT_FULL", {}),
        "stage26_config_fresh_metrics": summary_by_method.get("STAGE26_SELECTED", {}),
        "confidence_top_p_fresh_metrics": summary_by_method.get("confidence_top_p", {}),
        "random_pruning_fresh_metrics": summary_by_method.get("random_pruning", {}),
        "candidate_reduction": summary_by_method.get("STAGE26_SELECTED", {}).get("candidate_reduction", ""),
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "retained_ids_saved": bool(variant_result.get("retained_by_variant")),
        "can_claim_llm_student_has_causal_effect": bool(comparison.get("causal")),
        "can_claim_llm_student_improves_metrics": bool(comparison.get("improves")),
        "can_claim_candidate_reduction": bool(summary_by_method.get("STAGE26_SELECTED", {}).get("candidate_reduction", 0)),
        "expansion_ready": expansion["expansion_ready"],
        "blockers": expansion["blockers"],
        "recommended_next_action": expansion["recommended_next_action"],
    }
    (output_dir / "stage27_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    write_report(output_dir, dashboard)


def validate_metric_adapter(raw_dir: Path, stage21_dir: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_rows = [compute_metrics_from_npz(path, None, use_model_transform=True) for path in sorted(raw_dir.glob("*.npz"))]
    summary = summarize(pair_rows, "GeoTransformer CPU-smoke baseline fresh")
    stage21_summary = json.loads((stage21_dir / "stage21_dashboard.json").read_text(encoding="utf-8")).get("geotransformer_baseline_metrics", {})
    delta_rows = []
    for key in ["FMR", "IR", "RR", "RRE", "RTE"]:
        try:
            delta = float(summary.get(key, 0.0)) - float(stage21_summary.get(key, 0.0))
        except (TypeError, ValueError):
            delta = ""
        delta_rows.append({"metric": key, "fresh": summary.get(key, ""), "stage21_reference": stage21_summary.get(key, ""), "delta": delta})
    write_csv(output_dir / "metric_adapter_validation.csv", delta_rows)
    report = [
        "# Stage 27 Fresh Metric Adapter",
        "",
        "- Baseline metrics recomputed from full raw correspondence sets.",
        "- GT transforms are used only for metric evaluation.",
        f"- Fresh summary: `{json.dumps(summary)}`",
    ]
    (output_dir / "metric_adapter_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"fresh_metric_recompute_available": bool(pair_rows), "baseline_fresh_metrics": summary}


def write_expansion_readiness(output_dir: Path, raw_ok: bool, ids_ok: bool, metrics_ok: bool, variants_ok: bool) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    ready = raw_ok and ids_ok and metrics_ok and variants_ok
    blockers: List[str] = []
    if not raw_ok:
        blockers.append("RAW_CORRESPONDENCE_SERIALIZATION_FAILED")
    if not ids_ok:
        blockers.append("REAL_STABLE_IDS_NOT_READY")
    if not metrics_ok:
        blockers.append("FRESH_METRIC_RECOMPUTE_FAILED")
    if not variants_ok:
        blockers.append("VARIANT_EVAL_NOT_READY")
    write_csv(
        output_dir / "expansion_readiness.csv",
        [{"raw_serialization": raw_ok, "stable_ids": ids_ok, "fresh_metrics": metrics_ok, "variant_eval": variants_ok, "expansion_ready": ready}],
    )
    next_action = "Stage 28 = expand CPU-smoke evaluation to 20 pairs or all recovered 80 pairs." if ready else "Fix raw serialization / metric adapter before expansion."
    (output_dir / "expansion_plan.md").write_text(f"# Stage 27 Expansion Readiness\n\n- Expansion ready: `{ready}`\n- Next action: {next_action}\n", encoding="utf-8")
    return {"expansion_ready": ready, "blockers": blockers, "recommended_next_action": next_action}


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
        "# Stage 27 Raw Correspondence Fresh Metric Recompute",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- LLM API called: `{dashboard['llm_api_called']}`",
        f"- Raw correspondence arrays saved: `{dashboard['raw_correspondence_arrays_saved']}`",
        f"- Real stable IDs created: `{dashboard['real_stable_ids_created']}`",
        f"- Fresh metric recompute available: `{dashboard['fresh_metric_recompute_available']}`",
        f"- Metric source: `{dashboard['metric_source']}`",
        f"- Candidate reduction: `{dashboard['candidate_reduction']}`",
        f"- Exact PIR available: `{dashboard['exact_pir_available']}`",
        f"- PIR_proxy used: `{dashboard['pir_proxy_used']}`",
        f"- LLM/Student causal effect with real IDs: `{dashboard['can_claim_llm_student_has_causal_effect']}`",
        f"- LLM/Student metric improvement: `{dashboard['can_claim_llm_student_improves_metrics']}`",
        f"- Expansion ready: `{dashboard['expansion_ready']}`",
        f"- Blockers: `{', '.join(dashboard['blockers']) or 'none'}`",
        "",
        f"Recommended next action: {dashboard['recommended_next_action']}",
    ]
    (output_dir / "stage27_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

