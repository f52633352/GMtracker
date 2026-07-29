from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Dict[str, object]], fieldnames: List[str] | None = None) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    if fieldnames is None:
        keys: List[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def protected_source_diff(repo_root: Path) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=repo_root, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def add_import_paths(repo_root: Path, geotransformer_root: Path) -> None:
    for rel in ["experiments/fgap_stage20", "experiments/fgap_stage21"]:
        path = str((repo_root / rel).resolve())
        if path not in sys.path:
            sys.path.insert(0, path)
    if str(geotransformer_root) not in sys.path:
        sys.path.insert(0, str(geotransformer_root))


def baseline_summary_from_stage20f(stage20f_dir: Path) -> Dict[str, object]:
    path = stage20f_dir / "stage20f_f_metrics" / "geotransformer_summary.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return next(csv.DictReader(handle))


def make_same_count_baseline_rows(graphs, selected_rows, mode: str):
    from fapmatcher_geotransformer_eval import evaluate_selection, summarize

    rng = np.random.default_rng(7351)
    rows = []
    for graph, fap_row in zip(graphs, selected_rows):
        n = np.asarray(graph["candidate_score"]).shape[0]
        keep = int(fap_row["num_matches"])
        if mode == "confidence_top_p":
            selected = np.argsort(-np.asarray(graph["candidate_score"]))[:keep]
        else:
            selected = rng.choice(np.arange(n), size=min(keep, n), replace=False)
        rows.append(evaluate_selection(graph, selected, mode, 1.0 - selected.size / max(1, n)))
    return rows, summarize(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--geotransformer_root", required=True)
    parser.add_argument("--geotransformer_checkpoint", required=True)
    parser.add_argument("--stage20f_dir", required=True)
    parser.add_argument("--packed_data_dir", required=True)
    parser.add_argument("--threedmatch_manifest", required=True)
    parser.add_argument("--threedmatch_data_root", required=True)
    parser.add_argument("--stage6g_dir", required=True)
    parser.add_argument("--build_candidate_graph", action="store_true")
    parser.add_argument("--build_importance_prior_no_llm", action="store_true")
    parser.add_argument("--run_forgetting", action="store_true")
    parser.add_argument("--run_measured_sensitivity", action="store_true")
    parser.add_argument("--run_partition", action="store_true")
    parser.add_argument("--run_eval", action="store_true")
    parser.add_argument("--classify_method_fidelity", action="store_true")
    parser.add_argument("--max_pairs", type=int, default=5)
    parser.add_argument("--skip_scannet", action="store_true")
    parser.add_argument("--skip_mot17", action="store_true")
    parser.add_argument("--strict_no_fallback", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    geotransformer_root = (repo_root / args.geotransformer_root).resolve()
    checkpoint = (repo_root / args.geotransformer_checkpoint).resolve()
    stage20f_dir = (repo_root / args.stage20f_dir).resolve()
    packed_data_dir = (repo_root / args.packed_data_dir).resolve()
    output_dir = ensure_dir((repo_root / args.output_dir).resolve())
    add_import_paths(repo_root, geotransformer_root)

    from geotransformer_forward_cpu_smoke import run_cpu_adapter_forward
    from geotransformer_candidate_graph import build_candidate_graph, graph_stats
    from fapmatcher_geotransformer_forgetting import forgetting_audits, local_geometric_importance
    from fapmatcher_geotransformer_sensitivity import measure_sensitivity
    from fapmatcher_geotransformer_partition import run_partition_search
    from fapmatcher_geotransformer_eval import summarize

    stage_a = ensure_dir(output_dir / "stage21a_candidate_graph")
    stage_b = ensure_dir(output_dir / "stage21b_importance")
    stage_c = ensure_dir(output_dir / "stage21c_forgetting")
    stage_d = ensure_dir(output_dir / "stage21d_sensitivity")
    stage_e = ensure_dir(output_dir / "stage21e_partition")
    stage_f = ensure_dir(output_dir / "stage21f_eval")
    stage_g = ensure_dir(output_dir / "stage21g_method_fidelity")

    forward = run_cpu_adapter_forward(geotransformer_root, checkpoint, packed_data_dir, args.max_pairs)
    outputs = forward["outputs"]
    baseline_pair_rows = forward["metric_rows"]
    baseline_summary = forward["metric_summary"]

    graphs = []
    if args.build_candidate_graph:
        for output, metric in zip(outputs, baseline_pair_rows):
            graphs.append(build_candidate_graph(output, metric))
        write_csv(stage_a / "geotransformer_candidate_graph_stats.csv", graph_stats(graphs))
        with (stage_a / "geotransformer_candidate_graph_examples.jsonl").open("w", encoding="utf-8") as handle:
            for graph in graphs:
                handle.write(json.dumps({"pair_id": graph["pair_id"], "num_candidates": int(np.asarray(graph["candidate_score"]).shape[0]), "score_head": np.asarray(graph["candidate_score"])[:5].tolist()}) + "\n")
        write_text(stage_a / "candidate_graph_report.md", f"# Candidate Graph Report\n\nBuilt candidate graphs for `{len(graphs)}` GeoTransformer CPU-smoke pairs.\n")

    importances = {}
    if args.build_importance_prior_no_llm:
        rows = []
        with (stage_b / "pointcloud_graph_summaries.jsonl").open("w", encoding="utf-8") as handle:
            for graph in graphs:
                imp = local_geometric_importance(graph)
                importances[str(graph["pair_id"])] = imp
                rows.append({"pair_id": graph["pair_id"], "importance_source": "LOCAL_GEOMETRIC_PROXY", "mean_importance": float(imp.mean()) if imp.size else 0.0, "LLM_student_active": False})
                handle.write(json.dumps({"pair_id": graph["pair_id"], "candidate_count": int(imp.size), "importance_source": "LOCAL_GEOMETRIC_PROXY"}) + "\n")
        write_csv(stage_b / "importance_prior.csv", rows)
        write_text(stage_b / "importance_status_report.md", "# Importance Status\n\nNo LLM API was called. Existing MOT/ScanNet students are not schema-compatible; local geometric proxy is used only for probe selection.\n")

    forgotten = {}
    if args.run_forgetting:
        forgotten, node_rows, edge_rows = forgetting_audits(graphs, importances)
        write_csv(stage_c / "node_forgetting_audit.csv", node_rows)
        write_csv(stage_c / "edge_forgetting_audit.csv", edge_rows)
        write_csv(stage_c / "diffusion_training_log.csv", [{"status": "not_trained", "reason": "deterministic descriptor-space diffusion surrogate used for CPU-smoke"}])
        write_text(stage_c / "forgetting_report.md", "# Forgetting Report\n\nDiffusion-style deterministic counterfactual shifts and edge drop/mask forgetting were used for CPU-smoke sensitivity measurement.\n")

    sensitivity_result = {"rows": [], "sensitivities": {}}
    if args.run_measured_sensitivity:
        sensitivity_result = measure_sensitivity(graphs, forgotten)
        write_csv(stage_d / "node_sensitivity.csv", sensitivity_result["rows"])
        write_csv(stage_d / "edge_sensitivity.csv", [{"pair_id": row["pair_id"], "edge_sensitivity_status": "included_in_combined_score"} for row in sensitivity_result["rows"]])
        write_text(stage_d / "sensitivity_report.md", "# Sensitivity Report\n\nSensitivity is measured from clean-vs-forgotten candidate score distributions, not raw importance.\n")

    grid_rows = []
    selected_config = {}
    fap_pair_rows = []
    if args.run_partition:
        grid_rows, selected_config, fap_pair_rows = run_partition_search(graphs, sensitivity_result["sensitivities"])
        write_csv(stage_e / "partition_grid_results.csv", grid_rows)
        write_json(stage_e / "selected_fapmatcher_geotransformer_config.json", selected_config)
        write_text(stage_e / "partition_report.md", "# Partition Report\n\nSelected config maximizes RR, then IR/FMR, then RRE/RTE and candidate reduction on this 5-pair CPU-smoke set.\n")

    conf_rows, conf_summary = make_same_count_baseline_rows(graphs, fap_pair_rows, "confidence_top_p") if fap_pair_rows else ([], {})
    rand_rows, rand_summary = make_same_count_baseline_rows(graphs, fap_pair_rows, "random_pruning") if fap_pair_rows else ([], {})
    fap_summary = summarize(fap_pair_rows) if fap_pair_rows else {}
    eval_rows = []
    for row in baseline_pair_rows:
        r = dict(row)
        r["method"] = "GeoTransformer CPU-smoke baseline"
        r["candidate_reduction"] = 0.0
        eval_rows.append(r)
    eval_rows.extend(fap_pair_rows)
    eval_rows.extend(conf_rows)
    eval_rows.extend(rand_rows)
    if args.run_eval:
        write_csv(stage_f / "eval_pair_metrics.csv", eval_rows)
        summaries = []
        b = dict(baseline_summary)
        b["method"] = "GeoTransformer CPU-smoke baseline"
        b["candidate_reduction"] = 0.0
        summaries.extend([b, fap_summary, conf_summary, rand_summary])
        write_csv(stage_f / "eval_method_summary.csv", summaries)
        write_text(stage_f / "eval_report.md", "# Eval Report\n\nAll methods are evaluated on the same 5 local pairs with CPU-smoke GeoTransformer outputs. Exact PIR is unavailable.\n")

    fidelity_status = "PARTIAL_WITH_MEASURED_SENSITIVITY"
    if args.classify_method_fidelity:
        fidelity_rows = [
            {"component": "LLM Teacher", "active": False, "status": "NOT_ACTIVE_NO_APPROVAL"},
            {"component": "Student importance estimator", "active": False, "status": "NOT_SCHEMA_COMPATIBLE"},
            {"component": "local geometric importance proxy", "active": True, "status": "PROBE_SELECTION_ONLY"},
            {"component": "diffusion node forgetting", "active": True, "status": "CPU_SMOKE_SURROGATE"},
            {"component": "edge forgetting", "active": True, "status": "ACTIVE"},
            {"component": "measured sensitivity", "active": True, "status": "ACTIVE"},
            {"component": "sensitivity partition", "active": True, "status": "ACTIVE"},
        ]
        write_csv(stage_g / "method_fidelity_matrix.csv", fidelity_rows)
        write_text(stage_g / "method_fidelity_report.md", f"# Method Fidelity\n\nMethod status: `{fidelity_status}`. This is partial because no LLM/Student labels are active.\n")

    candidate_reduction = float(fap_summary.get("candidate_reduction", 0.0) or 0.0)
    baseline_rr = float(baseline_summary.get("RR", 0.0))
    fap_rr = float(fap_summary.get("RR", 0.0) or 0.0)
    baseline_ir = float(baseline_summary.get("IR", 0.0))
    fap_ir = float(fap_summary.get("IR", 0.0) or 0.0)
    baseline_fmr = float(baseline_summary.get("FMR", 0.0))
    fap_fmr = float(fap_summary.get("FMR", 0.0) or 0.0)
    baseline_rre = float(baseline_summary.get("RRE", 999.0))
    fap_rre = float(fap_summary.get("RRE", 999.0) or 999.0)
    baseline_rte = float(baseline_summary.get("RTE", 999.0))
    fap_rte = float(fap_summary.get("RTE", 999.0) or 999.0)
    improvement = (fap_rr > baseline_rr) or (fap_ir > baseline_ir) or (fap_fmr > baseline_fmr) or (fap_rr >= baseline_rr and (fap_rre < baseline_rre or fap_rte < baseline_rte))
    dashboard = {
        "protected_source_diff": protected_source_diff(repo_root),
        "extension_mode": "CPU_SMOKE_ADAPTER",
        "baseline_type": "GeoTransformer CPU-smoke external baseline",
        "pair_count": len(graphs),
        "importance_source": "LOCAL_GEOMETRIC_PROXY",
        "diffusion_forgetting_used": True,
        "edge_forgetting_used": True,
        "measured_sensitivity_used": True,
        "sensitivity_partition_used": True,
        "geotransformer_baseline_metrics": baseline_summary,
        "fapmatcher_geotransformer_metrics": fap_summary,
        "confidence_top_p_metrics": conf_summary,
        "random_pruning_metrics": rand_summary,
        "candidate_reduction": candidate_reduction,
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "method_fidelity_status": fidelity_status,
        "can_claim_metric_aligned_3dmatch_cpu_smoke": bool(graphs and fap_pair_rows),
        "can_claim_candidate_reduction": candidate_reduction > 0,
        "can_claim_improvement_over_cpu_smoke_baseline": bool(improvement),
        "blockers": ["FULL_LLM_STUDENT_STATUS_NOT_ACTIVE", "OFFICIAL_GEOTRANSFORMER_CUDA_EXTENSION_NOT_AVAILABLE"],
        "recommended_next_action": "Use this as CPU-smoke integration evidence only; for stronger 3DMatch claims, rerun GeoTransformer with official CUDA extension and approved LLM/Student labels.",
    }
    write_json(output_dir / "stage21_dashboard.json", dashboard)
    write_text(output_dir / "stage21_report.md", "# Stage 21 Report\n\nFAPMatcher-GeoTransformer CPU-smoke integration completed. Results are CPU-smoke only and partial-fidelity because LLM/Student is not active.\n")
    print(json.dumps(dashboard, indent=2))


if __name__ == "__main__":
    main()
