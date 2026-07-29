import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage1.forgetting_probe import (
    compute_probe_metrics,
    perturb_node_features,
    run_clean_baseline,
)
from experiments.fgap_stage1.sensitivity_metrics import (
    add_composite_sensitivity,
    diagnostic_for_group,
    has_nan_inf,
    matching_accuracy,
)
from experiments.fgap_stage1.synthetic_smoke import make_synthetic_case


BASELINE_COLUMNS = [
    "case_id",
    "seed",
    "mode",
    "n_src",
    "n_tgt",
    "checkpoint_mode",
    "use_reranking",
    "solver_status",
    "solver_time_ms",
    "clean_accuracy",
    "score_map_min",
    "score_map_max",
    "score_map_mean",
    "has_nan",
    "has_inf",
]

NODE_COLUMNS = [
    "case_id",
    "seed",
    "mode",
    "n_src",
    "n_tgt",
    "side",
    "node_idx",
    "operator",
    "sigma",
    "sensitivity_score",
    "score_l1",
    "score_l2",
    "row_js_divergence",
    "global_js_divergence",
    "assignment_changed_frac",
    "accuracy_clean",
    "accuracy_perturbed",
    "accuracy_delta",
    "solver_status",
    "solver_time_ms",
    "has_nan",
    "has_inf",
]

DIAG_COLUMNS = [
    "case_id",
    "seed",
    "mode",
    "side",
    "operator",
    "n_nodes",
    "k",
    "sensitivity_std",
    "topk_mean_sensitivity",
    "bottomk_mean_sensitivity",
    "topk_mean_score_l1",
    "bottomk_mean_score_l1",
    "topk_mean_row_js",
    "bottomk_mean_row_js",
    "topk_mean_assignment_changed_frac",
    "bottomk_mean_assignment_changed_frac",
    "topk_mean_accuracy_delta",
    "bottomk_mean_accuracy_delta",
    "spearman_sensitivity_vs_accuracy_delta",
    "warning",
]


def _case_id(seed: int, mode: str, n: int, use_reranking: bool) -> str:
    return f"seed{seed}_{mode}_n{n}_rerank{int(use_reranking)}"


def _float_or_nan(value) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _write_csv(path: str, columns: List[str], rows: List[Dict[str, object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _baseline_row(case_id: str, seed: int, mode: str, n: int, use_reranking: bool, baseline) -> Dict[str, object]:
    graphpack = baseline.graphpack
    arrays = [baseline.score_map]
    if graphpack is not None:
        arrays.extend([graphpack.B_raw, graphpack.B_solver, graphpack.qp_matrix])
    has_nan, has_inf = has_nan_inf(*arrays)
    checkpoint_mode = graphpack.metadata.get("checkpoint_mode", "unknown") if graphpack else "unknown"
    return {
        "case_id": case_id,
        "seed": seed,
        "mode": mode,
        "n_src": n,
        "n_tgt": n,
        "checkpoint_mode": checkpoint_mode,
        "use_reranking": bool(use_reranking),
        "solver_status": baseline.solver_status,
        "solver_time_ms": float(baseline.solver_time_ms),
        "clean_accuracy": float("nan"),
        "score_map_min": float(np.min(baseline.score_map)),
        "score_map_max": float(np.max(baseline.score_map)),
        "score_map_mean": float(np.mean(baseline.score_map)),
        "has_nan": has_nan,
        "has_inf": has_inf,
    }


def _failure_node_row(
    case_id: str,
    seed: int,
    mode: str,
    n: int,
    side: str,
    node_idx: int,
    operator: str,
    sigma,
    accuracy_clean: float,
    exc: Exception,
) -> Dict[str, object]:
    return {
        "case_id": case_id,
        "seed": seed,
        "mode": mode,
        "n_src": n,
        "n_tgt": n,
        "side": side,
        "node_idx": node_idx,
        "operator": operator,
        "sigma": sigma if operator == "gaussian_noise" else "",
        "sensitivity_score": float("nan"),
        "score_l1": float("nan"),
        "score_l2": float("nan"),
        "row_js_divergence": float("nan"),
        "global_js_divergence": float("nan"),
        "assignment_changed_frac": float("nan"),
        "accuracy_clean": accuracy_clean,
        "accuracy_perturbed": float("nan"),
        "accuracy_delta": float("nan"),
        "solver_status": f"failed:{type(exc).__name__}",
        "solver_time_ms": float("nan"),
        "has_nan": True,
        "has_inf": False,
    }


def _run_case(
    seed: int,
    mode: str,
    n: int,
    operators: List[str],
    checkpoint_dir: str,
    use_reranking: bool,
    sigma: float,
    save_probe_graphpacks: bool,
    graphpack_dir: str,
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
    cid = _case_id(seed, mode, n, use_reranking)
    src, tgt, gt_perm, _ = make_synthetic_case(n=n, seed=seed, mode=mode)
    baseline = run_clean_baseline(src, tgt, checkpoint_dir=checkpoint_dir, use_reranking=use_reranking)
    clean_accuracy = matching_accuracy(baseline.assignment, gt_perm)
    baseline_row = _baseline_row(cid, seed, mode, n, use_reranking, baseline)
    baseline_row["clean_accuracy"] = clean_accuracy

    node_rows: List[Dict[str, object]] = []
    grouped: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    for operator in operators:
        for side in ("src", "tgt"):
            node_count = src.shape[0] if side == "src" else tgt.shape[0]
            for node_idx in range(node_count):
                try:
                    perturbation = perturb_node_features(
                        src,
                        tgt,
                        side=side,
                        node_idx=node_idx,
                        operator=operator,
                        case_seed=seed,
                        sigma=sigma,
                    )
                    perturbed = run_clean_baseline(
                        perturbation.src_features,
                        perturbation.tgt_features,
                        checkpoint_dir=checkpoint_dir,
                        use_reranking=use_reranking,
                    )
                    metrics = compute_probe_metrics(baseline, perturbed, gt_perm)
                    row = {
                        "case_id": cid,
                        "seed": seed,
                        "mode": mode,
                        "n_src": n,
                        "n_tgt": n,
                        "side": side,
                        "node_idx": node_idx,
                        "operator": operator,
                        "sigma": sigma if operator == "gaussian_noise" else "",
                        "sensitivity_score": 0.0,
                        **metrics,
                    }
                    if save_probe_graphpacks and perturbed.graphpack is not None:
                        os.makedirs(graphpack_dir, exist_ok=True)
                        gp_name = f"{cid}_{side}{node_idx}_{operator}.npz"
                        np.savez_compressed(os.path.join(graphpack_dir, gp_name), **perturbed.graphpack.to_npz_dict())
                except Exception as exc:
                    row = _failure_node_row(cid, seed, mode, n, side, node_idx, operator, sigma, clean_accuracy, exc)
                node_rows.append(row)
                if not str(row["solver_status"]).startswith("failed:"):
                    grouped[(side, operator)].append(row)

    diagnostics = []
    for (side, operator), rows in grouped.items():
        add_composite_sensitivity(rows)
        diagnostics.append(diagnostic_for_group(rows, cid, seed, mode, side, operator))
    return baseline_row, node_rows, diagnostics


def _mean(values: List[float]) -> float:
    finite = [value for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def _summarize(
    baseline_rows: List[Dict[str, object]],
    node_rows: List[Dict[str, object]],
    diagnostic_rows: List[Dict[str, object]],
) -> Dict[str, object]:
    baseline_by_mode = defaultdict(list)
    for row in baseline_rows:
        baseline_by_mode[row["mode"]].append(float(row["clean_accuracy"]))

    diag_grouped = defaultdict(list)
    for row in diagnostic_rows:
        diag_grouped[(row["mode"], row["operator"], row["side"])].append(row)

    average_sensitivity_std = {}
    average_top_bottom_gaps = {}
    for key, rows in sorted(diag_grouped.items()):
        label = f"{key[0]}_{key[1]}_{key[2]}"
        average_sensitivity_std[label] = _mean([float(row["sensitivity_std"]) for row in rows])
        average_top_bottom_gaps[label] = {
            "sensitivity": _mean([float(row["topk_mean_sensitivity"]) - float(row["bottomk_mean_sensitivity"]) for row in rows]),
            "score_l1": _mean([float(row["topk_mean_score_l1"]) - float(row["bottomk_mean_score_l1"]) for row in rows]),
            "row_js": _mean([float(row["topk_mean_row_js"]) - float(row["bottomk_mean_row_js"]) for row in rows]),
            "assignment_changed_frac": _mean(
                [
                    float(row["topk_mean_assignment_changed_frac"]) - float(row["bottomk_mean_assignment_changed_frac"])
                    for row in rows
                ]
            ),
            "accuracy_delta": _mean(
                [float(row["topk_mean_accuracy_delta"]) - float(row["bottomk_mean_accuracy_delta"]) for row in rows]
            ),
        }

    warnings = []
    if any(row["mode"] == "easy" and float(row["clean_accuracy"]) < 0.80 for row in baseline_rows):
        warnings.append("baseline_easy_accuracy_below_0.80")
    if diagnostic_rows and all(float(row["sensitivity_std"]) <= 1e-12 for row in diagnostic_rows):
        warnings.append("all_sensitivity_scores_constant")
    warnings.extend([row["warning"] for row in diagnostic_rows if row.get("warning")])

    solver_counts = Counter(str(row["solver_status"]) for row in baseline_rows)
    solver_counts.update(str(row["solver_status"]) for row in node_rows)

    return {
        "number_of_cases": len(baseline_rows),
        "number_of_perturbation_runs": len(node_rows),
        "average_baseline_accuracy_by_mode": {
            mode: _mean(values)
            for mode, values in sorted(baseline_by_mode.items())
        },
        "average_sensitivity_std_by_mode_operator_side": average_sensitivity_std,
        "average_top_bottom_gaps_by_mode_operator_side": average_top_bottom_gaps,
        "solver_status_counts": dict(sorted(solver_counts.items())),
        "nan_count": sum(bool(row["has_nan"]) for row in baseline_rows + node_rows),
        "inf_count": sum(bool(row["has_inf"]) for row in baseline_rows + node_rows),
        "warnings": sorted(set(warning for warning in warnings if warning)),
    }


def _write_readme(path: str, summary: Dict[str, object], checkpoint_dir: str, use_reranking: bool) -> None:
    lines = [
        "# Stage 1B Node Forgetting Probe Results",
        "",
        "Stage 1B perturbed one source or target node feature at a time on deterministic synthetic cases, reran the Stage 1A `run_graphnet_debug` adapter, and measured output sensitivity from score-map and assignment changes.",
        "",
        "Original GMTracker source files were not modified. The probe uses `experiments/fgap_stage1/gmtracker_debug_adapter.py`.",
        f"Checkpoint directory: {checkpoint_dir or 'none'}.",
        f"Cross-graph mode: {'checkpoint if params.pt exists' if checkpoint_dir else 'identity_cross_graph_no_checkpoint'}.",
        f"Reranking enabled: {bool(use_reranking)}.",
        "",
        "## Solver Status Counts",
        "",
        "| status | count |",
        "| --- | ---: |",
    ]
    for status, count in summary["solver_status_counts"].items():
        lines.append(f"| {status} | {count} |")
    lines.extend(["", "## Baseline Accuracy", "", "| mode | accuracy |", "| --- | ---: |"])
    for mode, accuracy in summary["average_baseline_accuracy_by_mode"].items():
        lines.append(f"| {mode} | {accuracy:.4f} |")
    lines.extend(["", "## Sensitivity Diagnostics", "", "| mode/operator/side | sensitivity std | score L1 top-bottom gap | accuracy-delta top-bottom gap |", "| --- | ---: | ---: | ---: |"])
    for key, value in summary["average_sensitivity_std_by_mode_operator_side"].items():
        gaps = summary["average_top_bottom_gaps_by_mode_operator_side"].get(key, {})
        lines.append(
            f"| {key} | {value:.6f} | {gaps.get('score_l1', math.nan):.6f} | {gaps.get('accuracy_delta', math.nan):.6f} |"
        )
    lines.extend(["", "## Warnings And Limitations", ""])
    if summary["warnings"]:
        for warning in summary["warnings"]:
            lines.append(f"- {warning}")
    else:
        lines.append("No warnings.")
    if any(status == "cpu_scs_fallback" for status in summary["solver_status_counts"]):
        lines.append("- CPU SCS fallback was used and recorded explicitly.")
    lines.extend(
        [
            f"- NaN count: {summary['nan_count']}.",
            f"- Inf count: {summary['inf_count']}.",
            "- These probes do not use ground truth to choose perturbations; accuracy deltas are diagnostics only.",
            "",
            "## Stage 1C Readiness",
            "",
            "Stage 1C candidate pruning is ready to start if baseline accuracy is acceptable, perturbation runs did not produce NaN/Inf, and at least some case/operator/side groups have non-constant sensitivity.",
            "",
        ]
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def main(argv: Iterable[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1B node-level forgetting probes on Stage 1A GraphPack adapter.")
    parser.add_argument("--quick", action="store_true", help="Run quick defaults: modes easy/ambiguous, n=4, seed=0, mean_mask/gaussian_noise.")
    parser.add_argument("--modes", nargs="+", default=["easy", "ambiguous"])
    parser.add_argument("--n_values", nargs="+", type=int, default=[4, 6])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--operators", nargs="+", default=["mean_mask", "gaussian_noise", "zero_mask"])
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--use_reranking", action="store_true")
    parser.add_argument("--output_dir", default="outputs/fgap_stage1b")
    parser.add_argument("--sigma", type=float, default=0.25)
    parser.add_argument("--save_probe_graphpacks", action="store_true")
    args = parser.parse_args(argv)

    modes = ["easy", "ambiguous"] if args.quick else args.modes
    n_values = [4] if args.quick else args.n_values
    seeds = [0] if args.quick else args.seeds
    operators = ["mean_mask", "gaussian_noise"] if args.quick else args.operators

    os.makedirs(args.output_dir, exist_ok=True)
    graphpack_dir = os.path.join(args.output_dir, "probe_graphpacks")

    baseline_rows: List[Dict[str, object]] = []
    node_rows: List[Dict[str, object]] = []
    diagnostic_rows: List[Dict[str, object]] = []

    for seed in seeds:
        for mode in modes:
            for n in n_values:
                baseline_row, case_node_rows, case_diag_rows = _run_case(
                    seed=seed,
                    mode=mode,
                    n=n,
                    operators=operators,
                    checkpoint_dir=args.checkpoint_dir,
                    use_reranking=args.use_reranking,
                    sigma=args.sigma,
                    save_probe_graphpacks=args.save_probe_graphpacks,
                    graphpack_dir=graphpack_dir,
                )
                baseline_rows.append(baseline_row)
                node_rows.extend(case_node_rows)
                diagnostic_rows.extend(case_diag_rows)

    summary = _summarize(baseline_rows, node_rows, diagnostic_rows)
    _write_csv(os.path.join(args.output_dir, "baseline_summary.csv"), BASELINE_COLUMNS, baseline_rows)
    _write_csv(os.path.join(args.output_dir, "node_sensitivity.csv"), NODE_COLUMNS, node_rows)
    _write_csv(os.path.join(args.output_dir, "sensitivity_diagnostics.csv"), DIAG_COLUMNS, diagnostic_rows)
    with open(os.path.join(args.output_dir, "stage1b_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(
            _json_safe({
                "baseline_rows": baseline_rows,
                "node_rows": node_rows,
                "diagnostic_rows": diagnostic_rows,
                "summary": summary,
            }),
            handle,
            indent=2,
            allow_nan=False,
        )
    _write_readme(os.path.join(args.output_dir, "README_results.md"), summary, args.checkpoint_dir, args.use_reranking)

    print(f"Wrote Stage 1B outputs to {args.output_dir}")
    print(json.dumps(summary, indent=2, allow_nan=True))
    if any(status == "cpu_scs_fallback" for status in summary["solver_status_counts"]):
        print("NOTE: CPU SCS fallback was used for at least one baseline or perturbation run.")
    if summary["warnings"]:
        print("WARNINGS: " + "; ".join(summary["warnings"]))
    return 0 if summary["nan_count"] == 0 and summary["inf_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
