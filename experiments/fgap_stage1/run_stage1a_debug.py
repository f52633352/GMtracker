import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from typing import Dict, Iterable, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage1.gmtracker_debug_adapter import run_graphnet_debug
from experiments.fgap_stage1.synthetic_smoke import make_synthetic_case


CSV_COLUMNS = [
    "seed",
    "mode",
    "n_src",
    "n_tgt",
    "checkpoint_mode",
    "use_reranking",
    "solver_status",
    "solver_time_ms",
    "accuracy",
    "assignment_changed_flag",
    "score_map_min",
    "score_map_max",
    "score_map_mean",
    "B_raw_min",
    "B_raw_max",
    "B_solver_min",
    "B_solver_max",
    "has_nan",
    "has_inf",
    "graphpack_file",
]


def _parse_csv_list(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def _assignment_to_src_mapping(assignment: np.ndarray, n: int) -> np.ndarray:
    mapping = np.full(n, -1, dtype=np.int64)
    for src_idx, tgt_idx in assignment:
        if 0 <= src_idx < n:
            mapping[src_idx] = tgt_idx
    return mapping


def _accuracy(assignment: np.ndarray, gt_perm: np.ndarray) -> float:
    pred = _assignment_to_src_mapping(assignment, len(gt_perm))
    return float(np.mean(pred == gt_perm))


def _has_nan_inf(*arrays: np.ndarray):
    has_nan = any(np.isnan(arr).any() for arr in arrays)
    has_inf = any(np.isinf(arr).any() for arr in arrays)
    return bool(has_nan), bool(has_inf)


def _summarize(rows: List[Dict[str, object]]) -> Dict[str, object]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["mode"], row["n_src"])].append(float(row["accuracy"]))
    accuracy_by_mode_n = {
        f"{mode}_n{n}": float(np.mean(values))
        for (mode, n), values in sorted(grouped.items())
    }
    return {
        "num_cases": len(rows),
        "accuracy_by_mode_n": accuracy_by_mode_n,
        "solver_status_counts": {
            status: sum(1 for row in rows if row["solver_status"] == status)
            for status in sorted({str(row["solver_status"]) for row in rows})
        },
        "any_nan": any(bool(row["has_nan"]) for row in rows),
        "any_inf": any(bool(row["has_inf"]) for row in rows),
        "easy_accuracy_warning": any(
            row["mode"] == "easy" and float(row["accuracy"]) < 0.80 for row in rows
        ),
        "cpu_scs_fallback_used": any(row["solver_status"] == "cpu_scs_fallback" for row in rows),
    }


def _write_results_readme(
    path: str,
    rows: List[Dict[str, object]],
    summary: Dict[str, object],
    checkpoint_dir: str,
    use_reranking: bool,
) -> None:
    checkpoint_mode = sorted({str(row["checkpoint_mode"]) for row in rows})
    jitter_used = []
    failures = [row for row in rows if bool(row["has_nan"]) or bool(row["has_inf"])]
    for row in rows:
        gp_file = row["graphpack_file"]
        data = np.load(gp_file, allow_pickle=True)
        metadata = data["metadata"].item()
        if metadata.get("cholesky_jitter_used"):
            jitter_used.append(gp_file)

    lines = [
        "# Stage 1A GraphPack Debug Results",
        "",
        "Tested deterministic equal-size synthetic graph matching cases for n in the requested set.",
        f"Checkpoint mode: {', '.join(checkpoint_mode)}.",
        f"Checkpoint directory: {checkpoint_dir or 'none'}.",
        f"Reranking enabled: {bool(use_reranking)}.",
        f"CPU SCS fallback used: {bool(summary['cpu_scs_fallback_used'])}.",
        f"Cholesky jitter used: {bool(jitter_used)}.",
        "",
        "## Average Accuracy",
        "",
        "| mode/n | accuracy |",
        "| --- | ---: |",
    ]
    for key, value in summary["accuracy_by_mode_n"].items():
        lines.append(f"| {key} | {value:.4f} |")
    lines.extend(
        [
            "",
            "## Solver Status Counts",
            "",
            "| status | count |",
            "| --- | ---: |",
        ]
    )
    for status, count in summary["solver_status_counts"].items():
        lines.append(f"| {status} | {count} |")
    lines.extend(["", "## Failures And Warnings", ""])
    if failures:
        lines.append(f"NaN/Inf failures: {len(failures)} cases.")
    else:
        lines.append("NaN/Inf failures: none.")
    if summary["easy_accuracy_warning"]:
        lines.append("Warning: at least one easy-mode case had accuracy below 0.80.")
    else:
        lines.append("Easy-mode accuracy warning: none.")
    if jitter_used:
        lines.append(f"Cholesky jitter files: {len(jitter_used)} graphpacks.")
    lines.extend(
        [
            "",
            "## Stage 1B Readiness",
            "",
            "Stage 1A is ready for the Stage 1B forgetting probe if all graphpacks were saved, no NaN/Inf values appeared, and easy-mode accuracy is acceptable.",
            "",
        ]
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def run_cases(args: argparse.Namespace) -> List[Dict[str, object]]:
    seeds = [0, 1, 2] if args.quick else _parse_csv_list(args.seeds, int)
    n_values = [4, 6] if args.quick else _parse_csv_list(args.n_values, int)
    modes = ["easy", "ambiguous"] if args.quick else _parse_csv_list(args.modes, str)

    graphpack_dir = os.path.join(args.output_dir, "graphpacks")
    os.makedirs(graphpack_dir, exist_ok=True)
    rows = []

    for seed in seeds:
        for mode in modes:
            for n in n_values:
                src, tgt, gt_perm, synth_meta = make_synthetic_case(n=n, seed=seed, mode=mode)
                result = run_graphnet_debug(
                    src,
                    tgt,
                    checkpoint_dir=args.checkpoint_dir,
                    seq_name="MOT17-05",
                    reid_thr=-1.1,
                    use_reranking=args.use_reranking,
                )
                graphpack = result.graphpack
                graphpack.metadata["synthetic_metadata"] = synth_meta
                graphpack.metadata["gt_perm"] = gt_perm
                graphpack.metadata["quick"] = bool(args.quick)

                graphpack_name = f"seed{seed}_{mode}_n{n}_rerank{int(args.use_reranking)}.npz"
                graphpack_path = os.path.join(graphpack_dir, graphpack_name)
                np.savez_compressed(graphpack_path, **graphpack.to_npz_dict())

                accuracy = _accuracy(result.assignment, gt_perm)
                has_nan, has_inf = _has_nan_inf(
                    graphpack.B_raw,
                    graphpack.B_solver,
                    graphpack.qp_matrix,
                    graphpack.score_map,
                )
                assignment_changed_flag = bool(not np.array_equal(_assignment_to_src_mapping(result.assignment, n), gt_perm))
                row = {
                    "seed": seed,
                    "mode": mode,
                    "n_src": n,
                    "n_tgt": n,
                    "checkpoint_mode": graphpack.metadata["checkpoint_mode"],
                    "use_reranking": bool(args.use_reranking),
                    "solver_status": result.solver_status,
                    "solver_time_ms": float(result.solver_time_ms),
                    "accuracy": accuracy,
                    "assignment_changed_flag": assignment_changed_flag,
                    "score_map_min": float(np.min(graphpack.score_map)),
                    "score_map_max": float(np.max(graphpack.score_map)),
                    "score_map_mean": float(np.mean(graphpack.score_map)),
                    "B_raw_min": float(np.min(graphpack.B_raw)),
                    "B_raw_max": float(np.max(graphpack.B_raw)),
                    "B_solver_min": float(np.min(graphpack.B_solver)),
                    "B_solver_max": float(np.max(graphpack.B_solver)),
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "graphpack_file": graphpack_path,
                }
                rows.append(row)
    return rows


def main(argv: Iterable[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1A GMTracker GraphPack synthetic debug smoke.")
    parser.add_argument("--quick", action="store_true", help="Run default quick smoke: seeds 0,1,2; n 4,6; modes easy,ambiguous.")
    parser.add_argument("--checkpoint_dir", default=None, help="Optional directory containing params.pt.")
    parser.add_argument("--use_reranking", action="store_true", help="Enable original re_ranking path for B_solver.")
    parser.add_argument("--output_dir", default="outputs/fgap_stage1a", help="Output directory.")
    parser.add_argument("--seeds", default="0,1,2", help="Comma-separated seeds when --quick is not used.")
    parser.add_argument("--n_values", default="4,6", help="Comma-separated n values when --quick is not used.")
    parser.add_argument("--modes", default="easy,ambiguous", help="Comma-separated modes when --quick is not used.")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    rows = run_cases(args)
    summary = _summarize(rows)

    csv_path = os.path.join(args.output_dir, "stage1a_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    json_path = os.path.join(args.output_dir, "stage1a_summary.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump({"rows": rows, "summary": summary}, handle, indent=2)

    readme_path = os.path.join(args.output_dir, "README_results.md")
    _write_results_readme(readme_path, rows, summary, args.checkpoint_dir, args.use_reranking)

    print(f"Wrote {len(rows)} cases to {args.output_dir}")
    print(json.dumps(summary, indent=2))
    if summary["easy_accuracy_warning"]:
        print("WARNING: easy-mode accuracy below 0.80 in at least one case.")
    if summary["cpu_scs_fallback_used"]:
        print("NOTE: CPU SCS fallback was used for at least one case.")
    return 0 if not summary["any_nan"] and not summary["any_inf"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

