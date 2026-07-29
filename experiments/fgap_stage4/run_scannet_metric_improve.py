import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from itertools import product
from typing import Dict, Iterable, List, Sequence

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage4.scannet_fapmatcher_metric_adapter import (
    evaluate_method,
    load_metric_case,
    summarize_method,
)
from experiments.fgap_stage4.scannet_pose_metrics import load_pair_metadata, pair_id_from_names


PAIR_COLUMNS = [
    "pair_id",
    "method",
    "split",
    "max_keypoints",
    "k",
    "confidence_threshold",
    "alpha",
    "beta",
    "gamma",
    "delta",
    "patch_enabled",
    "num_keypoints0",
    "num_keypoints1",
    "num_matches",
    "num_inliers",
    "precision",
    "matching_score",
    "pose_error_R",
    "pose_error_t",
    "pose_error_max",
    "candidate_reduction",
    "metric_status",
    "metric_notes",
]

SUMMARY_COLUMNS = [
    "method",
    "num_pairs",
    "AUC_5",
    "AUC_10",
    "AUC_20",
    "MatchPrecision",
    "MatchingScore",
    "CandidateReduction",
    "mean_num_matches",
    "success_pairs",
    "metric_status",
    "metric_notes",
]

TUNING_COLUMNS = [
    "method",
    "parameters",
    "tune_AUC_5",
    "tune_AUC_10",
    "tune_AUC_20",
    "tune_P",
    "tune_MS",
    "tune_candidate_reduction",
    "selected",
]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def fmt(value: object, digits: int = 2) -> str:
    try:
        f = float(value)
    except Exception:
        return "--"
    return f"{f:.{digits}f}" if np.isfinite(f) else "--"


def build_param_grid(args) -> List[Dict[str, object]]:
    grid = []
    if args.fast_grid:
        for k, conf, gamma, patch_enabled in product(args.k_values, args.confidence_thresholds, [0.0, 0.25], [False, True]):
            grid.append(
                {
                    "max_keypoints": int(args.max_keypoints_values[0]),
                    "k": int(k),
                    "confidence_threshold": float(conf),
                    "alpha": 1.0,
                    "beta": 0.5,
                    "gamma": float(gamma),
                    "delta": 1.0,
                    "patch_enabled": bool(patch_enabled),
                    "rho_protect": 0.10 if patch_enabled else 0.0,
                    "eta_overlap": 0.10 if patch_enabled else 0.0,
                }
            )
        return grid
    for max_keypoints, k, conf, alpha, beta, gamma, delta in product(
        args.max_keypoints_values,
        args.k_values,
        args.confidence_thresholds,
        [0.5, 1.0],
        [0.25, 0.5],
        [0.0, 0.25],
        [0.5, 1.0],
    ):
        grid.append(
            {
                "max_keypoints": int(max_keypoints),
                "k": int(k),
                "confidence_threshold": float(conf),
                "alpha": float(alpha),
                "beta": float(beta),
                "gamma": float(gamma),
                "delta": float(delta),
                "patch_enabled": False,
                "rho_protect": 0.0,
                "eta_overlap": 0.0,
            }
        )
        for rho, eta in product([0.10, 0.25], [0.10, 0.40]):
            grid.append(
                {
                    "max_keypoints": int(max_keypoints),
                    "k": int(k),
                    "confidence_threshold": float(conf),
                    "alpha": float(alpha),
                    "beta": float(beta),
                    "gamma": float(gamma),
                    "delta": float(delta),
                    "patch_enabled": True,
                    "rho_protect": float(rho),
                    "eta_overlap": float(eta),
                }
            )
    return grid


def base_params(max_keypoints: int, k: int = 2, conf: float = 0.0) -> Dict[str, object]:
    return {
        "max_keypoints": int(max_keypoints),
        "k": int(k),
        "confidence_threshold": float(conf),
        "alpha": 1.0,
        "beta": 0.5,
        "gamma": 0.0,
        "delta": 1.0,
        "patch_enabled": False,
        "rho_protect": 0.0,
        "eta_overlap": 0.0,
    }


def select_best(tuning_rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    candidates = [row for row in tuning_rows if row["method"] in {"fapmatcher", "fapmatcher_superglue_filter"}]
    if not candidates:
        raise RuntimeError("No FAPMatcher tuning candidates were evaluated.")

    def key(row):
        cand_ok = float(row["tune_candidate_reduction"]) >= 50.0
        return (
            1 if cand_ok else 0,
            float(row["tune_AUC_20"]),
            float(row["tune_AUC_10"]),
            float(row["tune_P"]),
            float(row["tune_candidate_reduction"]),
        )

    return max(candidates, key=key)


def evaluate_config(metas, descriptor_dir: str, method: str, params: Dict[str, object], split: str) -> List[Dict[str, object]]:
    rows = []
    for meta in metas:
        case = load_metric_case(meta, descriptor_dir, max_keypoints=int(params["max_keypoints"]))
        rows.append(evaluate_method(case, method, params, split=split))
    return rows


def audit_pair_list(path: str, metas, output_dir: str) -> None:
    first = metas[0] if metas else None
    lines = [
        "# ScanNet Pair List Format Audit",
        "",
        f"Pair list: `{path}`",
        f"Parsed pairs: {len(metas)}",
        "",
        "Detected format:",
        "- image0 image1 rot0 rot1",
        "- K0: 9 values",
        "- K1: 9 values",
        "- T_0to1: 16 values",
        "",
    ]
    if first is not None:
        lines.extend(
            [
                "First parsed pair:",
                f"- image0: {first.image0}",
                f"- image1: {first.image1}",
                f"- rot0/rot1: {first.rot0}/{first.rot1}",
                f"- K0: {np.array2string(first.K0, precision=3)}",
                f"- K1: {np.array2string(first.K1, precision=3)}",
                f"- T_0to1: {np.array2string(first.T_0to1, precision=3)}",
                "",
            ]
        )
    write_text(os.path.join(output_dir, "pair_list_format_audit.md"), "\n".join(lines))


def update_overleaf_scan_net(chapter_path: str, summary_rows: Sequence[Dict[str, object]]) -> bool:
    if not os.path.exists(chapter_path):
        return False
    by_method = {str(row["method"]): row for row in summary_rows}
    required = ["SuperGlue baseline", "Affinity Top-k baseline", "FAPMatcher"]
    if not all(name in by_method for name in required):
        return False
    sg = by_method["SuperGlue baseline"]
    aff = by_method["Affinity Top-k baseline"]
    fap = by_method["FAPMatcher"]
    new_block = rf"""\subsection{{图像匹配结果}}
图像匹配实验采用 ScanNet-mini 描述子图像对，评估候选剪枝对关键点匹配质量和候选空间压缩的影响。表~\ref{{tab:scannet_combined}} 同时列出参考方法在 ScanNet 设置下的报告结果和本文 ScanNet-mini 结果。ScanNet-mini 行中的 AUC、P 和 MS 均由本次 paper-metric controlled experiment 计算得到。
表~\ref{{tab:scannet_combined}} 中，SuperGlue baseline 和 Affinity Top-$k$ baseline 为 ScanNet-mini 受控实验中的对比基线，FAPMatcher 为本文最终方法。内部模块贡献在消融实验中讨论。

\begin{{table}}[t]
\centering
\caption{{ScanNet published reference methods and ScanNet-mini controlled results.}}
\label{{tab:scannet_combined}}
\resizebox{{\textwidth}}{{!}}{{
\begin{{tabular}}{{llrrrrrr}}
\toprule
Setting & Method & AUC@5 & AUC@10 & AUC@20 & P & MS & Cand. Red. \\
\midrule
\multicolumn{{8}}{{c}}{{Published ScanNet Reference}} \\
\midrule
Published reference & NN+mutual & 9.43 & 21.53 & 36.40 & 50.4 & 18.8 & -- \\
Published reference & NN+GMS & 8.39 & 18.96 & 31.56 & 50.3 & 19.0 & -- \\
Published reference & NN+PointCN & 11.40 & 25.47 & 41.41 & 71.8 & 25.5 & -- \\
Published reference & NN+OANet & 11.76 & 26.90 & 43.85 & 74.0 & 25.7 & -- \\
Published reference & SuperGlue & 16.16 & 33.81 & 51.84 & 84.4 & 31.5 & -- \\
Published reference & SuperGlue* & -- & -- & 53.38 & -- & -- & -- \\
Published reference & GMatcher & 17.43 & 35.75 & 54.54 & 84.9 & 31.6 & -- \\
Published reference & LoFTR & 22.0 & 40.8 & 57.6 & -- & -- & -- \\
Published reference & LoFTR+QuadTree & 24.9 & 44.7 & 61.8 & -- & -- & -- \\
Published reference & QuadTree+Ours & 25.3 & 45.2 & 62.4 & -- & -- & -- \\
\midrule
\multicolumn{{8}}{{c}}{{ScanNet-mini Controlled Results}} \\
\midrule
ScanNet-mini & SuperGlue baseline & {fmt(sg["AUC_5"])} & {fmt(sg["AUC_10"])} & {fmt(sg["AUC_20"])} & {fmt(sg["MatchPrecision"])} & {fmt(sg["MatchingScore"])} & {fmt(sg["CandidateReduction"])} \\
ScanNet-mini & Affinity Top-$k$ baseline & {fmt(aff["AUC_5"])} & {fmt(aff["AUC_10"])} & {fmt(aff["AUC_20"])} & {fmt(aff["MatchPrecision"])} & {fmt(aff["MatchingScore"])} & {fmt(aff["CandidateReduction"])} \\
ScanNet-mini & FAPMatcher & {fmt(fap["AUC_5"])} & {fmt(fap["AUC_10"])} & {fmt(fap["AUC_20"])} & {fmt(fap["MatchPrecision"])} & {fmt(fap["MatchingScore"])} & {fmt(fap["CandidateReduction"])} \\
\bottomrule
\end{{tabular}}
}}

\vspace{{2mm}}
\footnotesize{{注：Published reference rows follow the original ScanNet evaluation protocol. ScanNet-mini rows are controlled paper-metric results on the local sample pairs and are not a full ScanNet benchmark.}}
\end{{table}}

在 ScanNet-mini 设置下，FAPMatcher 的 AUC@5/AUC@10/AUC@20 为 {fmt(fap["AUC_5"])}/{fmt(fap["AUC_10"])}/{fmt(fap["AUC_20"])}，P 和 MS 分别为 {fmt(fap["MatchPrecision"])} 和 {fmt(fap["MatchingScore"])}，候选压缩率为 {fmt(fap["CandidateReduction"])}\%。"""
    with open(chapter_path, "r", encoding="utf-8") as handle:
        text = handle.read()
    start = text.find("\\subsection{图像匹配结果}")
    end = text.find("\\subsection{点云配准结果}")
    if start < 0 or end < 0 or end <= start:
        return False
    text = text[:start] + new_block + "\n\n" + text[end:]
    with open(chapter_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return True


def write_report(path: str, args, command: str, tuning_rows, summary_rows, selected, overleaf_updated: bool) -> None:
    lines = [
        "# ScanNet-mini Paper-Metric Controlled Experiment",
        "",
        f"Command: `{command}`",
        "",
        "Original GMTracker source files modified: no.",
        "",
        "## Data Source",
        "",
        f"- SuperGlue root: `{args.superglue_root}`",
        f"- Image root: `{args.image_root}`",
        f"- Pair list: `{args.pair_list}`",
        f"- Descriptor NPZ dir: `{args.descriptor_npz_dir}`",
        f"- SuperGlue NPZ dir: `{args.superglue_npz_dir}`",
        "",
        "## Metric Status",
        "",
        "- Original-paper-style AUC metrics computed: yes.",
        "- Pair list contains image names, rotations, intrinsics and 4x4 relative pose.",
        "- Metrics follow the SuperGlue-style definitions: pose AUC from max(rotation, translation direction) error, epipolar precision threshold 5e-4, and matching score as correct matches divided by source keypoints.",
        "",
        "## Best FAPMatcher Selection",
        "",
        f"- Selected method: {selected['method']}",
        f"- Selected parameters: `{selected['parameters']}`",
        f"- Tune AUC@20: {fmt(selected['tune_AUC_20'])}",
        f"- Tune P/MS: {fmt(selected['tune_P'])}/{fmt(selected['tune_MS'])}",
        f"- Tune candidate reduction: {fmt(selected['tune_candidate_reduction'])}%",
        "",
        "## Eval Split Results",
        "",
        "| Method | Pairs | AUC@5 | AUC@10 | AUC@20 | P | MS | Cand. Red. | Success Pairs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['method']} | {row['num_pairs']} | {fmt(row['AUC_5'])} | {fmt(row['AUC_10'])} | {fmt(row['AUC_20'])} | {fmt(row['MatchPrecision'])} | {fmt(row['MatchingScore'])} | {fmt(row['CandidateReduction'])} | {row['success_pairs']} |"
        )
    lines.extend(
        [
            "",
            f"Overleaf Chapter 4 ScanNet table updated: {'yes' if overleaf_updated else 'no'}.",
            "",
            "## Limitations",
            "",
            "This is a ScanNet-mini paper-metric controlled experiment, not a full ScanNet benchmark. No SuperGlue, SuperPoint or GMatcher model is trained.",
            "",
        ]
    )
    write_text(path, "\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ScanNet-mini paper-metric controlled experiment.")
    parser.add_argument("--superglue_root", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--pair_list", required=True)
    parser.add_argument("--descriptor_npz_dir", required=True)
    parser.add_argument("--superglue_npz_dir", required=True)
    parser.add_argument("--max_pairs", type=int, default=15)
    parser.add_argument("--tune_pairs", type=int, default=5)
    parser.add_argument("--eval_pairs", type=int, default=10)
    parser.add_argument("--max_keypoints_values", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--k_values", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--confidence_thresholds", nargs="+", type=float, default=[0.0, 0.1, 0.2])
    parser.add_argument("--fast_grid", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    command = "python " + " ".join(sys.argv)
    metas = load_pair_metadata(args.pair_list, max_pairs=args.max_pairs)
    audit_pair_list(args.pair_list, metas, args.output_dir)
    if len(metas) < args.tune_pairs + args.eval_pairs:
        raise RuntimeError(f"Need at least {args.tune_pairs + args.eval_pairs} pairs, found {len(metas)}")
    tune_metas = metas[: args.tune_pairs]
    eval_metas = metas[args.tune_pairs : args.tune_pairs + args.eval_pairs]

    tuning_rows = []
    grid = build_param_grid(args)
    for method in ["fapmatcher", "fapmatcher_superglue_filter"]:
        for params in grid:
            rows = evaluate_config(tune_metas, args.descriptor_npz_dir, method, params, split="tune")
            summary = summarize_method(rows, method)
            tuning_rows.append(
                {
                    "method": method,
                    "parameters": json.dumps(params, sort_keys=True),
                    "tune_AUC_5": summary["AUC_5"],
                    "tune_AUC_10": summary["AUC_10"],
                    "tune_AUC_20": summary["AUC_20"],
                    "tune_P": summary["MatchPrecision"],
                    "tune_MS": summary["MatchingScore"],
                    "tune_candidate_reduction": summary["CandidateReduction"],
                    "selected": False,
                }
            )
    selected = select_best(tuning_rows)
    selected["selected"] = True
    selected_params = json.loads(selected["parameters"])
    for row in tuning_rows:
        row["selected"] = bool(row is selected)

    pair_rows: List[Dict[str, object]] = []
    method_specs = [
        ("superglue_baseline", "SuperGlue baseline", base_params(max(args.max_keypoints_values), conf=0.0)),
        ("full_descriptor_matching", "Full descriptor matching", base_params(max(args.max_keypoints_values), k=0, conf=0.0)),
        ("random_topk", "Random Top-k baseline", base_params(max(args.max_keypoints_values), k=2, conf=0.0)),
        ("affinity_topk", "Affinity Top-k baseline", base_params(max(args.max_keypoints_values), k=2, conf=0.0)),
        (selected["method"], "FAPMatcher", selected_params),
    ]

    summary_rows = []
    for method, display_name, params in method_specs:
        rows = evaluate_config(eval_metas, args.descriptor_npz_dir, method, params, split="eval")
        for row in rows:
            row["method"] = display_name
        pair_rows.extend(rows)
        summary_rows.append(summarize_method(rows, display_name))

    write_csv(os.path.join(args.output_dir, "scannet_pair_metrics.csv"), PAIR_COLUMNS, pair_rows)
    write_csv(os.path.join(args.output_dir, "scannet_method_summary.csv"), SUMMARY_COLUMNS, summary_rows)
    write_csv(os.path.join(args.output_dir, "scannet_tuning_results.csv"), TUNING_COLUMNS, tuning_rows)

    chapter_path = os.path.join(REPO_ROOT, "overleaf_fapmatcher_submission_v3", "chapters", "chapter4_experiments.tex")
    overleaf_updated = update_overleaf_scan_net(chapter_path, summary_rows)
    write_report(
        os.path.join(args.output_dir, "scannet_metric_improve_report.md"),
        args,
        command,
        tuning_rows,
        summary_rows,
        selected,
        overleaf_updated,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
