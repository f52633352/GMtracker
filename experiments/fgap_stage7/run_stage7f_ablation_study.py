import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, Iterable, List, Sequence

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage2.run_stage2a_pairwise import _json_safe
from experiments.fgap_stage7.edge_patch_calibration import aggregate_rows, evaluate_score, patch_correct_score_triggered
from experiments.fgap_stage7.llm_guided_fgap import assignment_agreement, candidate_score, topk_mask
from experiments.fgap_stage7.run_stage7cd_edge_patch import candidate_gt_retention
from experiments.fgap_stage7.run_stage7e_edge_patch_calibration import (
    build_case_records,
    load_teacher_predictions,
    protected_sources_modified,
    row_score_from_params,
)


def write_csv(path: str, rows: Sequence[Dict[str, object]], columns: Sequence[str] = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if columns is None:
        columns = sorted({key for row in rows for key in row.keys()}) if rows else ["status"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str, payload: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2, sort_keys=True)


def read_csv_rows(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean(values: Iterable[object]) -> float:
    vals = []
    for value in values:
        try:
            fval = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fval):
            vals.append(fval)
    return float(np.mean(vals)) if vals else 0.0


def load_best_params(stage7e_dir: str) -> Dict[str, object]:
    dashboard_path = os.path.join(stage7e_dir, "stage7e_calibration_dashboard.json")
    if os.path.exists(dashboard_path):
        with open(dashboard_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return {
            "best_edge": payload.get("best_edge_fusion", {}),
            "best_patch": payload.get("best_patch", {}),
        }
    edge_rows = read_csv_rows(os.path.join(stage7e_dir, "edge_fusion_ablation.csv"))
    patch_rows = read_csv_rows(os.path.join(stage7e_dir, "patch_parameter_ablation.csv"))
    return {
        "best_edge": edge_rows[0] if edge_rows else {},
        "best_patch": patch_rows[0] if patch_rows else {},
    }


def score_with_zero_diffusion(base, prediction: Dict[str, object], delta: float = 0.25) -> np.ndarray:
    src_zero = np.zeros((base.affinity.shape[0],), dtype=np.float64)
    tgt_zero = np.zeros((base.affinity.shape[1],), dtype=np.float64)
    _, _, score = candidate_score(
        base.affinity,
        src_zero,
        tgt_zero,
        base.iou_matrix,
        prediction.get("candidate_priority_edges", []),
        delta=delta,
    )
    return score


def score_with_node_prior(base, node, prediction: Dict[str, object], delta: float = 0.25) -> np.ndarray:
    _, _, score = candidate_score(
        base.affinity,
        node["sensitivity_src"],
        node["sensitivity_tgt"],
        base.iou_matrix,
        prediction.get("candidate_priority_edges", []),
        delta=delta,
    )
    return score


def random_score(base, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(np.asarray(base.affinity).shape)


def evaluate_variant_from_score(method, record, score, args, notes, probe_count_node=None, probe_count_edge=None):
    base = record["base"]
    case = record["case"]
    node = record["node"]
    started = time.perf_counter()
    row = evaluate_score(
        method,
        base,
        case,
        score,
        record["frozen"]["assignments"],
        record["full_clean"],
        candidate_gt_retention,
        args.base_k,
        probe_count_node=int(node["probe_count"] if probe_count_node is None else probe_count_node),
        probe_count_edge=int(0 if probe_count_edge is None else probe_count_edge),
        graphnet_calls=int(node["graphnet_call_count"]),
        scs_calls=int(node.get("scs_call_count", 0)),
        notes=notes,
    )
    row["runtime_ms"] = (time.perf_counter() - started) * 1000.0
    return row


def run_mot_ablation(args) -> List[Dict[str, object]]:
    params = load_best_params(args.stage7e_dir)
    best_edge = params.get("best_edge", {})
    best_patch = params.get("best_patch", {})
    if not best_patch:
        best_patch = {"rho_protect": args.rho_protect, "eta_overlap": args.eta_overlap, "patch_trigger": "always"}

    rows: List[Dict[str, object]] = []
    records = build_case_records(args)
    teacher_predictions = load_teacher_predictions(args.teacher_dir)
    for idx, record in enumerate(records):
        base = record["base"]
        case = record["case"]
        node = record["node"]
        student_pred = record.get("student_prediction", {}) or {}
        teacher_pred = teacher_predictions.get(base.case_id, record.get("teacher_prediction") or {}) or {}

        if best_edge:
            full_score = row_score_from_params(record, best_edge)
        else:
            full_score = score_with_node_prior(base, node, student_pred, delta=0.25)
        full_corrected, full_patch = patch_correct_score_triggered(
            base,
            full_score,
            case.src_bboxes,
            case.tgt_bboxes,
            rho_protect=float(best_patch.get("rho_protect", args.rho_protect)),
            eta_overlap=float(best_patch.get("eta_overlap", args.eta_overlap)),
            trigger=str(best_patch.get("patch_trigger", "always")),
        )
        full_row = evaluate_variant_from_score(
            "Full FAPMatcher",
            record,
            full_corrected,
            args,
            "Stage 7F MOT ablation; calibrated edge/student score with patch correction",
            probe_count_edge=len(record.get("edge_probes", [])),
        )
        full_row.update(full_patch)
        rows.append(full_row)

        no_diff_score = score_with_zero_diffusion(base, student_pred, delta=0.25)
        no_diff_corrected, no_diff_patch = patch_correct_score_triggered(
            base,
            no_diff_score,
            case.src_bboxes,
            case.tgt_bboxes,
            rho_protect=float(best_patch.get("rho_protect", args.rho_protect)),
            eta_overlap=float(best_patch.get("eta_overlap", args.eta_overlap)),
            trigger=str(best_patch.get("patch_trigger", "always")),
        )
        no_diff = evaluate_variant_from_score(
            "w/o Diffusion Forgetting",
            record,
            no_diff_corrected,
            args,
            "Diffusion sensitivity set to zero; student prior and patch retained",
            probe_count_node=0,
            probe_count_edge=0,
        )
        no_diff.update(no_diff_patch)
        rows.append(no_diff)

        no_teacher_score = score_with_node_prior(base, node, student_pred, delta=0.25)
        no_teacher_corrected, no_teacher_patch = patch_correct_score_triggered(
            base,
            no_teacher_score,
            case.src_bboxes,
            case.tgt_bboxes,
            rho_protect=float(best_patch.get("rho_protect", args.rho_protect)),
            eta_overlap=float(best_patch.get("eta_overlap", args.eta_overlap)),
            trigger=str(best_patch.get("patch_trigger", "always")),
        )
        no_teacher = evaluate_variant_from_score(
            "w/o LLM Teacher",
            record,
            no_teacher_corrected,
            args,
            "Online/direct LLM teacher disabled; distilled student prior retained",
            probe_count_edge=0,
        )
        no_teacher.update(no_teacher_patch)
        rows.append(no_teacher)

        no_distill_score = score_with_node_prior(base, node, teacher_pred, delta=0.25)
        no_distill_corrected, no_distill_patch = patch_correct_score_triggered(
            base,
            no_distill_score,
            case.src_bboxes,
            case.tgt_bboxes,
            rho_protect=float(best_patch.get("rho_protect", args.rho_protect)),
            eta_overlap=float(best_patch.get("eta_overlap", args.eta_overlap)),
            trigger=str(best_patch.get("patch_trigger", "always")),
        )
        no_distill = evaluate_variant_from_score(
            "w/o Student Distillation",
            record,
            no_distill_corrected,
            args,
            "Direct LLM teacher prior used; student prior disabled",
            probe_count_edge=0,
        )
        no_distill.update(no_distill_patch)
        rows.append(no_distill)

        no_patch = evaluate_variant_from_score(
            "w/o Patch Overlap Correction",
            record,
            full_score,
            args,
            "Patch correction disabled",
            probe_count_edge=len(record.get("edge_probes", [])),
        )
        rows.append(no_patch)

        rand = evaluate_variant_from_score(
            "Random Pruning",
            record,
            random_score(base, int(args.seed) + idx),
            args,
            "Random score with same candidate pruning operator",
            probe_count_node=0,
            probe_count_edge=0,
        )
        rows.append(rand)
    return aggregate_rows(rows)


def latex_escape(value: object) -> str:
    text = str(value)
    return text.replace("_", r"\_").replace("%", r"\%")


def main_metric(row: Dict[str, object]) -> str:
    return f"Agree {float(row.get('assignment_agreement_with_frozen', 0.0)):.4f}"


def format_reduction(row: Dict[str, object]) -> str:
    return f"{float(row.get('candidate_reduction', 0.0)):.4f}"


def write_ablation_table(path: str, rows: Sequence[Dict[str, object]]) -> None:
    by_method = {str(row.get("method")): row for row in rows}
    variants = [
        "Full FAPMatcher",
        "w/o Diffusion Forgetting",
        "w/o LLM Teacher",
        "w/o Student Distillation",
        "w/o Patch Overlap Correction",
        "Random Pruning",
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation study on the shared Stage 7 MOT17 evaluation split.}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Variant & MOT17 & ScanNet & 3DMatch & Candidate Reduction \\",
        r"\midrule",
    ]
    for variant in variants:
        row = by_method.get(variant)
        if row:
            mot = main_metric(row)
            red = format_reduction(row)
        else:
            mot = "Missing"
            red = "NA"
        lines.append(f"{latex_escape(variant)} & {mot} & Missing & Missing & {red} " + r"\\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            "",
            r"\vspace{2mm}",
            r"\footnotesize{注：MOT17 列使用与 frozen FAPMatcher 的 assignment agreement 作为当前 Stage 7 shared split 的主指标。ScanNet 与 3DMatch 尚无同一模块配置下的 LLM/student/patch ablation 管线，因此标为 Missing，未填入迁移或推测数值。}",
            r"\end{table}",
        ]
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def write_report(path: str, rows: Sequence[Dict[str, object]], args) -> None:
    lines = [
        "# Stage 7F Ablation Study Report",
        "",
        "Label: controlled internal ablation study; not official benchmark.",
        "",
        f"Original GMTracker source files modified: {'yes' if protected_sources_modified() else 'no'}",
        f"Cases: {int(rows[0].get('cases', 0)) if rows else 0}",
        "",
        "## Results",
        "",
        "| Variant | MOT17 main metric | candidate reduction | runtime_ms | notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row.get('method')} | {main_metric(row)} | {format_reduction(row)} | "
            f"{float(row.get('runtime_ms', 0.0)):.4f} | {row.get('notes', '')} |"
        )
    lines.extend(
        [
            "",
            "## Missing experiments",
            "",
            "Missing experiment: ScanNet full-module ablation for Diffusion/Teacher/Distill/Patch on one shared split.",
            "",
            "Missing experiment: 3DMatch full-module ablation for Diffusion/Teacher/Distill/Patch on one shared split.",
            "",
            "The available ScanNet and 3DMatch results include full_matching, random_topk, affinity_topk, and sensitivity_topk, but they do not include LLM Teacher Prior, Student Distillation, and Patch Overlap Correction under the same module switch design.",
        ]
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mot_root", default=r"D:\coding\C\MOT17\train")
    parser.add_argument("--npy_root", default="npytrain_gt")
    parser.add_argument("--student_dir", default=r"outputs\fgap_stage7b_llm_distillation\models")
    parser.add_argument("--teacher_dir", default=r"outputs\fgap_stage7a_llm_guided_fgap_api_budget")
    parser.add_argument("--stage7e_dir", default=r"outputs\fgap_stage7e_edge_patch_calibration")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-05", "MOT17-09", "MOT17-10"])
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--max_cases", type=int, default=20)
    parser.add_argument("--min_nodes", type=int, default=2)
    parser.add_argument("--max_nodes", type=int, default=8)
    parser.add_argument("--history_window", type=int, default=1)
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--max_edge_probes", type=int, default=16)
    parser.add_argument("--base_k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rho_protect", type=float, default=0.25)
    parser.add_argument("--eta_overlap", type=float, default=0.10)
    parser.add_argument("--output_dir", default=r"outputs\fgap_stage7f_ablation_study")
    parser.add_argument("--overleaf_table", default=r"overleaf_fapmatcher_submission_draft\tables\table_ablation.tex")
    parser.add_argument("--checkpoint_policy", default="sequence_aware")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--static_checkpoint_dir", default=None)
    parser.add_argument("--moving_checkpoint_dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    rows = run_mot_ablation(args)
    elapsed = (time.perf_counter() - start) * 1000.0
    columns = [
        "method",
        "cases",
        "candidate_reduction",
        "component_cost_reduction",
        "assignment_agreement_with_frozen",
        "assignment_agreement_with_full",
        "candidate_gt_retention",
        "overlap_score_before",
        "overlap_score_after",
        "overlap_reduction",
        "probe_count_node",
        "probe_count_edge",
        "GraphNet/SCS calls",
        "runtime_ms",
        "invariant_pass_rate",
        "repair_rate",
        "fallback_rate",
        "NaN/Inf",
        "notes",
    ]
    write_csv(os.path.join(args.output_dir, "stage7f_ablation_results.csv"), rows, columns)
    write_ablation_table(args.overleaf_table, rows)
    write_report(os.path.join(args.output_dir, "stage7f_ablation_report.md"), rows, args)
    write_json(
        os.path.join(args.output_dir, "stage7f_ablation_summary.json"),
        {
            "status": "completed_with_missing_cross_task_ablations",
            "cases": int(rows[0].get("cases", 0)) if rows else 0,
            "runtime_ms": elapsed,
            "output_csv": os.path.join(args.output_dir, "stage7f_ablation_results.csv"),
            "overleaf_table": args.overleaf_table,
            "original_gmtracker_sources_modified": protected_sources_modified(),
            "missing": [
                "ScanNet full-module ablation with LLM/student/patch switches",
                "3DMatch full-module ablation with LLM/student/patch switches",
            ],
        },
    )


if __name__ == "__main__":
    main()
