import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import GMatcherMiniAdapter
from experiments.fgap_gmatcher_mini.teacher_student_importance import audit_teacher_student_availability
from experiments.fgap_gmatcher_mini.scannet_pose_metrics import load_pair_metadata


KEYWORDS = [
    "fallback",
    "coordinate_feature",
    "coordinate",
    "descriptor_only",
    "descriptor topk",
    "nearest",
    "nn",
    "hungarian",
    "greedy",
    "random",
    "placeholder",
    "dummy",
    "fake",
    "mock",
    "smoke",
    "debug",
    "zeros",
    "zero_fill",
    "nan_to_num",
    "superglue_filter",
    "filter_only",
    "affinity_topk",
    "topk_only",
    "no_gmatcher",
    "skip_gmatcher",
    "ablation_only",
]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def protected_diff() -> str:
    cmd = ["git", "diff", "--", "GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]
    result = subprocess.run(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return result.stdout.strip()


def path_allowed_for_scan(path: str) -> bool:
    lower = path.lower()
    if "\\.git\\" in lower or "/.git/" in lower:
        return False
    if "\\__pycache__\\" in lower or "/__pycache__/" in lower:
        return False
    return lower.endswith((".py", ".md", ".tex", ".csv", ".txt", ".json"))


def find_function_name(lines: List[str], idx: int) -> str:
    for j in range(idx, max(-1, idx - 80), -1):
        stripped = lines[j].lstrip()
        if stripped.startswith("def ") or stripped.startswith("class "):
            return stripped.split("(")[0].replace("def ", "").replace("class ", "").strip()
    return "module_scope"


def fallback_scan(max_hits: int = 500) -> List[Dict[str, object]]:
    hits = []
    for root, _, files in os.walk(REPO_ROOT):
        for file in files:
            path = os.path.join(root, file)
            if not path_allowed_for_scan(path):
                continue
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                    lines = handle.readlines()
            except Exception:
                continue
            for idx, line in enumerate(lines):
                low = line.lower()
                for kw in KEYWORDS:
                    if kw.lower() in low:
                        rel = os.path.relpath(path, REPO_ROOT)
                        affects_main = any(s in rel.replace("\\", "/") for s in [
                            "experiments/fgap_stage4/run_scannet_metric_improve.py",
                            "experiments/fgap_stage4/scannet_fapmatcher_metric_adapter.py",
                            "overleaf_fapmatcher_submission_v3/chapters/chapter4_experiments.tex",
                        ])
                        allowed = ("ablation" in low or "baseline" in low or "audit" in low or "fallback" in low)
                        hits.append(
                            {
                                "file_path": rel,
                                "line_number": idx + 1,
                                "keyword": kw,
                                "function_name": find_function_name(lines, idx),
                                "trigger_condition": line.strip()[:180],
                                "affects_main_experiment": affects_main,
                                "allowed": allowed,
                                "must_be_blocked_in_strict_mode": True,
                                "valid_for_main_result": False,
                                "label": "INVALID_FOR_MAIN_RESULT",
                            }
                        )
                        break
                if len(hits) >= max_hits:
                    return hits
    return hits


def audit_pair_list(pair_list: str, image_root: str, output_dir: str) -> Dict[str, object]:
    rows = load_pair_metadata(pair_list, max_pairs=None)
    missing = []
    for meta in rows:
        for name in [meta.image0, meta.image1]:
            if not os.path.exists(os.path.join(image_root, name)):
                missing.append(name)
    ok = bool(rows) and not missing and all(meta.K0.shape == (3, 3) and meta.K1.shape == (3, 3) and meta.T_0to1.shape == (4, 4) for meta in rows)
    lines = [
        "# ScanNet-mini Pair List Format Audit",
        "",
        f"Pair list: `{pair_list}`",
        f"Image root: `{image_root}`",
        f"Parsed rows: {len(rows)}",
        f"Missing image paths: {len(missing)}",
        f"K0/K1 3x3 and T_0to1 4x4: {'yes' if ok else 'no'}",
        "Rotations parsed: yes" if rows else "Rotations parsed: no",
        "Image resize and intrinsics scaling: handled by Stage 4 / fgap_gmatcher_mini metric utilities.",
        "Pose direction: T_0to1 parsed from pair file and used directly.",
        "Pose error: max(error_R, error_t).",
        "AUC: computed from pose errors when valid predicted matches exist.",
        "P/MS: computed from actual predicted matches; no copied reference metric is valid as mini metric.",
        "Zero/default fill policy: forbidden for valid rows.",
    ]
    if missing:
        lines.extend(["", "Missing images:"] + [f"- {x}" for x in missing[:50]])
    write_text(os.path.join(output_dir, "pair_list_format_audit.md"), "\n".join(lines) + "\n")
    return {"pair_count": len(rows), "pair_audit_ok": ok, "missing_images": len(missing)}


def status_line(value: bool) -> str:
    return "YES" if value else "NO"


def build_report(args, fallback_hits, pair_audit, adapter_meta, ts_audit) -> str:
    original_solver_used = False
    teacher_student_active = bool(ts_audit["teacher_student_active"])
    diffusion_active = False
    edge_forgetting_active = True
    sensitivity_measured = False
    partition_active = False
    local_matching_active = False
    auc_valid = os.path.exists(os.path.join(REPO_ROOT, "outputs", "fgap_scannet_metric_improve", "scannet_method_summary.csv"))

    blockers = []
    if not adapter_meta.get("original_solver_available"):
        blockers.append("Original GMTracker GraphNet import is unavailable.")
    blockers.append("ScanNet local-subgraph adapter for frozen GMTracker/GMatcher is not implemented.")
    blockers.append("Diffusion/counterfactual node forgetting generator is missing.")
    blockers.append("Student checkpoint exists, but strict GMatcher graph feature adapter for online importance inference is missing.")
    blockers.append("Measured clean-vs-forgotten sensitivity is not wired into a full local-subgraph matching pipeline.")

    status = "PARTIAL"
    lines = [
        "# FAPMatcher Method-Fidelity Audit",
        "",
        f"METHOD FIDELITY STATUS: {status}",
        "",
        "Current implementation cannot yet produce a valid full FAPMatcher result. The blocker is: "
        + "; ".join(blockers),
        "",
        "## Required Questions",
        "",
        f"1. Built on original GMatcher/GMTracker solver? {status_line(adapter_meta.get('original_solver_available', False))} available, {status_line(original_solver_used)} used in current ScanNet path.",
        "2. Current ScanNet metric path is SuperGlue/descriptor/FAP filter based, not frozen GMatcher local-subgraph matching.",
        f"3. LLM teacher labels exist? {ts_audit['teacher_status']} ({ts_audit['teacher_count']} cases).",
        f"4. Student importance estimator exists? {ts_audit['student_status']} ({ts_audit['student_count']} model files).",
        "5. Online inference uses Student to choose forgetting probes? NO; graph feature adapter is missing.",
        "6. Importance and sensitivity distinguished? YES in new strict modules; previous metric path does not fully enforce this.",
        "7. Actual node forgetting on continuous embeddings? PARTIAL; ablation masks exist elsewhere, strict diffusion main path missing.",
        "8. Diffusion/counterfactual node forgetting active? NO: DIFFUSION_NODE_FORGETTING_MISSING.",
        f"9. Edge forgetting by edge drop/mask? {status_line(edge_forgetting_active)} implementation exists.",
        "10. Recompute/approximate matching distributions after forgetting? PARTIAL API exists; not wired to frozen GMatcher.",
        f"11. Sensitivity from clean-vs-forgotten distribution shift? {status_line(sensitivity_measured)} in full pipeline.",
        "12. Sensitivity-weighted graph partitions? Implementation exists, not active in strict ScanNet run.",
        "13. Keep high-sensitivity structures inside subgraphs? Implemented in partition module, not validated with real sensitivity.",
        "14. Prefer low-sensitivity cut boundaries? Implemented in partition metadata, not validated with real sensitivity.",
        "15. Enforce subgraph size constraints? Implemented in partition module.",
        "16. Run frozen original GMatcher inside local subgraphs? NO.",
        "17. Aggregate local subgraph matching? Aggregation utility exists; not active without local matching.",
        f"18. Real AUC/P/MS from mini data? {'YES for Stage 4 metric output; INVALID for full-method claim because solver path is fallback/filter based' if auc_valid else 'NO'}.",
        "19. Any main result uses fallback logic? Existing ScanNet table rows use SuperGlue/descriptor/FAP filter logic; should be treated as controlled metric support, not full FAPMatcher.",
        "20. Fallback results excluded from main full-method result? New strict report marks them invalid for full method.",
        "",
        "## Component Status",
        "",
        f"- Protected source diff: {status_line(not protected_diff())}",
        f"- Original solver available: {status_line(adapter_meta.get('original_solver_available', False))}",
        f"- Original solver used in strict ScanNet verification: {status_line(original_solver_used)}",
        f"- Fallback used for valid main result: NO",
        f"- Teacher/student active: {status_line(teacher_student_active)}",
        "- node_importance_prior / edge_importance_prior are separate from node_sensitivity / edge_sensitivity in strict modules.",
        f"- Diffusion node forgetting active: {status_line(diffusion_active)}",
        f"- Edge forgetting active implementation: {status_line(edge_forgetting_active)}",
        f"- Sensitivity partition active in full pipeline: {status_line(partition_active)}",
        f"- Local subgraph matching active: {status_line(local_matching_active)}",
        "",
        "## Fallback Detection Summary",
        "",
        f"Fallback/low-capability keyword hits recorded: {len(fallback_hits)}",
        "",
        "| file | function | keyword | affects main | allowed | strict block | valid main | trigger |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for hit in fallback_hits[:120]:
        lines.append(
            f"| {hit['file_path']}:{hit['line_number']} | {hit['function_name']} | {hit['keyword']} | "
            f"{hit['affects_main_experiment']} | {hit['allowed']} | {hit['must_be_blocked_in_strict_mode']} | "
            f"{hit['valid_for_main_result']} | {hit['trigger_condition'].replace('|', '/')} |"
        )
    lines.extend(
        [
            "",
            "## Validity Classification",
            "",
            "- Full FAPMatcher: INVALID currently; missing frozen GMatcher local-subgraph adapter and diffusion node forgetting.",
            "- FAPMatcher-pruning-ablation: PARTIAL; candidate pruning / strict-mask style code exists but is not full adaptive partitioning.",
            "- SuperGlue-filter: INVALID_FOR_MAIN_RESULT.",
            "- Affinity Top-k: ABLATION_ONLY.",
            "- Random Top-k: ABLATION_ONLY.",
            "",
            "## Exact Code Changes Required Before Metric Tuning",
            "",
            "1. Implement a ScanNet graph adapter that feeds local subgraphs into the frozen original GMatcher/GMTracker solver without changing protected files.",
            "2. Add a real diffusion/counterfactual node embedding generator or mark node forgetting as ablation-only.",
            "3. Implement Student feature extraction parity for GMatcher graph summaries and use it only to select forgetting probe targets.",
            "4. Wire clean-vs-forgotten matching distributions into node_sensitivity and edge_sensitivity.",
            "5. Use measured sensitivity, not importance, in sensitivity-weighted adaptive partitioning.",
            "6. Run frozen GMatcher inside each local subgraph and aggregate local assignments.",
            "7. Keep SuperGlue/descriptor top-k/filter outputs out of the full-method main result table.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="outputs/fgap_gmatcher_mini")
    parser.add_argument("--teacher_dir", default="outputs/fgap_stage7a_llm_guided_fgap_api_budget")
    parser.add_argument("--student_dir", default="outputs/fgap_stage7b_llm_distillation/models")
    parser.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    parser.add_argument("--image_root", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_images")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    diff = protected_diff()
    if diff:
        write_text(os.path.join(args.output_dir, "method_fidelity_audit.md"), "# BLOCKED\n\nProtected source files have uncommitted diffs.\n")
        print("METHOD FIDELITY STATUS: FAIL")
        print("protected source diff status: DIRTY")
        return 2
    adapter = GMatcherMiniAdapter(strict_method=True, allow_fallback=False)
    ts_audit = audit_teacher_student_availability(args.teacher_dir, args.student_dir)
    pair_audit = audit_pair_list(args.pair_list, args.image_root, args.output_dir)
    hits = fallback_scan()
    report = build_report(args, hits, pair_audit, adapter.metadata_dict(), ts_audit)
    write_text(os.path.join(args.output_dir, "method_fidelity_audit.md"), report)
    write_text(os.path.join(args.output_dir, "gmatcher_fapmatcher_method_fidelity_report.md"), report)
    print("METHOD FIDELITY STATUS: PARTIAL")
    print("protected source diff status: CLEAN")
    print(f"original GMatcher usage status: available={adapter.metadata.original_solver_available}, used=False")
    print("fallback status: blocked for strict main result")
    print(f"teacher/student status: {ts_audit['teacher_status']} / {ts_audit['student_status']}")
    print("importance-vs-sensitivity separation status: ENFORCED_IN_STRICT_MODULES")
    print("diffusion node forgetting status: DIFFUSION_NODE_FORGETTING_MISSING")
    print("edge forgetting status: IMPLEMENTED_NOT_FULLY_WIRED")
    print("sensitivity estimation status: API_EXISTS_NOT_WIRED_TO_ORIGINAL_SOLVER")
    print("sensitivity-weighted partitioning status: IMPLEMENTED_NOT_ACTIVE")
    print("local subgraph matching status: MISSING_ORIGINAL_SOLVER_ADAPTER")
    print("metric validity status: Stage4 AUC/P/MS valid as mini support, invalid as full FAPMatcher")
    print("valid methods for main result: none yet")
    print("invalid methods and reasons: SuperGlue-filter/descriptor-topk/fallback are INVALID_FOR_MAIN_RESULT")
    print("whether metric tuning can start: NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

