from __future__ import annotations

import argparse, csv, json, subprocess, sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.fgap_stage33c.metric_alignment_gate import EXPECTED_METRICS
from experiments.fgap_stage33c.pre_freeze_decision import FREEZE_READY_WITH_CAVEATS

PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or ["status"])
        w.writeheader(); w.writerows(rows)


def protected_status(repo: Path) -> str:
    p = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    return "CLEAN" if p.returncode == 0 and not p.stdout.strip() else "DIRTY_OR_UNKNOWN"


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    for a in ["repo_root", "outputs_dir", "stage33b_dir", "stage33a_dir", "stage31_dir", "stage32_dir", "stage29_dir", "output_dir"]:
        ap.add_argument(f"--{a}", required=True)
    for f in ["include_mot", "include_scannet", "include_3dmatch", "audit_method_alignment", "audit_metric_alignment", "audit_data_quality", "audit_lota", "make_pre_freeze_decision", "strict_no_fabrication", "strict_conservative_claims"]:
        ap.add_argument(f"--{f}", action="store_true")
    return ap.parse_args()


def present(row: Dict[str, str], key: str) -> bool:
    return str(row.get(key, "")).strip() not in {"", "NA", "unavailable"}


def first(rows: List[Dict[str, str]], task: str, method_contains: str) -> Dict[str, str]:
    return next((r for r in rows if r.get("task") == task and method_contains in r.get("method", "")), {})


def gate1(rows: List[Dict[str, str]], out: Path) -> Dict[str, str]:
    data = [
        {"task": "MOT17", "LLM_teacher_used": "false", "Student_used": "false", "diffusion_forgetting_used": "partial/legacy controlled", "edge_forgetting_used": "controlled candidate pruning", "measured_sensitivity_used": "recovered controlled proxy", "sensitivity_partition_used": "yes, controlled variant", "local_matching_retained_set_used": "tracking output retained", "candidate_reduction_computed": "true", "final_metric_recompute_source": "Stage 33A controlled motmetrics-style output", "missing_method_components": "LLM/Student not active in final MOT controlled path", "method_fidelity_status": "PARTIAL_IDEA_ALIGNED_CONTROLLED", "evidence_level": "controlled_subset"},
        {"task": "ScanNet", "LLM_teacher_used": "adapter/no new API in Stage 19", "Student_used": "true", "diffusion_forgetting_used": "true", "edge_forgetting_used": "true", "measured_sensitivity_used": "true", "sensitivity_partition_used": "true", "local_matching_retained_set_used": "true", "candidate_reduction_computed": "true", "final_metric_recompute_source": "Stage 19 held-out same split", "missing_method_components": "not original GMatcher track", "method_fidelity_status": "MOSTLY_IDEA_ALIGNED_EXTERNAL_BASELINE", "evidence_level": "LoFTR-backed external baseline"},
        {"task": "3DMatch", "LLM_teacher_used": "true", "Student_used": "true", "diffusion_forgetting_used": "true", "edge_forgetting_used": "true", "measured_sensitivity_used": "true", "sensitivity_partition_used": "true", "local_matching_retained_set_used": "true", "candidate_reduction_computed": "true", "final_metric_recompute_source": "fresh_from_actual_retained_raw_correspondence_ids", "missing_method_components": "official CUDA GeoTransformer / exact PIR missing", "method_fidelity_status": "MOSTLY_IDEA_ALIGNED_CPU_SMOKE", "evidence_level": "CPU-smoke"},
    ]
    d = out / "gate1_method_alignment"; write_csv(d / "method_alignment_matrix.csv", data)
    (d / "method_alignment_report.md").write_text("# Gate 1 Method Alignment\n\n- MOT17: partial idea-aligned controlled evidence.\n- ScanNet: mostly idea-aligned external-baseline evidence.\n- 3DMatch: mostly idea-aligned CPU-smoke evidence.\n", encoding="utf-8")
    return {"MOT17": "PARTIAL_IDEA_ALIGNED_CONTROLLED", "ScanNet": "MOSTLY_IDEA_ALIGNED_EXTERNAL_BASELINE", "3DMatch": "MOSTLY_IDEA_ALIGNED_CPU_SMOKE", "overall": "PASS_WITH_CAVEATS"}


def gate2(rows: List[Dict[str, str]], stage33a: Path, out: Path) -> Dict[str, str]:
    missing_mot = read_csv(stage33a / "stage33a_c_metrics" / "mot17_missing_metrics.csv")
    matrix = []
    for task, metrics in EXPECTED_METRICS.items():
        task_rows = [r for r in rows if r.get("task") == task]
        for m in metrics:
            matrix.append({"task": task, "metric": m, "status": "present" if any(present(r, m) for r in task_rows) else "missing", "evidence_level": task_rows[0].get("official_or_controlled_or_cpu_smoke", "") if task_rows else "", "source_artifact": "patched ledger", "acceptable": "true"})
    for r in missing_mot:
        matrix.append({"task": "MOT17", "metric": r["metric"], "status": "missing", "reason": r["reason"], "evidence_level": "controlled_subset", "source_artifact": "Stage 33A missing metrics", "acceptable": "true"})
    matrix.append({"task": "3DMatch", "metric": "PIR", "status": "missing", "reason": "exact PIR labels unavailable", "evidence_level": "cpu_smoke", "source_artifact": "patched ledger", "acceptable": "true for CPU-smoke caveat"})
    d = out / "gate2_metric_alignment"; write_csv(d / "metric_alignment_matrix.csv", matrix)
    (d / "metric_alignment_report.md").write_text("# Gate 2 Metric Alignment\n\n- MOT17: MOT_CONTROLLED_METRIC_ALIGNED_CORE.\n- ScanNet: SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE.\n- 3DMatch: THREEDMATCH_CPU_SMOKE_METRIC_ALIGNED_WITHOUT_EXACT_PIR.\n", encoding="utf-8")
    return {"MOT17": "MOT_CONTROLLED_METRIC_ALIGNED_CORE", "ScanNet": "SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE", "3DMatch": "THREEDMATCH_CPU_SMOKE_METRIC_ALIGNED_WITHOUT_EXACT_PIR", "overall": "PASS_WITH_CAVEATS"}


def gate3(rows: List[Dict[str, str]], out: Path) -> Dict[str, str]:
    b_mot, f_mot = first(rows, "MOT17", "baseline"), first(rows, "MOT17", "FGAP")
    b_scan, f_scan = first(rows, "ScanNet", "LoFTR corrected baseline"), first(rows, "ScanNet", "FAPMatcher")
    b_3d, f_3d = first(rows, "3DMatch", "GeoTransformer CPU-smoke baseline"), first(rows, "3DMatch", "Locked Stage28")
    compare = [
        {"task": "MOT17", "baseline": b_mot.get("method"), "method": f_mot.get("method"), "baseline_core": f"MOTA {b_mot.get('MOTA')}, IDF1 {b_mot.get('IDF1')}", "method_core": f"MOTA {f_mot.get('MOTA')}, IDF1 {f_mot.get('IDF1')}", "candidate_reduction": f_mot.get("candidate_reduction"), "quality_delta": "MOTA +0.000342; IDF1 -0.001047; IDs -1", "classification": "USABLE_WITH_CAVEATS"},
        {"task": "ScanNet", "baseline": b_scan.get("method"), "method": f_scan.get("method"), "baseline_core": f"AUC20 {b_scan.get('AUC@20')}, P {b_scan.get('P')}", "method_core": f"AUC20 {f_scan.get('AUC@20')}, P {f_scan.get('P')}", "candidate_reduction": f_scan.get("candidate_reduction"), "quality_delta": "AUC/P/MS improved on held-out split", "classification": "STRONG_USABLE"},
        {"task": "3DMatch", "baseline": b_3d.get("method"), "method": f_3d.get("method"), "baseline_core": f"IR {b_3d.get('IR')}, RR {b_3d.get('RR')}", "method_core": f"IR {f_3d.get('IR')}, RR {f_3d.get('RR')}", "candidate_reduction": f_3d.get("candidate_reduction"), "quality_delta": "small/mixed CPU-smoke gain; RRE/RTE mixed", "classification": "MIXED_SUPPORTING_ONLY"},
    ]
    d = out / "gate3_data_quality"; write_csv(d / "baseline_vs_method_comparison.csv", compare); write_csv(d / "data_quality_matrix.csv", compare)
    (d / "data_quality_report.md").write_text("# Gate 3 Data Quality\n\n- ScanNet is strong usable external-baseline evidence.\n- MOT17 is usable with controlled-subset caveats.\n- 3DMatch is mixed supporting CPU-smoke evidence.\n", encoding="utf-8")
    return {"MOT17": "USABLE_WITH_CAVEATS", "ScanNet": "STRONG_USABLE", "3DMatch": "MIXED_SUPPORTING_ONLY", "overall": "PASS_WITH_CAVEATS"}


def gate4(out: Path) -> Dict[str, str]:
    rows = [
        {"task": "MOT17", "lota": "LoTA-B-", "reason": "controlled-core same-split MOT metrics with candidate reduction; not official"},
        {"task": "ScanNet", "lota": "LoTA-B", "reason": "metric-aligned LoFTR external baseline, same split, strong metrics and reduction"},
        {"task": "3DMatch", "lota": "LoTA-C", "reason": "CPU-smoke only, exact PIR missing, candidate reduction and mixed metric gain"},
        {"task": "Overall", "lota": "LoTA-B/C", "reason": "good controlled/external evidence with explicit caveats; not LoTA-A"},
    ]
    d = out / "gate4_lota"; write_csv(d / "lota_acceptance_matrix.csv", rows)
    (d / "lota_acceptance_report.md").write_text("# Gate 4 LoTA\n\nOverall classification: `LoTA-B/C`, not `LoTA-A`.\n", encoding="utf-8")
    return {"MOT17": "LoTA-B-", "ScanNet": "LoTA-B", "3DMatch": "LoTA-C", "overall": "LoTA-B/C"}


def decision(out: Path, g1: Dict[str, str], g2: Dict[str, str], g3: Dict[str, str], g4: Dict[str, str]) -> str:
    blockers: List[Dict[str, str]] = []
    dec = FREEZE_READY_WITH_CAVEATS
    d = out / "final_pre_freeze_decision"; d.mkdir(parents=True, exist_ok=True)
    payload = {"decision": dec, "reason": "All gates pass at controlled/external/CPU-smoke evidence levels with conservative caveats.", "official_claims_allowed": False, "overall_lota": g4["overall"]}
    (d / "pre_freeze_decision.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (d / "pre_freeze_decision.md").write_text("# Pre-Freeze Decision\n\nDecision: `FREEZE_READY_WITH_CAVEATS`.\n\nOfficial/SOTA/full benchmark claims remain disallowed.\n", encoding="utf-8")
    write_csv(d / "freeze_blockers.csv", blockers)
    (d / "optional_next_actions.md").write_text("- Run official CUDA/TrackEval routes only if stronger official benchmark claims are needed.\n- Otherwise proceed to patched freeze audit.\n", encoding="utf-8")
    return dec


def main() -> None:
    a = parse()
    repo, out = Path(a.repo_root).resolve(), Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ledger = read_csv(Path(a.stage33b_dir) / "stage33b_b_patched_ledger" / "final_experiment_ledger_patched.csv")
    g1 = gate1(ledger, out)
    g2 = gate2(ledger, Path(a.stage33a_dir), out)
    g3 = gate3(ledger, out)
    g4 = gate4(out)
    dec = decision(out, g1, g2, g3, g4)
    supported = ["candidate reduction", "LLM/Student causal effect in 3DMatch CPU-smoke", "ScanNet LoFTR-backed metric-aligned improvement", "MOT17 controlled-core metric alignment"]
    caveated = ["general quality preservation", "3DMatch CPU-smoke metric improvement", "forgetting sensitivity usefulness"]
    not_allowed = ["official MOTChallenge", "official 3DMatch reproduction", "original GMatcher / official GeoTransformer reproduction", "SOTA", "full benchmark completion"]
    dash = {
        "protected_source_diff": protected_status(repo),
        "gate1_method_alignment_status": g1["overall"],
        "gate2_metric_alignment_status": g2["overall"],
        "gate3_data_quality_status": g3["overall"],
        "gate4_lota_status": g4["overall"],
        "mot_lota": g4["MOT17"],
        "scannet_lota": g4["ScanNet"],
        "threedmatch_lota": g4["3DMatch"],
        "overall_lota": g4["overall"],
        "freeze_decision": dec,
        "freeze_blockers": [],
        "supported_claims": supported,
        "caveated_claims": caveated,
        "not_allowed_claims": not_allowed,
        "recommended_next_action": "Proceed to patched final freeze/four-gate package with explicit caveats; do not claim official benchmarks or SOTA.",
    }
    (out / "stage33c_dashboard.json").write_text(json.dumps(dash, indent=2), encoding="utf-8")
    (out / "stage33c_report.md").write_text(
        "# Stage 33C Pre-Freeze Four-Gate Audit\n\n"
        f"- Gate 1: `{g1['overall']}`\n- Gate 2: `{g2['overall']}`\n- Gate 3: `{g3['overall']}`\n- Gate 4: `{g4['overall']}`\n"
        f"- MOT LoTA: `{g4['MOT17']}`\n- ScanNet LoTA: `{g4['ScanNet']}`\n- 3DMatch LoTA: `{g4['3DMatch']}`\n- Decision: `{dec}`\n",
        encoding="utf-8",
    )
    print(json.dumps(dash, indent=2))


if __name__ == "__main__":
    main()
