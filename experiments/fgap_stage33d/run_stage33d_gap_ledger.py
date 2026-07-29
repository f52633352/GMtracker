from __future__ import annotations

import argparse, csv, json, subprocess, sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.fgap_stage33d.freeze_acceptance_advisor import FREEZE_RECOMMENDATION
from experiments.fgap_stage33d.requirement_gap_ledger import CORE_REQUIREMENTS, METRIC_REQUIREMENTS, REPRO_REQUIREMENTS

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
    for a in ["repo_root", "outputs_dir", "stage33c_dir", "stage33b_dir", "stage33a_dir", "stage31_dir", "stage32_dir", "stage30_dir", "stage29_dir", "output_dir"]:
        ap.add_argument(f"--{a}", required=True)
    for f in ["include_mot", "include_scannet", "include_3dmatch", "build_requirement_inventory", "build_status_matrix", "compare_original_plan", "audit_lota_gap", "make_freeze_advisor", "strict_no_fabrication", "strict_conservative_claims"]:
        ap.add_argument(f"--{f}", action="store_true")
    return ap.parse_args()


def present(row: Dict[str, str], key: str) -> bool:
    return str(row.get(key, "")).strip() not in {"", "NA", "unavailable"}


def inventory(out: Path) -> List[Dict[str, object]]:
    rows = []
    for r in CORE_REQUIREMENTS:
        rows.append({"category": "core_method", "requirement": r})
    for task, metrics in METRIC_REQUIREMENTS.items():
        for m in metrics:
            rows.append({"category": "metric", "dataset": task, "requirement": m})
    for r in REPRO_REQUIREMENTS:
        rows.append({"category": "reproduction", "requirement": r})
    d = out / "part_a_requirement_inventory"
    write_csv(d / "requirement_inventory.csv", rows)
    (d / "requirement_inventory.md").write_text("# Requirement Inventory\n\n" + "\n".join(f"- {r.get('category')}: {r.get('dataset', '')} {r['requirement']}" for r in rows) + "\n", encoding="utf-8")
    return rows


def status_matrix(ledger: List[Dict[str, str]], out: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for task in ["MOT17", "ScanNet", "3DMatch"]:
        task_rows = [r for r in ledger if r.get("task") == task]
        method_row = next((r for r in task_rows if float(r.get("candidate_reduction") or 0) > 0), task_rows[0] if task_rows else {})
        for req in CORE_REQUIREMENTS:
            status, reason, detail = "NOT_APPLICABLE", "", ""
            if task == "MOT17":
                if req in ["candidate reduction", "local matching / aggregation"]:
                    status, detail = "IMPLEMENTED_WITH_CAVEAT", "controlled tracking output with candidate reduction"
                elif req in ["edge forgetting", "sensitivity-weighted partition", "measured sensitivity", "importance vs sensitivity separation"]:
                    status, detail = "PARTIALLY_IMPLEMENTED", "recovered controlled/proxy path; final MOT path lacks full LLM/Student chain"
                elif req in ["LLM Teacher", "Student importance", "diffusion-style node forgetting", "fresh metrics from actual retained IDs where applicable"]:
                    status, reason, detail = "NOT_IMPLEMENTED", "PREVIOUSLY_DEPRIORITIZED_BY_USER", "final MOT completion focused on metric alignment, not LLM/Student chain"
            elif task == "ScanNet":
                if req == "LLM Teacher":
                    status, detail = "IMPLEMENTED_WITH_CAVEAT", "adapter/no new API in Stage 19"
                elif req == "fresh metrics from actual retained IDs where applicable":
                    status, detail = "IMPLEMENTED_WITH_CAVEAT", "same split metric-aligned evaluation; retained-ID concept applies primarily to 3DMatch raw correspondences"
                else:
                    status, detail = "FULLY_IMPLEMENTED", "FAPMatcher-LoFTR chain used on same held-out split"
            else:
                if req == "fresh metrics from actual retained IDs where applicable":
                    status, detail = "FULLY_IMPLEMENTED", "Stage 27-29 fresh metrics from actual retained raw correspondence IDs"
                else:
                    status, detail = "IMPLEMENTED_WITH_CAVEAT", "implemented under CPU-smoke adapter, not official CUDA"
            rows.append({"dataset": task, "requirement_type": "core_method", "requirement": req, "status": status, "reason_category": reason, "detail": detail})
        for m in METRIC_REQUIREMENTS[task]:
            status, reason, detail = "FULLY_IMPLEMENTED", "", "present in patched ledger"
            if task == "MOT17" and m in {"HOTA", "MT", "ML"}:
                status, reason, detail = "NOT_IMPLEMENTED", "TOOL_UNAVAILABLE" if m == "HOTA" else "TOOL_UNAVAILABLE", "controlled evaluator did not emit this metric"
            if task == "3DMatch" and m == "PIR":
                status, reason, detail = "NOT_IMPLEMENTED", "METRIC_LABEL_UNAVAILABLE", "exact PIR/overlap labels unavailable; PIR_proxy not used"
            rows.append({"dataset": task, "requirement_type": "metric", "requirement": m, "status": status, "reason_category": reason, "detail": detail})
    repro = [
        ("ScanNet", "original ScanNet/GMatcher track", "NOT_IMPLEMENTED", "ORIGINAL_REPO_OR_ASSET_NOT_FOUND", "Stage 17/18 failed to locate official original track; external LoFTR baseline substituted"),
        ("3DMatch", "original 3DMatch/GeoTransformer official CUDA track", "NOT_IMPLEMENTED", "LOCAL_ENVIRONMENT_BLOCKED", "official CUDA extension blocked by CPU torch/nvcc/CUDA_HOME/MSVC limitations; CPU-smoke adapter used"),
        ("MOT17", "MOT official benchmark if required", "NOT_IMPLEMENTED", "REPRO_COMMAND_MISSING", "controlled subset completed; official MOTChallenge route not run"),
        ("all", "same-split baseline vs method", "FULLY_IMPLEMENTED", "", "same split verified or locked for current evidence level"),
        ("3DMatch", "final locked rerun", "FULLY_IMPLEMENTED", "", "Stage 32 3DMatch locked rerun matched ledger"),
        ("MOT17/ScanNet", "final locked rerun", "PARTIALLY_IMPLEMENTED", "REPRO_COMMAND_MISSING", "Stage 32 could not rerun MOT/ScanNet due missing concrete final rerun commands"),
    ]
    for dataset, req, status, reason, detail in repro:
        rows.append({"dataset": dataset, "requirement_type": "reproduction", "requirement": req, "status": status, "reason_category": reason, "detail": detail})
    d = out / "part_b_status_matrix"
    write_csv(d / "implementation_status_matrix.csv", rows)
    (d / "implementation_status_report.md").write_text("# Implementation Status\n\nNon-full items are classified with explicit reason categories in `implementation_status_matrix.csv`.\n", encoding="utf-8")
    return rows


def original_plan(out: Path) -> None:
    d = out / "part_c_original_plan_comparison"; d.mkdir(parents=True, exist_ok=True)
    mot = """# MOT17 Original-Plan Gap

- Original intended experiment: MOT-style tracking baseline vs FAPMatcher with paper-style MOT metrics, ideally official if available.
- Current method: controlled internal subset, baseline_full_gm_adapter vs FGAP_adaptive_k_affinity_motion_union.
- Metrics: MOTA, IDF1, FP, FN, IDs, Precision, Recall, candidate reduction. HOTA/MT/ML missing.
- Data/split: MOT17-02/05/09/10, 50 frames each, 200 total.
- Result: small MOTA gain, one fewer ID switch, slight IDF1 drop, 33.0% candidate reduction.
- Missing/why: official MOTChallenge and HOTA/MT/ML are unavailable because no final official command/TrackEval route is present and controlled evaluator does not emit them.
- Usable: yes, controlled-subset evidence only.
- Full alignment requires official MOTChallenge/TrackEval route and HOTA/MT/ML outputs.
"""
    scan = """# ScanNet Original-Plan Gap

- Original intended experiment: original GMatcher/ScanNet track with original repo/checkpoint/config/eval.
- Current method: LoFTR-backed metric-aligned external baseline vs FAPMatcher-LoFTR on held-out ScanNet-mini 6 pairs.
- Metrics: AUC@5/10/20, P, MS, candidate reduction.
- Result: FAPMatcher-LoFTR improves AUC/P/MS while reducing LoFTR candidate graph by about 25%.
- Missing/why: original ScanNet/GMatcher track not found in local or external discovery; legitimate external baseline substituted by user decision.
- Usable: yes, strong metric-aligned external-baseline evidence.
- Full alignment requires official original repo/assets/checkpoint/eval.
"""
    d3 = """# 3DMatch Original-Plan Gap

- Original intended experiment: official GeoTransformer/3DMatch track with CUDA extension, official data/labels, PIR/FMR/IR/RR/RRE/RTE.
- Current method: GeoTransformer CPU-smoke adapter on all 80 recovered local pairs, with FAPMatcher LLM/Student locked config.
- Metrics: FMR, IR, RR, RRE, RTE, candidate reduction from fresh retained raw correspondence IDs. Exact PIR missing.
- Result: 60% candidate reduction, small/mixed metric gain; CPU-smoke only.
- Missing/why: official CUDA extension blocked by local CUDA/nvcc/MSVC/PyTorch setup; exact PIR labels unavailable.
- Usable: supporting CPU-smoke evidence only.
- Full alignment requires CUDA-capable official extension run and exact PIR/overlap labels.
"""
    (d / "mot17_original_plan_gap.md").write_text(mot, encoding="utf-8")
    (d / "scannet_original_plan_gap.md").write_text(scan, encoding="utf-8")
    (d / "threedmatch_original_plan_gap.md").write_text(d3, encoding="utf-8")
    (d / "original_plan_gap_summary.md").write_text("# Original Plan Gap Summary\n\n- MOT17: controlled-core complete, official/HOTA gap remains.\n- ScanNet: external LoFTR substitution, original GMatcher gap remains.\n- 3DMatch: CPU-smoke only, official CUDA/PIR gap remains.\n", encoding="utf-8")


def lota_gap(out: Path) -> List[Dict[str, object]]:
    rows = [
        {"dataset": "MOT17", "current_lota": "LoTA-B-", "target_lota_if_official_completed": "LoTA-A/B", "gap_to_target": "official MOTChallenge/HOTA missing", "acceptable_for_current_paper": True, "blocking_freeze": False},
        {"dataset": "ScanNet", "current_lota": "LoTA-B", "target_lota_if_official_completed": "LoTA-A", "gap_to_target": "original GMatcher track missing", "acceptable_for_current_paper": True, "blocking_freeze": False},
        {"dataset": "3DMatch", "current_lota": "LoTA-C", "target_lota_if_official_completed": "LoTA-A/B", "gap_to_target": "official CUDA/PIR missing", "acceptable_for_current_paper": True, "blocking_freeze": False},
        {"dataset": "Overall", "current_lota": "LoTA-B/C", "target_lota_if_official_completed": "LoTA-A", "gap_to_target": "no official full benchmark/original reproduction", "acceptable_for_current_paper": True, "blocking_freeze": False},
    ]
    d = out / "part_d_lota_gap"; write_csv(d / "lota_gap_matrix.csv", rows)
    (d / "lota_gap_report.md").write_text("# LoTA Gap\n\nCurrent evidence is acceptable for a caveated paper target but not for official/full benchmark claims.\n", encoding="utf-8")
    return rows


def freeze_advisor(out: Path, blockers: List[str], optional: List[str], forbidden: List[str]) -> Dict[str, object]:
    payload = {"recommendation": FREEZE_RECOMMENDATION, "caveats": ["controlled/external/CPU-smoke only", "no official/SOTA/full benchmark claims"], "blocking_gaps": blockers, "optional_strengthening_gaps": optional, "forbidden_claims": forbidden}
    d = out / "part_e_freeze_advisor"; d.mkdir(parents=True, exist_ok=True)
    (d / "freeze_advisor.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (d / "freeze_advisor.md").write_text("# Freeze Advisor\n\nRecommendation: `FREEZE_NOW_WITH_CAVEATS`.\n\nNo blocking gaps remain for a caveated freeze. Optional strengthening gaps are official MOTChallenge/HOTA, original ScanNet/GMatcher, official GeoTransformer CUDA/PIR, and concrete MOT/ScanNet locked rerun commands.\n", encoding="utf-8")
    return payload


def main() -> None:
    a = parse()
    repo, out = Path(a.repo_root).resolve(), Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ledger = read_csv(Path(a.stage33b_dir) / "stage33b_b_patched_ledger" / "final_experiment_ledger_patched.csv")
    inv = inventory(out)
    matrix = status_matrix(ledger, out)
    original_plan(out)
    lota = lota_gap(out)
    reason_counts = Counter(r["reason_category"] for r in matrix if r.get("reason_category"))
    full = sum(1 for r in matrix if r["status"] == "FULLY_IMPLEMENTED")
    partial = sum(1 for r in matrix if r["status"] in {"PARTIALLY_IMPLEMENTED", "IMPLEMENTED_WITH_CAVEAT"})
    missing = [r for r in matrix if r["status"] == "NOT_IMPLEMENTED"]
    optional = ["MOT official TrackEval/HOTA/MT/ML", "original ScanNet/GMatcher track", "official GeoTransformer CUDA extension", "exact 3DMatch PIR labels", "concrete MOT/ScanNet locked rerun commands"]
    forbidden = ["official MOTChallenge benchmark", "official 3DMatch reproduction", "original GMatcher/official GeoTransformer reproduction", "SOTA", "full benchmark completion"]
    advisor = freeze_advisor(out, [], optional, forbidden)
    dash = {
        "protected_source_diff": protected_status(repo),
        "fully_implemented_count": full,
        "partially_implemented_count": partial,
        "not_implemented_count": len(missing),
        "major_missing_items": [r["requirement"] for r in missing],
        "missing_reason_breakdown": dict(reason_counts),
        "mot_current_status": "MOT_CONTROLLED_METRIC_ALIGNED_CORE_READY",
        "scannet_current_status": "SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE_READY",
        "threedmatch_current_status": "THREEDMATCH_MIXED_CPU_SMOKE_READY",
        "overall_lota": "LoTA-B/C",
        "freeze_recommendation": advisor["recommendation"],
        "blocking_gaps": [],
        "optional_strengthening_gaps": optional,
        "forbidden_claims": forbidden,
    }
    (out / "stage33d_dashboard.json").write_text(json.dumps(dash, indent=2), encoding="utf-8")
    (out / "stage33d_report.md").write_text("# Stage 33D Gap Ledger\n\n" + json.dumps(dash, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dash, indent=2))


if __name__ == "__main__":
    main()
