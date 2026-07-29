from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.fgap_stage33b.apply_mot_patch import apply_mot_patch, read_csv, write_csv
from experiments.fgap_stage33b.final_artifact_integrity_check import run_integrity
from experiments.fgap_stage33b.rerun_consistency_lock_after_mot_patch import claim_lock, metric_lock

PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    for a in ["repo_root", "outputs_dir", "stage30_dir", "stage31_dir", "stage32_dir", "stage33a_dir", "stage29_dir", "mot_patch", "output_dir"]:
        ap.add_argument(f"--{a}", required=True)
    for f in ["check_artifact_integrity", "apply_mot_patch", "update_paper_safe_tables", "rerun_metric_consistency_lock", "rerun_claim_consistency_lock", "update_overall_pipeline_status", "strict_no_fabrication", "strict_no_new_metrics", "strict_conservative_claims"]:
        ap.add_argument(f"--{f}", action="store_true")
    return ap.parse_args()


def protected_status(repo: Path) -> str:
    p = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    return "CLEAN" if p.returncode == 0 and not p.stdout.strip() else "DIRTY_OR_UNKNOWN"


def build_tables(ledger: List[Dict[str, object]], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    main = ["| task | method | split/status | core metrics | caveat |", "|---|---|---|---|---|"]
    mot = ["| method | MOTA | IDF1 | FP | FN | IDs | Precision | Recall | Cand. Red. |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    scan = ["| method | AUC@5 | AUC@10 | AUC@20 | P | MS | Cand. Red. |", "|---|---:|---:|---:|---:|---:|---:|"]
    d3 = ["| method | FMR | IR | RR | RRE | RTE | Cand. Red. |", "|---|---:|---:|---:|---:|---:|---:|"]
    ab = ["| method | LLM | Student | diffusion | edge forgetting | measured sensitivity | partition |", "|---|---|---|---|---|---|---|"]
    caveats = ["| task | status/caveat |", "|---|---|"]
    for r in ledger:
        task = str(r.get("task"))
        caveat = str(r.get("caveat", ""))
        if task == "MOT17":
            core = f"MOTA {r.get('MOTA')}, IDF1 {r.get('IDF1')}, Cand.Red. {r.get('candidate_reduction')}"
            mot.append(f"| {r.get('method')} | {r.get('MOTA')} | {r.get('IDF1')} | {r.get('FP')} | {r.get('FN')} | {r.get('IDs')} | {r.get('Precision')} | {r.get('Recall')} | {r.get('candidate_reduction')} |")
        elif task == "ScanNet":
            core = f"AUC@20 {r.get('AUC@20')}, P {r.get('P')}, MS {r.get('MS')}, Cand.Red. {r.get('candidate_reduction')}"
            scan.append(f"| {r.get('method')} | {r.get('AUC@5')} | {r.get('AUC@10')} | {r.get('AUC@20')} | {r.get('P')} | {r.get('MS')} | {r.get('candidate_reduction')} |")
        else:
            core = f"IR {r.get('IR')}, RR {r.get('RR')}, Cand.Red. {r.get('candidate_reduction')}"
            d3.append(f"| {r.get('method')} | {r.get('FMR')} | {r.get('IR')} | {r.get('RR')} | {r.get('RRE')} | {r.get('RTE')} | {r.get('candidate_reduction')} |")
        main.append(f"| {task} | {r.get('method')} | {r.get('evaluation_status')} | {core} | {caveat} |")
        caveats.append(f"| {task} | {caveat} |")
        ab.append(f"| {r.get('method')} | {r.get('LLM_teacher_used', 'NA')} | {r.get('Student_used', 'NA')} | {r.get('diffusion_forgetting_used', 'NA')} | {r.get('edge_forgetting_used', 'NA')} | {r.get('measured_sensitivity_used', 'NA')} | {r.get('sensitivity_partition_used', 'NA')} |")
    captions = {
        "final_main_table_patched.md": "Main evidence summary. MOT is controlled subset; ScanNet is LoFTR-backed metric-aligned external baseline; 3DMatch is GeoTransformer CPU-smoke.",
        "final_mot_table_patched.md": "MOT17 controlled subset only; not official MOTChallenge.",
        "final_scannet_table_patched.md": "ScanNet LoFTR-backed metric-aligned external baseline; not original GMatcher reproduction.",
        "final_3dmatch_cpu_smoke_table_patched.md": "3DMatch GeoTransformer CPU-smoke; not official benchmark.",
        "final_ablation_table_patched.md": "Method fidelity/capability indicators from the patched ledger.",
        "final_claim_caveat_table_patched.md": "Claim caveats; official benchmark and SOTA wording remains disallowed.",
    }
    files = {
        "final_main_table_patched.md": main,
        "final_mot_table_patched.md": mot,
        "final_scannet_table_patched.md": scan,
        "final_3dmatch_cpu_smoke_table_patched.md": d3,
        "final_ablation_table_patched.md": ab,
        "final_claim_caveat_table_patched.md": caveats,
    }
    for name, lines in files.items():
        (out / name).write_text(f"# {name.replace('_', ' ').replace('.md', '')}\n\n{captions[name]}\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def overall_status(out: Path) -> Dict[str, object]:
    rows = [
        {"track": "MOT17", "status": "MOT_CONTROLLED_METRIC_ALIGNED_CORE_READY"},
        {"track": "ScanNet", "status": "SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE_READY"},
        {"track": "3DMatch", "status": "THREEDMATCH_MIXED_CPU_SMOKE_READY"},
        {"track": "Overall", "status": "CONTROLLED_AND_EXTERNAL_BASELINE_EVIDENCE_READY_WITH_CAVEATS"},
    ]
    write_csv(out / "patched_overall_pipeline_status.csv", rows)
    (out / "patched_overall_pipeline_status.md").write_text("# Patched Overall Pipeline Status\n\n" + "\n".join(f"- {r['track']}: `{r['status']}`" for r in rows) + "\n", encoding="utf-8")
    return {r["track"]: r["status"] for r in rows}


def main() -> None:
    a = parse()
    repo = Path(a.repo_root).resolve()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    integrity = run_integrity(repo, Path(a.stage29_dir), Path(a.stage31_dir), Path(a.stage32_dir), Path(a.stage33a_dir), Path(a.mot_patch), out / "stage33b_a_integrity")
    blockers: List[str] = []
    ledger: List[Dict[str, object]] = []
    if not integrity["passed"]:
        blockers.append("BLOCKED_FINAL_ARTIFACT_MISSING")
    else:
        ledger = apply_mot_patch(Path(a.stage30_dir), Path(a.mot_patch), out / "stage33b_b_patched_ledger")
        build_tables(ledger, out / "stage33b_c_patched_tables")
    metric = {"passed": False}
    claim = {"passed": False}
    status_map = {}
    if ledger:
        metric = metric_lock(out / "stage33b_b_patched_ledger" / "final_experiment_ledger_patched.csv", Path(a.stage33a_dir), Path(a.stage29_dir), out / "stage33b_d_metric_lock")
        claim = claim_lock(out / "stage33b_e_claim_lock")
        status_map = overall_status(out / "stage33b_f_overall_status")
    if not metric["passed"]:
        blockers.append("BLOCKED_PATCHED_METRIC_MISMATCH")
    if not claim["passed"]:
        blockers.append("BLOCKED_PATCHED_CLAIM_MISMATCH")
    dash = {
        "protected_source_diff": protected_status(repo),
        "artifact_integrity_passed": integrity["passed"],
        "mot_patch_applied": bool(ledger),
        "patched_ledger_created": bool(ledger),
        "patched_tables_created": bool(ledger),
        "patched_metric_consistency_passed": metric["passed"],
        "patched_claim_consistency_passed": claim["passed"],
        "mot_status": status_map.get("MOT17", "NOT_READY"),
        "scannet_status": status_map.get("ScanNet", "NOT_READY"),
        "threedmatch_status": status_map.get("3DMatch", "NOT_READY"),
        "overall_status": status_map.get("Overall", "NOT_READY"),
        "not_allowed_claims_preserved": claim["passed"],
        "blockers": blockers,
        "recommended_next_action": "Run Stage 33C Pre-Freeze Four-Gate Audit using the patched final package." if not blockers else "Inspect Stage 33B blockers before freeze.",
    }
    (out / "stage33b_dashboard.json").write_text(json.dumps(dash, indent=2), encoding="utf-8")
    (out / "stage33b_report.md").write_text(
        "# Stage 33B Report\n\n"
        f"- Protected source diff: `{dash['protected_source_diff']}`\n"
        f"- Artifact integrity passed: `{dash['artifact_integrity_passed']}`\n"
        f"- MOT patch applied: `{dash['mot_patch_applied']}`\n"
        f"- Metric consistency passed: `{dash['patched_metric_consistency_passed']}`\n"
        f"- Claim consistency passed: `{dash['patched_claim_consistency_passed']}`\n"
        f"- Overall status: `{dash['overall_status']}`\n"
        f"- Blockers: `{', '.join(blockers) if blockers else 'none'}`\n",
        encoding="utf-8",
    )
    print(json.dumps(dash, indent=2))


if __name__ == "__main__":
    main()
