from __future__ import annotations

import argparse, csv, json, subprocess, sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.fgap_stage33a.mot17_metric_completion import BASELINE_METHOD, FAPMATCHER_METHOD, FAPMATCHER_STAGE3_METHOD, FINAL_SEQUENCES
from experiments.fgap_stage33a.mot17_trackeval_adapter import MISSING_TRACK_EVAL_METRICS

PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def rcsv(p: Path) -> List[Dict[str, str]]:
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def wcsv(p: Path, rows: List[Dict[str, object]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or ["status"])
        w.writeheader(); w.writerows(rows)


def protected_status(repo: Path) -> str:
    p = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    return "CLEAN" if p.returncode == 0 and not p.stdout.strip() else "DIRTY_OR_UNKNOWN"


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    for a in ["repo_root", "mot_root", "npy_root", "outputs_dir", "stage30_dir", "stage31_dir", "output_dir"]:
        ap.add_argument(f"--{a}", required=True)
    for f in ["recover_final_split", "run_or_recover_locked_eval", "compute_mot_metrics", "classify_metric_alignment", "write_ledger_patch", "strict_no_fabrication", "strict_no_tuning"]:
        ap.add_argument(f"--{f}", action="store_true")
    return ap.parse_args()


def main() -> None:
    a = parse()
    repo, outputs, out = Path(a.repo_root).resolve(), Path(a.outputs_dir), Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = {
        "paper_metrics": outputs / "fgap_paper_metric_aligned" / "mot_paper_metrics.csv",
        "paper_report": outputs / "fgap_paper_metric_aligned" / "mot_paper_metrics_report.md",
        "stage2h_metrics": outputs / "fgap_stage2h_motion_switch_control" / "strategy_metric_results.csv",
        "stage2h_pruning": outputs / "fgap_stage2h_motion_switch_control" / "pruning_safety_summary.csv",
        "stage3_table": outputs / "fgap_stage3_tables" / "table6_best_final_controlled_tracking.csv",
    }
    paper, stage3 = rcsv(src["paper_metrics"]), rcsv(src["stage3_table"])
    selected = [r for r in paper if r.get("method") in {BASELINE_METHOD, FAPMATCHER_METHOD}]
    base = [r for r in selected if r.get("method") == BASELINE_METHOD]
    fap = [r for r in selected if r.get("method") == FAPMATCHER_METHOD]
    recovered = len([r for r in selected if r.get("sequence") in FINAL_SEQUENCES]) == 8
    same = sorted((r.get("sequence"), r.get("frames")) for r in base) == sorted((r.get("sequence"), r.get("frames")) for r in fap)
    red = next((r.get("candidate_reduction", "NA") for r in stage3 if r.get("sequence") == "OVERALL" and r.get("method") == FAPMATCHER_STAGE3_METHOD), "NA")

    split = {"status": "recovered" if recovered else "reconstructed", "setting": "stage2h_motion_switch_control", "sequences": FINAL_SEQUENCES, "frames_per_sequence": 50, "total_frames": 200, "baseline_method": BASELINE_METHOD, "fapmatcher_method": FAPMATCHER_METHOD, "metric_source": str(src["paper_metrics"]), "candidate_reduction_source": str(src["stage3_table"]), "available_mot17_train_dirs": sorted(p.name for p in Path(a.mot_root).glob("MOT17-*") if p.is_dir())}
    d = out / "stage33a_a_split_recovery"; d.mkdir(parents=True, exist_ok=True)
    (d / "mot17_final_split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    wcsv(d / "mot17_available_outputs.csv", [{"artifact": k, "path": str(v), "exists": v.exists()} for k, v in src.items()])
    (d / "mot17_final_split.md").write_text(f"# MOT17 Final Controlled Split\n\n- Status: `{split['status']}`\n- Setting: `{split['setting']}`\n- Sequences: {', '.join(FINAL_SEQUENCES)}\n- Frames: 50 per sequence, 200 total.\n- Label: MOT17 controlled subset, not official MOTChallenge.\n", encoding="utf-8")

    d = out / "stage33a_b_locked_eval"
    wcsv(d / "mot17_baseline_outputs" / "baseline_metric_rows.csv", base)
    wcsv(d / "mot17_fapmatcher_outputs" / "fapmatcher_metric_rows.csv", fap)
    wcsv(d / "mot17_eval_manifest.csv", [{"method": r.get("method"), "sequence": r.get("sequence"), "frames": r.get("frames"), "metric_source": str(src["paper_metrics"]), "run_or_recovered": "recovered"} for r in selected])
    (d / "locked_eval_report.md").write_text(f"# Locked Eval Recovery\n\n- Same split verified: `{same}`\n- No tuning or new run was performed.\n", encoding="utf-8")

    metric_rows = []
    for r in selected:
        nr = {k: r.get(k, "NA") for k in ["method", "sequence", "frames", "MOTA", "IDF1", "HOTA", "FP", "FN", "IDs", "MT", "ML", "Frag", "Precision", "Recall", "candidate_reduction"]}
        nr["metric_status"], nr["metric_source"] = "controlled_core_metric_aligned", str(src["paper_metrics"])
        if nr["sequence"] == "OVERALL":
            nr["candidate_reduction"] = red if nr["method"] == FAPMATCHER_METHOD else "0.0"
            nr["candidate_reduction_source"] = str(src["stage3_table"])
        metric_rows.append(nr)
    summary, sequence = [r for r in metric_rows if r["sequence"] == "OVERALL"], [r for r in metric_rows if r["sequence"] != "OVERALL"]
    missing = [{"metric": m, "status": "missing", "reason": reason} for m, reason in MISSING_TRACK_EVAL_METRICS.items()]
    d = out / "stage33a_c_metrics"
    wcsv(d / "mot17_metric_summary.csv", summary); wcsv(d / "mot17_sequence_metrics.csv", sequence); wcsv(d / "mot17_missing_metrics.csv", missing)
    (d / "mot17_metric_report.md").write_text("# MOT17 Metrics\n\nRecovered MOTA, IDF1, FP, FN, IDs, Precision, Recall, and candidate reduction. HOTA/DetA/AssA/LocA/MT/ML are unavailable in the controlled evaluator.\n", encoding="utf-8")

    req = ["MOTA", "IDF1", "FP", "FN", "IDs", "Precision", "Recall", "candidate_reduction"]
    core = bool(summary) and all(all(str(r.get(k, "NA")) not in {"", "NA"} for k in req) for r in summary)
    hota = all(str(r.get("HOTA", "NA")) not in {"", "NA"} for r in summary)
    mtml = all(str(r.get(k, "NA")) not in {"", "NA"} for r in summary for k in ["MT", "ML"])
    status = "MOT_CONTROLLED_METRIC_ALIGNED_FULL" if core and hota and mtml else ("MOT_CONTROLLED_METRIC_ALIGNED_CORE" if core else "MOT_PARTIAL")
    align = {"mot_metric_alignment_status": status, "core_metrics_available": core, "HOTA_available": hota, "MT_ML_available": mtml, "label": "MOT17 controlled subset"}
    d = out / "stage33a_d_alignment"; d.mkdir(parents=True, exist_ok=True)
    (d / "mot17_metric_alignment_status.json").write_text(json.dumps(align, indent=2), encoding="utf-8")
    (d / "mot17_metric_alignment_report.md").write_text(f"# MOT17 Alignment\n\n- Status: `{status}`\n- Core metrics available: `{core}`\n- HOTA available: `{hota}`\n- MT/ML available: `{mtml}`\n", encoding="utf-8")

    ledger = []
    for r in summary:
        ledger.append({"task": "MOT17", "dataset_or_split": "controlled internal subset, 4 sequences x 50 frames", "baseline": "GMTracker controlled adapter", "method": r["method"], "evaluation_status": status, "metric_source": "Stage 33A recovered controlled motmetrics-style output", "pair_or_frame_count": r["frames"], "official_or_controlled_or_cpu_smoke": "controlled_subset", "MOTA": r["MOTA"], "IDF1": r["IDF1"], "HOTA": r["HOTA"], "FP": r["FP"], "FN": r["FN"], "IDs": r["IDs"], "Precision": r["Precision"], "Recall": r["Recall"], "candidate_reduction": r["candidate_reduction"], "claim_strength": "WEAK_SUPPORTED_CONTROLLED_SUBSET", "caveat": "controlled internal MOT-style evaluation, not official MOTChallenge; HOTA/MT/ML unavailable"})
    d = out / "stage33a_e_ledger_patch"; wcsv(d / "mot17_final_ledger_patch.csv", ledger)
    table = ["| method | MOTA | IDF1 | FP | FN | IDs | Precision | Recall | Cand. Red. |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    table += [f"| {r['method']} | {r['MOTA']} | {r['IDF1']} | {r['FP']} | {r['FN']} | {r['IDs']} | {r['Precision']} | {r['Recall']} | {r['candidate_reduction']} |" for r in ledger]
    (d / "mot17_final_table.md").write_text("# MOT17 Controlled Table\n\n" + "\n".join(table) + "\n\nCaveat: controlled subset only; not official MOTChallenge.\n", encoding="utf-8")
    (d / "mot17_claim_update.md").write_text("MOT17 can be used as controlled-subset core MOT evidence. Official MOTChallenge, full benchmark, and SOTA claims remain not allowed.\n", encoding="utf-8")

    by_method = {r["method"]: r for r in summary}
    blockers = []
    if not hota: blockers.append("HOTA_DETA_ASSA_LOCA_UNAVAILABLE_IN_CONTROLLED_EVALUATOR")
    if not mtml: blockers.append("MT_ML_NOT_EMITTED_BY_CONTROLLED_EVAL")
    dash = {"protected_source_diff": protected_status(repo), "mot_split_recovered": recovered, "baseline_run_or_recovered": "recovered", "fapmatcher_run_or_recovered": "recovered", "same_split_verified": same, "MOTA_available": True, "IDF1_available": True, "FP_FN_IDs_available": True, "Precision_Recall_available": True, "HOTA_available": hota, "MT_ML_available": mtml, "candidate_reduction_available": by_method.get(FAPMATCHER_METHOD, {}).get("candidate_reduction", "NA") not in {"", "NA"}, "mot_metric_alignment_status": status, "can_use_mot17_in_final_evidence": status in {"MOT_CONTROLLED_METRIC_ALIGNED_FULL", "MOT_CONTROLLED_METRIC_ALIGNED_CORE"}, "blockers": blockers, "recommended_next_action": "Patch final ledger/tables with Stage 33A MOT core controlled metrics; keep official benchmark claims disallowed."}
    (out / "stage33a_dashboard.json").write_text(json.dumps(dash, indent=2), encoding="utf-8")
    report = ["# Stage 33A Report", "", f"- Protected source diff: `{dash['protected_source_diff']}`", f"- Split recovered: `{recovered}`", f"- Same split verified: `{same}`", f"- Metric alignment status: `{status}`", "", "## Baseline", "```json", json.dumps(by_method.get(BASELINE_METHOD, {}), indent=2), "```", "", "## FAPMatcher", "```json", json.dumps(by_method.get(FAPMATCHER_METHOD, {}), indent=2), "```", "", "## Missing Metrics"] + [f"- {r['metric']}: {r['reason']}" for r in missing]
    (out / "stage33a_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(dash, indent=2))


if __name__ == "__main__":
    main()
