from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys or ["empty"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def protected_diff_status(repo_root: Path) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo_root), text=True, capture_output=True, timeout=30)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def parse_hota(raw_rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for row in raw_rows:
        method = Path(row.get("file", "")).parent.name
        lines = row.get("raw_summary", "").strip().splitlines()
        if len(lines) < 2:
            continue
        keys = lines[0].split()
        vals = lines[1].split()
        out[method] = {k: vals[i] for i, k in enumerate(keys) if i < len(vals)}
    return out


def table(rows: List[Dict[str, object]], cols: List[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def overall_by_method(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    return {r["method"]: r for r in rows if r.get("sequence") == "OVERALL"}


def build_mot_rows(root: Path, args) -> List[Dict[str, object]]:
    core = overall_by_method(read_csv(root / args.stage38d_dir / "stage38d_b_full200_rerun" / "full200_stage36b_summary.csv"))
    mtml = overall_by_method(read_csv(root / args.stage37d_dir / "stage37d_c_mt_ml" / "mt_ml_metrics.csv")) if hasattr(args, "stage37d_dir") else {}
    if not mtml:
        mtml = overall_by_method(read_csv(root / "outputs/fgap_stage37d_mot_trackeval_feasibility/stage37d_c_mt_ml/mt_ml_metrics.csv"))
    hota = parse_hota(read_csv(root / args.stage37f_dir / "stage37f_c_hota" / "hota_metrics.csv"))
    mapping = [
        ("baseline_full_gm_adapter", "baseline_full_gm_adapter", "baseline_full_gm_adapter", "controlled subset; not official MOTChallenge"),
        ("FGAP_adaptive_k_affinity_motion_union", "Stage33A_FGAP_adaptive_k_affinity_motion_union", "Stage33A_FGAP", "practical MOT controlled row"),
        ("MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B", "Stage36B_38D_full_fidelity", "Stage36B_38D_full_fidelity", "full-fidelity method-chain evidence; quality trade-off"),
        ("confidence_top_p_same_retained", "", "confidence_top_p", "same-retained diagnostic baseline"),
        ("random_same_retained", "", "random_same_retained", "same-retained diagnostic baseline"),
    ]
    rows = []
    for core_name, mtml_name, hota_name, caveat in mapping:
        c = core.get(core_name, {})
        h = hota.get(hota_name, {})
        m = mtml.get(mtml_name, {})
        rows.append({
            "Method": core_name,
            "IDF1": c.get("IDF1", "NA"),
            "HOTA": h.get("HOTA", "UNAVAILABLE"),
            "MOTA": c.get("MOTA", "NA"),
            "MT": m.get("MT", "NA" if not mtml_name else "UNAVAILABLE"),
            "ML": m.get("ML", "NA" if not mtml_name else "UNAVAILABLE"),
            "PT": m.get("PT", "NA" if not mtml_name else "UNAVAILABLE"),
            "FP": c.get("FP", "NA"),
            "FN": c.get("FN", "NA"),
            "IDs / IDSw": c.get("IDs", "NA"),
            "AssA": h.get("AssA", "UNAVAILABLE"),
            "DetA": h.get("DetA", "UNAVAILABLE"),
            "LocA": h.get("LocA", "UNAVAILABLE"),
            "FPS": "NOT_RECORDED",
            "Candidate Reduction": c.get("candidate_reduction", "same_retained" if "same_retained" in core_name else "NA"),
            "Status / Caveat": caveat,
        })
    return rows


def build_scannet_rows(root: Path, args) -> List[Dict[str, object]]:
    d = read_json(root / args.stage37c_dir / "stage37c_dashboard.json", {})
    base = d.get("loftr_baseline_metrics", {})
    fap = d.get("fapmatcher_loftr_metrics", {})
    return [
        {"Method": "LoFTR corrected baseline", "AUC@5": base.get("AUC@5"), "AUC@10": base.get("AUC@10"), "AUC@20": base.get("AUC@20"), "P": base.get("P"), "MS": base.get("MS"), "Candidate Reduction": 0.0, "Status / Caveat": "LoFTR-backed external baseline"},
        {"Method": "FAPMatcher-LoFTR", "AUC@5": fap.get("AUC@5"), "AUC@10": fap.get("AUC@10"), "AUC@20": fap.get("AUC@20"), "P": fap.get("P"), "MS": fap.get("MS"), "Candidate Reduction": fap.get("Cand.Red.LoFTRGraph"), "Candidate Reduction Full Space": fap.get("Cand.Red.Full"), "Status / Caveat": "metric-aligned external baseline; not original GMatcher"},
    ]


def build_3dmatch_rows(root: Path, args) -> List[Dict[str, object]]:
    rows = []
    for r in read_csv(root / args.stage39a_dir / "pir_proxy_summary.csv"):
        rows.append({
            "Method": r.get("method"),
            "PIR": "UNAVAILABLE_EXACT_LABELS_NOT_FOUND",
            "PIR_proxy": r.get("PIR_proxy"),
            "FMR": r.get("FMR"),
            "IR": r.get("IR"),
            "RR": r.get("RR"),
            "RRE": r.get("RRE"),
            "RTE": r.get("RTE"),
            "Candidate Reduction": r.get("candidate_reduction"),
            "Status / Caveat": "GeoTransformer CPU-smoke; PIR_proxy is not official PIR",
        })
    return rows


def audit_coverage(root: Path, out: Path, args, mot_rows, scannet_rows, td_rows) -> List[Dict[str, object]]:
    required = {
        "MOT17": ["IDF1", "HOTA", "MOTA", "MT", "ML", "FP", "FN", "IDs / IDSw", "AssA", "DetA", "LocA", "FPS", "Candidate Reduction"],
        "ScanNet": ["AUC@5", "AUC@10", "AUC@20", "P", "MS", "Candidate Reduction"],
        "3DMatch": ["PIR", "PIR_proxy", "FMR", "IR", "RR", "RRE", "RTE", "Candidate Reduction"],
    }
    sample = {"MOT17": mot_rows, "ScanNet": scannet_rows, "3DMatch": td_rows}
    rows = []
    for dataset, metrics in required.items():
        for metric in metrics:
            values = [r.get(metric, "") for r in sample[dataset]]
            computed = any(v not in {"", "NA", "UNAVAILABLE", "UNAVAILABLE_EXACT_LABELS_NOT_FOUND", "NOT_RECORDED"} for v in values)
            reason = ""
            if metric == "FPS" and not computed:
                reason = "NOT_RECORDED"
            if metric == "PIR" and dataset == "3DMatch" and not computed:
                reason = "EXACT_LABELS_UNAVAILABLE"
            rows.append({
                "dataset": dataset,
                "required_metric": metric,
                "present_in_patched_table": True,
                "computed_in_previous_stage": computed,
                "source_stage": "Stage37F/37E/38D" if dataset == "MOT17" else ("Stage37C" if dataset == "ScanNet" else "Stage39A/29"),
                "source_file": "patched stage artifacts",
                "exact_value_if_available": "; ".join(str(v) for v in values[:3]),
                "unavailable_reason": reason,
                "table_target": "main_or_supplemental",
            })
    stage = out / "stage41a_a_coverage"
    write_csv(stage / "metric_coverage_matrix.csv", rows)
    write_text(stage / "metric_coverage_report.md", table(rows, ["dataset", "required_metric", "present_in_patched_table", "computed_in_previous_stage", "unavailable_reason"]))
    return rows


def audit_fps(root: Path, out: Path, args) -> List[Dict[str, object]]:
    search_roots = [root / args.stage33a_dir, root / args.stage38d_dir, root / args.stage37e_dir]
    hits = []
    runtime_re = re.compile(r"(runtime|seconds|elapsed|fps)", re.IGNORECASE)
    for base in search_roots:
        if not base.exists():
            continue
        for file in base.rglob("*"):
            if file.is_file() and file.suffix.lower() in {".csv", ".json", ".md", ".txt"}:
                try:
                    text = file.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if runtime_re.search(text):
                    hits.append(str(file))
    methods = ["baseline_full_gm_adapter", "Stage33A FGAP", "Stage36B full-fidelity", "confidence top-p", "random"]
    rows = [{"method": m, "runtime_found": False, "FPS": "NOT_RECORDED", "reason": "No trustworthy method runtime_seconds or total runtime log found in final artifacts", "candidate_runtime_files": " | ".join(hits[:10])} for m in methods]
    stage = out / "stage41a_b_fps"
    write_csv(stage / "fps_runtime_audit.csv", rows)
    write_text(stage / "fps_runtime_report.md", "FPS is NOT_RECORDED for all MOT rows because final artifacts do not contain trustworthy per-method runtime seconds. No timing rerun was performed.\n")
    return rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", required=True)
    p.add_argument("--outputs_dir", required=True)
    p.add_argument("--stage37e_dir", required=True)
    p.add_argument("--stage37f_dir", required=True)
    p.add_argument("--stage39a_dir", required=True)
    p.add_argument("--stage40a_dir", required=True)
    p.add_argument("--stage37c_dir", required=True)
    p.add_argument("--stage38d_dir", required=True)
    p.add_argument("--stage29_dir", required=True)
    p.add_argument("--stage33a_dir", required=True)
    p.add_argument("--audit_metric_coverage", action="store_true")
    p.add_argument("--audit_fps_runtime", action="store_true")
    p.add_argument("--patch_mot_table", action="store_true")
    p.add_argument("--patch_scannet_table", action="store_true")
    p.add_argument("--patch_3dmatch_table", action="store_true")
    p.add_argument("--write_missing_metric_reasons", action="store_true")
    p.add_argument("--strict_no_fabrication", action="store_true")
    p.add_argument("--strict_no_new_metrics", action="store_true")
    p.add_argument("--strict_conservative_claims", action="store_true")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()
    root = Path(args.repo_root).resolve()
    out = (root / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    protected = protected_diff_status(root)
    mot_rows = build_mot_rows(root, args)
    scan_rows = build_scannet_rows(root, args)
    td_rows = build_3dmatch_rows(root, args)
    coverage = audit_coverage(root, out, args, mot_rows, scan_rows, td_rows) if args.audit_metric_coverage else []
    fps = audit_fps(root, out, args) if args.audit_fps_runtime else []
    if args.patch_mot_table:
        stage = out / "stage41a_c_mot_table"
        cols = ["Method", "IDF1", "HOTA", "MOTA", "MT", "ML", "FP", "FN", "IDs / IDSw", "AssA", "DetA", "LocA", "FPS", "Candidate Reduction", "Status / Caveat"]
        write_csv(stage / "final_mot17_metric_complete_table.csv", mot_rows)
        write_text(stage / "final_mot17_metric_complete_table.md", "MOT17 controlled subset, not official MOTChallenge.\n\n" + table(mot_rows, cols))
    if args.patch_scannet_table:
        stage = out / "stage41a_d_scannet_table"
        cols = ["Method", "AUC@5", "AUC@10", "AUC@20", "P", "MS", "Candidate Reduction", "Candidate Reduction Full Space", "Status / Caveat"]
        write_csv(stage / "final_scannet_metric_complete_table.csv", scan_rows)
        write_text(stage / "final_scannet_metric_complete_table.md", "ScanNet LoFTR-backed metric-aligned external baseline, not original GMatcher.\n\n" + table(scan_rows, cols))
    if args.patch_3dmatch_table:
        stage = out / "stage41a_e_3dmatch_table"
        cols = ["Method", "PIR", "PIR_proxy", "FMR", "IR", "RR", "RRE", "RTE", "Candidate Reduction", "Status / Caveat"]
        write_csv(stage / "final_3dmatch_metric_complete_table.csv", td_rows)
        write_text(stage / "final_3dmatch_metric_complete_table.md", "3DMatch GeoTransformer CPU-smoke; exact PIR unavailable; PIR_proxy is not official PIR.\n\n" + table(td_rows, cols))
    missing = []
    for row in coverage:
        if row.get("unavailable_reason"):
            missing.append({"dataset": row["dataset"], "metric": row["required_metric"], "reason": row["unavailable_reason"]})
    if args.write_missing_metric_reasons:
        stage = out / "stage41a_f_missing_metrics"
        write_csv(stage / "final_missing_metric_reason_table.csv", missing)
        write_text(stage / "final_missing_metric_reason_table.md", table(missing, ["dataset", "metric", "reason"]))
    def cov(dataset: str) -> str:
        rows = [r for r in coverage if r["dataset"] == dataset]
        present = sum(1 for r in rows if r["present_in_patched_table"])
        return f"{present}/{len(rows)} present; unavailable explicitly marked"
    dash = {
        "protected_source_diff_status": protected,
        "mot_required_metric_coverage": cov("MOT17"),
        "scannet_required_metric_coverage": cov("ScanNet"),
        "threedmatch_required_metric_coverage": cov("3DMatch"),
        "fps_status": "NOT_RECORDED",
        "exact_pir_status": "UNAVAILABLE_EXACT_LABELS_NOT_FOUND",
        "patched_mot_table_created": bool(args.patch_mot_table),
        "patched_scannet_table_created": bool(args.patch_scannet_table),
        "patched_3dmatch_table_created": bool(args.patch_3dmatch_table),
        "missing_metric_table_created": bool(args.write_missing_metric_reasons),
        "blockers": [],
        "recommended_next_action": "Use Stage41A metric-complete tables for paper revision; keep FPS and exact PIR caveats explicit.",
    }
    write_json(out / "stage41a_dashboard.json", dash)
    write_text(out / "stage41a_report.md", json.dumps(dash, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

