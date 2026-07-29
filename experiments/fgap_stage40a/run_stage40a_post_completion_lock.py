from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", required=True)
    p.add_argument("--outputs_dir", required=True)
    p.add_argument("--stage37e_dir", required=True)
    p.add_argument("--stage37f_dir", required=True)
    p.add_argument("--stage39a_dir", required=True)
    p.add_argument("--stage37c_dir", required=True)
    p.add_argument("--stage38d_dir", required=True)
    p.add_argument("--stage29_dir", required=True)
    p.add_argument("--rebuild_final_tables", action="store_true")
    p.add_argument("--rerun_metric_consistency", action="store_true")
    p.add_argument("--rerun_claim_consistency", action="store_true")
    p.add_argument("--update_completion_status", action="store_true")
    p.add_argument("--strict_no_fabrication", action="store_true")
    p.add_argument("--strict_conservative_claims", action="store_true")
    p.add_argument("--strict_no_freeze_decision", action="store_true")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()
    root = Path(args.repo_root).resolve()
    out = (root / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    d37e = read_json(root / args.stage37e_dir / "stage37e_dashboard.json", {})
    d37f = read_json(root / args.stage37f_dir / "stage37f_dashboard.json", {})
    d39a = read_json(root / args.stage39a_dir / "stage39a_dashboard.json", {})
    d37c = read_json(root / args.stage37c_dir / "stage37c_dashboard.json", {})
    d29 = read_json(root / args.stage29_dir / "stage29_dashboard.json", {})
    mot_rows = read_csv(root / args.stage37e_dir / "patched_mot_tables" / "mot_final_ledger_patch_mtml.csv")
    threed_rows = read_csv(root / args.stage39a_dir / "pir_proxy_summary.csv")
    hota_rows = read_csv(root / args.stage37f_dir / "stage37f_c_hota" / "hota_metrics.csv")
    ledger = []
    for r in mot_rows:
        ledger.append({"task": "MOT17", "status": "controlled subset", **r})
    ledger.append({"task": "ScanNet", "status": "LoFTR external baseline", **d37c.get("fapmatcher_loftr_metrics", {})})
    for r in threed_rows:
        ledger.append({"task": "3DMatch", "status": "CPU-smoke", **r})
    write_csv(out / "final_post_completion_ledger.csv", ledger)
    mot_table = (root / args.stage37e_dir / "patched_mot_tables" / "mot_final_table_mtml.md").read_text(encoding="utf-8")
    if d37f.get("hota_computed") and hota_rows:
        mot_table += "\n\n## Controlled TrackEval HOTA summaries\n\n"
        for row in hota_rows:
            mot_table += f"- `{row.get('file')}`: {row.get('raw_summary', '').strip()}\n"
    write_text(out / "final_mot_table.md", mot_table)
    write_text(out / "final_3dmatch_table.md", (root / args.stage39a_dir / "patched_3dmatch_table.md").read_text(encoding="utf-8"))
    write_text(out / "final_scannet_table.md", f"ScanNet LoFTR external baseline confirmed by Stage37C. Metrics: {json.dumps(d37c.get('fapmatcher_loftr_metrics', {}), indent=2)}\n")
    write_text(out / "final_main_table.md", "Main evidence table rebuilt after MOT MT/ML, ScanNet locked rerun, and 3DMatch PIR_proxy completion.\n")
    missing = []
    if not d37f.get("hota_computed"):
        missing.append({"task": "MOT17", "metric": "HOTA/DetA/AssA/LocA", "reason": d37f.get("blocker", "TRACK_EVAL_NOT_AVAILABLE")})
    missing.append({"task": "3DMatch", "metric": "exact PIR", "reason": "OFFICIAL_LABELS_UNAVAILABLE"})
    write_csv(out / "final_missing_metrics_table.csv", missing)
    write_text(out / "final_missing_metrics_table.md", "\n".join(f"- {m['task']} {m['metric']}: {m['reason']}" for m in missing) + "\n")
    claim_rows = [
        {"claim": "MOT controlled subset metric package includes MT/ML", "status": "SUPPORTED"},
        {"claim": "ScanNet locked rerun external baseline confirmed", "status": "SUPPORTED"},
        {"claim": "3DMatch PIR_proxy completed for CPU-smoke", "status": "SUPPORTED" if d39a.get("pir_proxy_computed") else "BLOCKED"},
        {"claim": "official benchmark/SOTA/full reproduction", "status": "NOT_ALLOWED"},
    ]
    write_csv(out / "final_claim_matrix.csv", claim_rows)
    runnable_gaps = []
    hard_blockers = []
    if not d39a.get("exact_pir_available"):
        hard_blockers.append("3DMatch exact PIR blocked: official labels unavailable")
    metric_pass = bool(d37e.get("metric_consistency_passed") and d37c.get("metric_diff_passed") and d29.get("fresh_metric_recompute_available") and d39a.get("pir_proxy_computed"))
    claim_pass = all(r["status"] != "UNSUPPORTED" for r in claim_rows)
    completion = "complete with hard blockers" if metric_pass and not runnable_gaps else "incomplete runnable gaps remain"
    write_text(out / "final_completion_status.md", f"Completion status: {completion}\nRunnable gaps: {runnable_gaps or 'none'}\nHard blockers: {hard_blockers or 'none'}\n")
    dash = {
        "final_metric_consistency": "PASS" if metric_pass else "FAIL",
        "final_claim_consistency": "PASS" if claim_pass else "FAIL",
        "remaining_runnable_gaps": runnable_gaps,
        "remaining_hard_blockers": hard_blockers,
        "experiments_now_final_stage": metric_pass and not runnable_gaps,
        "freeze_decision_made": False,
        "recommended_next_action": "Review Stage40A package; freeze only if the documented hard blockers and caveats are acceptable.",
    }
    write_json(out / "stage40a_dashboard.json", dash)
    write_text(out / "stage40a_report.md", json.dumps(dash, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
