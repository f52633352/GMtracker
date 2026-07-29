from __future__ import annotations

import csv
import json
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


def _overall_by_method(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    return {r["method"]: r for r in rows if r.get("sequence") == "OVERALL"}


def apply_patch_outputs(repo_root: Path, output_dir: Path, stage37d: Path, stage38d: Path, stage33a: Path, stage37c: Path, stage29: Path) -> Dict[str, object]:
    dashboard37d = read_json(stage37d / "stage37d_dashboard.json", {})
    mtml_rows = read_csv(stage37d / "stage37d_c_mt_ml" / "mt_ml_metrics.csv")
    core_rows = read_csv(stage38d / "stage38d_b_full200_rerun" / "full200_stage36b_summary.csv")
    if not core_rows:
        core_rows = read_csv(stage33a / "stage33a_c_metrics" / "mot17_metric_summary.csv")
    mtml = _overall_by_method(mtml_rows)
    stage = output_dir / "patched_mot_tables"
    method_map = {
        "baseline_full_gm_adapter": "baseline_full_gm_adapter",
        "FGAP_adaptive_k_affinity_motion_union": "Stage33A_FGAP_adaptive_k_affinity_motion_union",
        "MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B": "Stage36B_38D_full_fidelity",
    }
    patched = []
    for row in core_rows:
        if row.get("method") not in method_map:
            continue
        out = dict(row)
        ext = mtml.get(method_map[row["method"]], {})
        out["MT"] = ext.get("MT", "NA")
        out["ML"] = ext.get("ML", "NA")
        out["PT"] = ext.get("PT", "NA")
        out["gt_trajectories"] = ext.get("gt_trajectories", "NA")
        out["HOTA"] = "NA"
        out["DetA"] = "NA"
        out["AssA"] = "NA"
        out["LocA"] = "NA"
        out["missing_HOTA_reason"] = "TOOL_UNAVAILABLE"
        out["evaluation_status"] = "MOT_CONTROLLED_METRIC_ALIGNED_CORE_PLUS_MTML"
        patched.append(out)
    write_csv(stage / "mot_final_ledger_patch_mtml.csv", patched)
    lines = [
        "| method | MOTA | IDF1 | FP | FN | IDs | Precision | Recall | MT | ML | PT | Cand.Red. | caveat |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in patched:
        lines.append(
            f"| {r.get('method')} | {r.get('MOTA')} | {r.get('IDF1')} | {r.get('FP')} | {r.get('FN')} | {r.get('IDs')} | "
            f"{r.get('Precision')} | {r.get('Recall')} | {r.get('MT')} | {r.get('ML')} | {r.get('PT')} | "
            f"{r.get('candidate_reduction')} | controlled subset; HOTA unavailable locally |"
        )
    write_text(stage / "mot_final_table_mtml.md", "\n".join(lines) + "\n")
    write_text(stage / "claim_caveat_table_mtml.md", "MOT17 remains controlled-subset evidence. HOTA/DetA/AssA/LocA remain TOOL_UNAVAILABLE until TrackEval is installed/importable.\n")
    return {
        "mtml_patch_applied": bool(patched),
        "patched_rows": patched,
        "mot_metric_status": dashboard37d.get("mot_metric_alignment_status", "MOT_CONTROLLED_METRIC_ALIGNED_CORE_PLUS_MTML"),
        "scannet_dashboard": read_json(stage37c / "stage37c_dashboard.json", {}),
        "threedmatch_dashboard": read_json(stage29 / "stage29_dashboard.json", {}),
    }

