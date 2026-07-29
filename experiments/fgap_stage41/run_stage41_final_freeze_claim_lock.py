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


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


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


def protected_diff_status(repo_root: Path) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo_root), text=True, capture_output=True, timeout=30)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def status_bool(value) -> bool:
    return bool(value) and str(value).lower() not in {"false", "0", "none", "na"}


def parse_hota_metrics(raw_rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    parsed: Dict[str, Dict[str, str]] = {}
    for row in raw_rows:
        path = row.get("file", "")
        method = Path(path).parent.name if path else "unknown"
        raw = row.get("raw_summary", "").strip().splitlines()
        if len(raw) < 2:
            continue
        headers = raw[0].split()
        values = raw[1].split()
        parsed[method] = {h: values[i] for i, h in enumerate(headers) if i < len(values)}
    return parsed


def limited_key_leak_check(paths: List[Path]) -> Dict[str, object]:
    patterns = [re.compile(r"sk-[A-Za-z0-9_\-]{12,}"), re.compile(r"OPENAI_API_KEY\s*=")]
    hits = []
    for base in paths:
        if not base.exists():
            continue
        for file in base.rglob("*"):
            if not file.is_file():
                continue
            if "vendor" in file.parts or file.suffix.lower() in {".npz", ".npy", ".pt", ".pth", ".pkl", ".png", ".jpg", ".jpeg"}:
                continue
            try:
                if file.stat().st_size > 2_000_000:
                    continue
                text = file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for pat in patterns:
                if pat.search(text):
                    hits.append(str(file))
                    break
    return {"passed": not hits, "hits": hits}


def build_integrity(repo_root: Path, out: Path, args) -> Dict[str, object]:
    stage = out / "stage41a_integrity"
    required = [
        ("Stage40A dashboard", repo_root / args.stage40a_dir / "stage40a_dashboard.json"),
        ("Stage40A report", repo_root / args.stage40a_dir / "stage40a_report.md"),
        ("Final post-completion ledger", repo_root / args.stage40a_dir / "final_post_completion_ledger.csv"),
        ("Final MOT table", repo_root / args.stage40a_dir / "final_mot_table.md"),
        ("Final ScanNet table", repo_root / args.stage40a_dir / "final_scannet_table.md"),
        ("Final 3DMatch table", repo_root / args.stage40a_dir / "final_3dmatch_table.md"),
        ("Stage29 dashboard", repo_root / args.stage29_dir / "stage29_dashboard.json"),
        ("Stage37F HOTA metrics", repo_root / args.stage37f_dir / "stage37f_c_hota" / "hota_metrics.csv"),
        ("Stage39A PIR proxy summary", repo_root / args.stage39a_dir / "pir_proxy_summary.csv"),
    ]
    rows = [{"artifact": name, "path": str(path), "exists": path.exists()} for name, path in required]
    leak = limited_key_leak_check([
        repo_root / args.stage40a_dir,
        repo_root / args.stage37e_dir,
        repo_root / args.stage37f_dir,
        repo_root / args.stage39a_dir,
        repo_root / args.stage37c_dir,
        repo_root / args.stage38d_dir,
        repo_root / args.stage29_dir,
    ])
    rows.append({"artifact": "API key leakage scan", "path": "final stage text artifacts", "exists": leak["passed"]})
    passed = all(bool(r["exists"]) for r in rows)
    write_csv(stage / "final_artifact_integrity.csv", rows)
    write_text(
        stage / "final_artifact_integrity_report.md",
        "# Final Artifact Integrity\n\n"
        f"- passed: {passed}\n"
        f"- API key leakage scan passed: {leak['passed']}\n"
        f"- leakage hits: {leak['hits'] or 'none'}\n",
    )
    return {"passed": passed, "rows": rows, "api_key_leak_check": leak}


def build_frozen_ledger(repo_root: Path, out: Path, args) -> List[Dict[str, object]]:
    stage = out / "stage41b_frozen_ledger"
    mot_rows = read_csv(repo_root / args.stage37e_dir / "patched_mot_tables" / "mot_final_ledger_patch_mtml.csv")
    hota = parse_hota_metrics(read_csv(repo_root / args.stage37f_dir / "stage37f_c_hota" / "hota_metrics.csv"))
    scannet = read_json(repo_root / args.stage37c_dir / "stage37c_dashboard.json", {})
    threed = read_csv(repo_root / args.stage39a_dir / "pir_proxy_summary.csv")
    ledger: List[Dict[str, object]] = []
    hota_name = {
        "baseline_full_gm_adapter": "baseline_full_gm_adapter",
        "FGAP_adaptive_k_affinity_motion_union": "Stage33A_FGAP",
        "MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B": "Stage36B_38D_full_fidelity",
        "confidence_top_p_same_retained": "confidence_top_p",
        "random_same_retained": "random_same_retained",
    }
    for r in mot_rows:
        h = hota.get(hota_name.get(r.get("method", ""), ""), {})
        row = {
            "task": "MOT17",
            "dataset_or_split": "controlled subset, 4 sequences x 50 frames",
            "method": r.get("method"),
            "benchmark_status": "MOT17_CONTROLLED_SUBSET",
            "MOTA": r.get("MOTA"),
            "IDF1": r.get("IDF1"),
            "FP": r.get("FP"),
            "FN": r.get("FN"),
            "IDs": r.get("IDs"),
            "Precision": r.get("Precision"),
            "Recall": r.get("Recall"),
            "MT": r.get("MT"),
            "ML": r.get("ML"),
            "PT": r.get("PT"),
            "HOTA": h.get("HOTA", "NA"),
            "DetA": h.get("DetA", "NA"),
            "AssA": h.get("AssA", "NA"),
            "LocA": h.get("LocA", "NA"),
            "candidate_reduction": r.get("candidate_reduction"),
            "caveat": "controlled subset, not official MOTChallenge",
        }
        ledger.append(row)
    baseline = scannet.get("loftr_baseline_metrics", {})
    fap = scannet.get("fapmatcher_loftr_metrics", {})
    for method, row in [("LoFTR corrected baseline", baseline), ("FAPMatcher-LoFTR", fap)]:
        ledger.append({
            "task": "ScanNet",
            "dataset_or_split": "held-out 6 valid ScanNet-mini pairs",
            "method": method,
            "benchmark_status": "SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE",
            "AUC@5": row.get("AUC@5"),
            "AUC@10": row.get("AUC@10"),
            "AUC@20": row.get("AUC@20"),
            "P": row.get("P"),
            "MS": row.get("MS"),
            "candidate_reduction": row.get("Cand.Red.LoFTRGraph", 0.0 if method.startswith("LoFTR") else ""),
            "candidate_reduction_full_space": row.get("Cand.Red.Full", ""),
            "caveat": "LoFTR-backed external baseline, not original GMatcher reproduction",
        })
    for r in threed:
        ledger.append({
            "task": "3DMatch",
            "dataset_or_split": "all recovered 80 local pairs",
            "method": r.get("method"),
            "benchmark_status": "GEOTRANSFORMER_CPU_SMOKE",
            "exact_PIR_status": "unavailable",
            "PIR_proxy": r.get("PIR_proxy"),
            "FMR": r.get("FMR"),
            "IR": r.get("IR"),
            "RR": r.get("RR"),
            "RRE": r.get("RRE"),
            "RTE": r.get("RTE"),
            "candidate_reduction": r.get("candidate_reduction"),
            "caveat": "CPU-smoke only; PIR_proxy is not official PIR",
        })
    write_csv(stage / "final_frozen_experiment_ledger.csv", ledger)
    md = ["# Final Frozen Experiment Ledger\n"]
    for row in ledger:
        md.append(f"- **{row.get('task')} / {row.get('method')}**: {row.get('benchmark_status')} ({row.get('caveat')})")
    write_text(stage / "final_frozen_experiment_ledger.md", "\n".join(md) + "\n")
    return ledger


def table(rows: List[Dict[str, object]], cols: List[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def build_tables(out: Path, ledger: List[Dict[str, object]]) -> List[str]:
    stage = out / "stage41c_final_tables"
    mot = [r for r in ledger if r.get("task") == "MOT17"]
    scan = [r for r in ledger if r.get("task") == "ScanNet"]
    td = [r for r in ledger if r.get("task") == "3DMatch"]
    paths = []
    files = {
        "final_table_main_evidence.md": table(ledger, ["task", "method", "benchmark_status", "candidate_reduction", "caveat"]),
        "final_table_mot17_controlled.md": table(mot, ["method", "MOTA", "IDF1", "IDs", "MT", "ML", "HOTA", "DetA", "AssA", "LocA", "candidate_reduction", "caveat"]),
        "final_table_scannet_external_baseline.md": table(scan, ["method", "AUC@5", "AUC@10", "AUC@20", "P", "MS", "candidate_reduction", "candidate_reduction_full_space", "caveat"]),
        "final_table_3dmatch_cpu_smoke.md": table(td, ["method", "exact_PIR_status", "PIR_proxy", "FMR", "IR", "RR", "RRE", "RTE", "candidate_reduction", "caveat"]),
        "final_table_method_fidelity.md": table([
            {"task": "MOT17", "status": "practical Stage33A row plus full-fidelity Stage36B/38D caveated evidence"},
            {"task": "ScanNet", "status": "LoFTR-backed FAPMatcher external baseline"},
            {"task": "3DMatch", "status": "CPU-smoke LLM/Student retained-ID evidence"},
        ], ["task", "status"]),
        "final_table_claims_and_caveats.md": "See `stage41d_claim_lock/final_claim_lock_matrix.csv` and caveat report.\n",
        "final_table_missing_metrics_and_reasons.md": table([
            {"task": "3DMatch", "missing_metric": "exact PIR", "reason": "official labels unavailable"},
            {"task": "Official routes", "missing_metric": "official benchmark status", "reason": "controlled/external/CPU-smoke evidence only"},
        ], ["task", "missing_metric", "reason"]),
    }
    for name, text in files.items():
        path = stage / name
        write_text(path, text)
        paths.append(str(path))
    return paths


def build_claims(out: Path) -> Dict[str, List[str]]:
    stage = out / "stage41d_claim_lock"
    allowed = [
        "FAPMatcher reduces candidate/correspondence search space.",
        "ScanNet LoFTR-backed metric-aligned improvement is supported.",
        "3DMatch CPU-smoke candidate reduction is supported.",
        "3DMatch CPU-smoke LLM/Student causal effect is supported.",
        "MOT17 controlled-core and MT/ML/HOTA evaluation is completed.",
        "MOT17 full-fidelity method-chain execution is supported.",
    ]
    caveated = [
        "General quality preservation.",
        "General quality improvement.",
        "MOT17 full-fidelity tracking quality.",
        "3DMatch CPU-smoke metric improvement.",
        "Forgetting sensitivity usefulness.",
        "PIR_proxy interpretation.",
    ]
    forbidden = [
        "Official MOTChallenge benchmark.",
        "Official 3DMatch reproduction.",
        "Original GMatcher reproduction.",
        "Official GeoTransformer reproduction.",
        "SOTA.",
        "Full benchmark completion.",
        "Uniform MOT17 full-fidelity tracking improvement.",
    ]
    rows = (
        [{"claim": c, "status": "SUPPORTED"} for c in allowed]
        + [{"claim": c, "status": "CAVEATED"} for c in caveated]
        + [{"claim": c, "status": "FORBIDDEN"} for c in forbidden]
    )
    write_csv(stage / "final_claim_lock_matrix.csv", rows)
    write_text(stage / "final_claim_lock_report.md", "\n".join(f"- {r['status']}: {r['claim']}" for r in rows) + "\n")
    write_text(stage / "final_forbidden_claims.md", "\n".join(f"- {c}" for c in forbidden) + "\n")
    return {"allowed": allowed, "caveated": caveated, "forbidden": forbidden}


def build_caveats(out: Path) -> None:
    stage = out / "stage41e_caveats"
    text = (
        "# Final Caveats\n\n"
        "- MOT17 is a controlled subset, not official MOTChallenge.\n"
        "- ScanNet is a LoFTR-backed metric-aligned external baseline, not original GMatcher.\n"
        "- 3DMatch is GeoTransformer CPU-smoke, not official CUDA GeoTransformer.\n"
        "- Exact PIR labels are unavailable; PIR_proxy is not official PIR.\n"
        "- MOT17 full-fidelity improves pruning but has MOTA/ID-switch/HOTA trade-offs.\n"
        "- Confidence top-p may outperform full-fidelity in some MOT metrics.\n"
        "- No SOTA or official benchmark claims are allowed.\n"
    )
    write_text(stage / "final_caveat_report.md", text)
    write_text(stage / "final_limitations_for_paper.md", text)


def build_manifest(repo_root: Path, out: Path, args, table_paths: List[str], claims: Dict[str, List[str]], protected: str) -> Dict[str, object]:
    stage = out / "stage41f_manifest"
    manifest = {
        "repo_root": str(repo_root),
        "final_evidence_stages": {
            "MOT_MTML": args.stage37e_dir,
            "MOT_HOTA": args.stage37f_dir,
            "ScanNet_locked": args.stage37c_dir,
            "3DMatch_PIR_proxy": args.stage39a_dir,
            "post_completion": args.stage40a_dir,
        },
        "dataset_statuses": {
            "MOT17": "MOT17_CONTROLLED_SUBSET_WITH_MTML_HOTA",
            "ScanNet": "SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE",
            "3DMatch": "THREEDMATCH_GEOTRANSFORMER_CPU_SMOKE_WITH_PIR_PROXY",
        },
        "table_paths": table_paths,
        "hard_blockers": ["exact 3DMatch PIR labels unavailable", "official-route claims not supported"],
        "api_safety_status": "no new LLM API call; no key material written",
        "new_experiments_run": False,
        "protected_source_diff_status": protected,
        "claims": claims,
    }
    write_json(stage / "final_freeze_manifest.json", manifest)
    write_text(stage / "final_freeze_manifest.md", json.dumps(manifest, indent=2))
    write_text(stage / "final_frozen_paths.md", "\n".join(f"- {p}" for p in table_paths) + "\n")
    write_text(stage / "final_reproducibility_notes.md", "Frozen package built from Stage40A and final metric-completion artifacts. No new metrics generated in Stage41.\n")
    return manifest


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", required=True)
    p.add_argument("--outputs_dir", required=True)
    p.add_argument("--stage40a_dir", required=True)
    p.add_argument("--stage37e_dir", required=True)
    p.add_argument("--stage37f_dir", required=True)
    p.add_argument("--stage39a_dir", required=True)
    p.add_argument("--stage37c_dir", required=True)
    p.add_argument("--stage38d_dir", required=True)
    p.add_argument("--stage29_dir", required=True)
    p.add_argument("--check_integrity", action="store_true")
    p.add_argument("--build_frozen_ledger", action="store_true")
    p.add_argument("--build_final_tables", action="store_true")
    p.add_argument("--lock_claims", action="store_true")
    p.add_argument("--write_caveats", action="store_true")
    p.add_argument("--write_freeze_manifest", action="store_true")
    p.add_argument("--strict_no_fabrication", action="store_true")
    p.add_argument("--strict_no_new_metrics", action="store_true")
    p.add_argument("--strict_conservative_claims", action="store_true")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    repo_root = Path(args.repo_root).resolve()
    out = (repo_root / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    protected = protected_diff_status(repo_root)
    integrity = build_integrity(repo_root, out, args) if args.check_integrity else {"passed": False}
    if not integrity.get("passed"):
        dashboard = {"protected_source_diff_status": protected, "final_artifact_integrity_passed": False, "blockers": ["BLOCKED_FINAL_ARTIFACT_MISSING"]}
        write_json(out / "stage41_dashboard.json", dashboard)
        write_text(out / "stage41_report.md", json.dumps(dashboard, indent=2))
        return 1
    ledger = build_frozen_ledger(repo_root, out, args) if args.build_frozen_ledger else []
    table_paths = build_tables(out, ledger) if args.build_final_tables else []
    claims = build_claims(out) if args.lock_claims else {"allowed": [], "caveated": [], "forbidden": []}
    if args.write_caveats:
        build_caveats(out)
    manifest = build_manifest(repo_root, out, args, table_paths, claims, protected) if args.write_freeze_manifest else {}
    dashboard = {
        "protected_source_diff_status": protected,
        "final_artifact_integrity_passed": bool(integrity.get("passed")),
        "final_ledger_created": bool(ledger),
        "final_tables_created": bool(table_paths),
        "final_claims_locked": bool(claims.get("allowed")),
        "final_caveats_created": bool(args.write_caveats),
        "final_manifest_created": bool(manifest),
        "freeze_decision": "FREEZE_READY_WITH_CAVEATS",
        "mot_status": "MOT17_CONTROLLED_SUBSET_WITH_MTML_HOTA",
        "scannet_status": "SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE",
        "threedmatch_status": "THREEDMATCH_GEOTRANSFORMER_CPU_SMOKE_WITH_PIR_PROXY",
        "overall_status": "FROZEN_EVIDENCE_READY_WITH_CAVEATS",
        "remaining_runnable_gaps": [],
        "remaining_hard_blockers": ["exact 3DMatch PIR labels unavailable", "official-route caveats remain"],
        "allowed_claims": claims.get("allowed", []),
        "caveated_claims": claims.get("caveated", []),
        "forbidden_claims": claims.get("forbidden", []),
        "blockers": [],
        "recommended_next_action": "Proceed to paper experiment-section revision using final frozen tables and caveats.",
    }
    write_json(out / "stage41_dashboard.json", dashboard)
    write_text(out / "stage41_report.md", json.dumps(dashboard, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

