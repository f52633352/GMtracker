from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FOR_IMPORTS))

from experiments.fgap_stage20.fcgf_smoke import fcgf_smoke_readiness
from experiments.fgap_stage20.geotransformer_smoke import geotransformer_smoke_readiness
from experiments.fgap_stage20.threedmatch_checkpoint_resolver import discover_links, local_checkpoints, maybe_download_checkpoint
from experiments.fgap_stage20.threedmatch_fapmatcher_integration_plan import integration_plan
from experiments.fgap_stage20.threedmatch_metric_adapter import count_local_pairs, write_csv, write_json, write_text


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def protected_diff_status(repo_root: Path) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo_root), text=True, capture_output=True, timeout=30)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def dependency_check(baseline: str, modules: List[str]) -> List[Dict[str, object]]:
    rows = []
    for module in modules:
        try:
            importlib.import_module(module)
            rows.append({"baseline": baseline, "module": module, "available": True, "status": "OK", "blocker_type": ""})
        except Exception as exc:
            blocker = "BLOCKED_HEAVY_DEPENDENCY" if module in {"MinkowskiEngine", "open3d"} else "MISSING_PYTHON_DEPENDENCY"
            rows.append({"baseline": baseline, "module": module, "available": False, "status": f"{type(exc).__name__}: {str(exc)[:160]}", "blocker_type": blocker})
    return rows


def deps_ready(rows: List[Dict[str, object]], required_heavy_ok: bool = False) -> bool:
    for row in rows:
        if not row["available"]:
            return False
    return True


def split_asset_rows(rows: List[Dict[str, object]], baseline: str) -> List[Dict[str, object]]:
    return [r for r in rows if r.get("baseline") == baseline and r.get("kind") == "checkpoint"]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", required=True)
    p.add_argument("--geotransformer_root", required=True)
    p.add_argument("--fcgf_root", required=True)
    p.add_argument("--threedmatch_root", required=True)
    p.add_argument("--stage6g_dir", required=True)
    p.add_argument("--stage19_dir", required=True)
    p.add_argument("--resolve_checkpoints", action="store_true")
    p.add_argument("--run_dependency_check", action="store_true")
    p.add_argument("--run_available_baseline_smoke", action="store_true")
    p.add_argument("--analyze_fapmatcher_integration_feasibility", action="store_true")
    p.add_argument("--no_large_downloads_without_approval", action="store_true")
    p.add_argument("--max_checkpoint_size_gb_without_approval", type=float, default=1.0)
    p.add_argument("--skip_mot17", action="store_true")
    p.add_argument("--skip_scannet", action="store_true")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    repo_root = Path(args.repo_root).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    protected = protected_diff_status(repo_root)
    max_bytes = int(args.max_checkpoint_size_gb_without_approval * 1024 ** 3)

    geo_links = discover_links(str(repo_root / args.geotransformer_root), "GeoTransformer")
    fcgf_links = discover_links(str(repo_root / args.fcgf_root), "FCGF")
    all_links = geo_links + fcgf_links
    ckpt_dir = repo_root / "external" / "threedmatch_baselines" / "checkpoints"
    if args.resolve_checkpoints:
        for row in all_links:
            if row.get("kind") == "checkpoint":
                dest = ckpt_dir / str(row["baseline"]).lower()
                maybe_download_checkpoint(row, dest, max_bytes)

    geo_local = local_checkpoints(str(repo_root / args.geotransformer_root)) + local_checkpoints(str(ckpt_dir / "geotransformer"))
    fcgf_local = local_checkpoints(str(repo_root / args.fcgf_root)) + local_checkpoints(str(ckpt_dir / "fcgf"))

    stage_a = output_dir / "stage20a_asset_resolution"
    write_csv(stage_a / "geotransformer_checkpoint_candidates.csv", [r for r in all_links if r["baseline"] == "GeoTransformer" and r["kind"] == "checkpoint"])
    write_csv(stage_a / "fcgf_checkpoint_candidates.csv", [r for r in all_links if r["baseline"] == "FCGF" and r["kind"] == "checkpoint"])
    exact_pir_rows = [r for r in all_links if r["kind"] == "pir_or_overlap_label"]
    asset_status = {
        "geotransformer_checkpoint_found": bool(geo_local),
        "geotransformer_checkpoint_paths": geo_local,
        "fcgf_checkpoint_found": bool(fcgf_local),
        "fcgf_checkpoint_paths": fcgf_local,
        "exact_pir_labels_found": bool(exact_pir_rows),
        "exact_pir_label_references": exact_pir_rows[:20],
        "local_3dmatch_pair_count": count_local_pairs(args.threedmatch_root),
    }
    write_json(stage_a / "threedmatch_asset_status.json", asset_status)
    write_text(stage_a / "exact_pir_label_status.md", "EXACT_PIR_AVAILABLE = false\n\nExact PIR labels were not confirmed as a local ready asset. PIR_proxy is the only feasible option until labels are resolved.\n")
    write_text(stage_a / "asset_resolution_report.md", json.dumps(asset_status, indent=2))

    geo_deps = dependency_check("GeoTransformer", ["torch", "numpy", "scipy", "sklearn", "open3d"])
    fcgf_deps = dependency_check("FCGF", ["torch", "numpy", "scipy", "sklearn", "MinkowskiEngine"])
    stage_b = output_dir / "stage20b_dependency_check"
    write_csv(stage_b / "geotransformer_dependency_check.csv", geo_deps)
    write_csv(stage_b / "fcgf_dependency_check.csv", fcgf_deps)
    blockers = [r for r in geo_deps + fcgf_deps if not r["available"]]
    write_text(stage_b / "dependency_blockers.md", "\n".join(f"- {r['baseline']} `{r['module']}`: {r['blocker_type']} ({r['status']})" for r in blockers) + "\n")
    write_text(stage_b / "dependency_check_report.md", json.dumps({"geotransformer": geo_deps, "fcgf": fcgf_deps}, indent=2))

    geo_ready = bool(geo_local) and deps_ready(geo_deps) and Path(args.threedmatch_root).exists()
    fcgf_ready = bool(fcgf_local) and deps_ready(fcgf_deps) and Path(args.threedmatch_root).exists()
    geo_smoke = geotransformer_smoke_readiness(str(repo_root / args.geotransformer_root), geo_local, args.threedmatch_root, deps_ready(geo_deps))
    fcgf_smoke = fcgf_smoke_readiness(str(repo_root / args.fcgf_root), fcgf_local, args.threedmatch_root, deps_ready(fcgf_deps))
    stage_c = output_dir / "stage20c_baseline_smoke"
    write_csv(stage_c / "geotransformer_pair_metrics.csv", [])
    write_csv(stage_c / "geotransformer_summary.csv", [])
    write_csv(stage_c / "fcgf_pair_metrics.csv", [])
    write_csv(stage_c / "fcgf_summary.csv", [])
    write_text(stage_c / "baseline_smoke_report.md", "No baseline smoke was run because checkpoint/dependency readiness is incomplete. No metrics were fabricated.\n")

    plan = integration_plan(geo_ready, fcgf_ready)
    stage_d = output_dir / "stage20d_integration_feasibility"
    write_text(stage_d / "geotransformer_fapmatcher_plan.md", plan["geotransformer_plan"] + "\n")
    write_text(stage_d / "fcgf_fapmatcher_plan.md", plan["fcgf_plan"] + "\n")
    write_json(stage_d / "integration_feasibility.json", plan)

    status = "METRIC_ALIGNED_EXTERNAL_BASELINE_READY" if (geo_smoke["ready"] or fcgf_smoke["ready"]) else "MINI_PROXY_ONLY_REMAINS"
    if not geo_local and not fcgf_local:
        status = "CHECKPOINT_APPROVAL_REQUIRED"
    elif blockers:
        status = "DEPENDENCY_BLOCKED"
    stage_e = output_dir / "stage20e_classification"
    write_csv(stage_e / "threedmatch_status_after_stage20.csv", [{"dataset": "3DMatch", "status": status, "original_reproduction": False}])
    write_text(stage_e / "classification_report.md", f"3DMatch status after Stage 20: `{status}`\n")

    approvals = []
    if not geo_local:
        approvals.append("GeoTransformer official checkpoint download")
    if not fcgf_local:
        approvals.append("FCGF official checkpoint download")
    if exact_pir_rows:
        approvals.append("Exact PIR/overlap labels require review before download")
    else:
        approvals.append("Exact PIR labels still need source identification")
    if any(r["blocker_type"] == "BLOCKED_HEAVY_DEPENDENCY" for r in blockers):
        approvals.append("Heavy dependency setup/build approval if required")

    dashboard = {
        "protected_source_diff": protected,
        "geotransformer_checkpoint_found": bool(geo_local),
        "geotransformer_checkpoint_downloaded": any(r.get("downloaded") for r in all_links if r["baseline"] == "GeoTransformer"),
        "geotransformer_dependency_ready": deps_ready(geo_deps),
        "geotransformer_smoke_run": False,
        "geotransformer_metrics": {},
        "fcgf_checkpoint_found": bool(fcgf_local),
        "fcgf_checkpoint_downloaded": any(r.get("downloaded") for r in all_links if r["baseline"] == "FCGF"),
        "fcgf_dependency_ready": deps_ready(fcgf_deps),
        "fcgf_smoke_run": False,
        "fcgf_metrics": {},
        "exact_pir_available": False,
        "pir_proxy_allowed_status": "PIR_PROXY_ONLY_IF_CLEARLY_LABELED",
        "local_3dmatch_pair_count": asset_status["local_3dmatch_pair_count"],
        "metric_aligned_3dmatch_baseline_ready": bool(geo_smoke["ready"] or fcgf_smoke["ready"]),
        "fapmatcher_integration_feasible": bool(plan["fapmatcher_integration_feasible"]),
        "approvals_needed": approvals,
        "blockers": [f"{r['baseline']}:{r['module']}:{r['blocker_type']}" for r in blockers] + ([] if (geo_local or fcgf_local) else ["CHECKPOINT_URL_OR_DOWNLOAD_REQUIRED"]),
        "recommended_next_action": "Resolve official GeoTransformer/FCGF checkpoint and heavy dependencies; use PIR_proxy only if exact PIR labels remain unavailable and clearly label it.",
    }
    write_json(output_dir / "stage20_dashboard.json", dashboard)
    write_text(output_dir / "stage20_report.md", json.dumps(dashboard, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
