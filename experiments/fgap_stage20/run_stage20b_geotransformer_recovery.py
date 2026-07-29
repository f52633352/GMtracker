from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FOR_IMPORTS))

from experiments.fgap_stage20.geotransformer_baseline_smoke import geotransformer_smoke_decision
from experiments.fgap_stage20.geotransformer_checkpoint_resolver import resolve_geotransformer_checkpoint
from experiments.fgap_stage20.geotransformer_data_resolver import compact_pair_row, resolve_local_3dmatch_pairs
from experiments.fgap_stage20.geotransformer_dependency_setup import import_checks, install_open3d_if_requested
from experiments.fgap_stage20.threedmatch_metric_adapter import write_csv, write_json, write_text


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def protected_diff_status(repo_root: Path) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo_root), text=True, capture_output=True, timeout=30)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", required=True)
    p.add_argument("--geotransformer_root", required=True)
    p.add_argument("--threedmatch_root", required=True)
    p.add_argument("--stage6g_dir", required=True)
    p.add_argument("--stage20_dir", required=True)
    p.add_argument("--resolve_checkpoint", action="store_true")
    p.add_argument("--install_open3d", action="store_true")
    p.add_argument("--resolve_local_data", action="store_true")
    p.add_argument("--run_baseline_smoke", action="store_true")
    p.add_argument("--analyze_fapmatcher_readiness", action="store_true")
    p.add_argument("--no_large_downloads_without_approval", action="store_true")
    p.add_argument("--max_checkpoint_size_gb_without_approval", type=float, default=1.0)
    p.add_argument("--skip_scannet", action="store_true")
    p.add_argument("--skip_mot17", action="store_true")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    repo_root = Path(args.repo_root).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    protected = protected_diff_status(repo_root)
    max_bytes = int(args.max_checkpoint_size_gb_without_approval * 1024 ** 3)

    stage_a = output_dir / "stage20b_a_checkpoint"
    checkpoint = resolve_geotransformer_checkpoint(str(repo_root / args.geotransformer_root), max_bytes, str(stage_a)) if args.resolve_checkpoint else {
        "checkpoint_found": False,
        "checkpoint_downloaded": False,
        "checkpoint_path": "",
        "checkpoint_url": "",
        "checkpoint_size_bytes": "",
        "status": "NOT_REQUESTED",
        "release_page_url": "https://github.com/qinzheng93/GeoTransformer/releases",
    }
    write_csv(stage_a / "geotransformer_checkpoint_resolution.csv", [checkpoint])
    write_text(stage_a / "checkpoint_report.md", json.dumps(checkpoint, indent=2))

    stage_b = output_dir / "stage20b_b_dependency"
    install_status = install_open3d_if_requested(args.install_open3d, str(stage_b))
    dep_rows = import_checks()
    write_csv(stage_b / "dependency_import_check.csv", dep_rows)
    write_text(stage_b / "dependency_report.md", json.dumps({"install": install_status, "imports": dep_rows}, indent=2))
    open3d_ready = any(r["module"] == "open3d" and r["available"] for r in dep_rows)
    deps_ready = all(r["available"] for r in dep_rows if r["module"] in {"open3d", "torch", "numpy", "scipy", "sklearn", "yaml", "easydict"})

    stage_c = output_dir / "stage20b_c_data_resolver"
    data = resolve_local_3dmatch_pairs(args.threedmatch_root, str(repo_root / args.stage6g_dir))
    write_csv(stage_c / "local_3dmatch_asset_inventory.csv", data["inventory"])
    recovered = [compact_pair_row(r) for r in data["pairs"]]
    write_csv(stage_c / "recovered_pair_list.csv", recovered)
    with (stage_c / "recovered_pair_list.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in data["pairs"]:
            f.write(json.dumps(row) + "\n")
    write_text(stage_c / "data_resolver_report.md", json.dumps({k: v for k, v in data.items() if k != "pairs"}, indent=2))

    stage_d = output_dir / "stage20b_d_baseline_smoke"
    smoke = geotransformer_smoke_decision(
        bool(checkpoint.get("checkpoint_found")),
        deps_ready,
        int(data["pair_count"]),
        bool(data["data_format_ready"]),
    )
    write_csv(stage_d / "geotransformer_pair_metrics.csv", [])
    write_csv(stage_d / "geotransformer_summary.csv", [])
    write_text(stage_d / "geotransformer_smoke_report.md", json.dumps(smoke, indent=2))

    readiness_rows = [
        {"component": "node_descriptors_available", "ready": bool(data["pair_count"]), "notes": "Stage6 descriptors exist but need GeoTransformer pack-format adapter."},
        {"component": "local_geometric_graph_available", "ready": bool(data["pair_count"]), "notes": "Can be derived from local fragments/keypoints."},
        {"component": "candidate_correspondences_available", "ready": bool(data["pair_count"]), "notes": "Stage6 pair correspondences exist; GeoTransformer native correspondences require model smoke."},
        {"component": "clean_matching_scores_available", "ready": False, "notes": "Requires GeoTransformer checkpoint load and forward pass."},
        {"component": "diffusion_forgetting_possible", "ready": bool(data["pair_count"]), "notes": "Possible on descriptors after adapter."},
        {"component": "measured_sensitivity_possible", "ready": False, "notes": "Requires clean-vs-forgotten GeoTransformer scores."},
        {"component": "local_matching_partition_possible", "ready": False, "notes": "Requires baseline smoke and score/correspondence extraction."},
    ]
    feasible = all(bool(r["ready"]) for r in readiness_rows)
    stage_e = output_dir / "stage20b_e_integration_readiness"
    write_csv(stage_e / "geotransformer_fapmatcher_readiness.csv", readiness_rows)
    write_text(stage_e / "geotransformer_fapmatcher_plan.md", "FAPMatcher integration is not implemented in Stage 20B. It remains blocked until GeoTransformer checkpoint, dependencies, and data-format adapter are ready.\n")

    blockers = []
    blockers.extend(smoke["blockers"])
    if checkpoint.get("status") == "BLOCKED_CHECKPOINT_DIRECT_URL_UNRESOLVED":
        blockers.append("BLOCKED_CHECKPOINT_DIRECT_URL_UNRESOLVED")
    if not open3d_ready:
        blockers.append("BLOCKED_OPEN3D_INSTALL_OR_IMPORT")
    dashboard = {
        "protected_source_diff": protected,
        "geotransformer_checkpoint_found": bool(checkpoint.get("checkpoint_found")),
        "geotransformer_checkpoint_downloaded": bool(checkpoint.get("checkpoint_downloaded")),
        "geotransformer_checkpoint_path": checkpoint.get("checkpoint_path", ""),
        "open3d_ready": open3d_ready,
        "local_3dmatch_pairs_recovered": int(data["pair_count"]) > 0,
        "recovered_pair_count": int(data["pair_count"]),
        "data_format_ready": bool(data["data_format_ready"]),
        "geotransformer_smoke_run": False,
        "geotransformer_metrics": {},
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "fapmatcher_integration_feasible": feasible,
        "blockers": sorted(set(blockers)),
        "recommended_next_action": "Build a GeoTransformer data-format adapter for the recovered Stage6 pairs after checkpoint/open3d are ready; exact PIR remains unavailable, so PIR_proxy must be labeled unless official overlap labels are found.",
    }
    write_json(output_dir / "stage20b_dashboard.json", dashboard)
    write_text(output_dir / "stage20b_report.md", json.dumps(dashboard, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
