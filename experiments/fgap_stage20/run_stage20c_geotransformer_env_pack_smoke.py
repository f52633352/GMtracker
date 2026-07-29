from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FOR_IMPORTS))

from experiments.fgap_stage20.geotransformer_env_manager import (
    create_env_if_possible,
    env_import_check,
    install_deps_in_env,
    write_csv,
    write_json,
    write_text,
)
from experiments.fgap_stage20.geotransformer_minimal_eval import smoke_decision
from experiments.fgap_stage20.geotransformer_pack_adapter import audit_stage6_format, build_minimal_pack


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def protected_diff_status(repo_root: Path) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo_root), text=True, capture_output=True, timeout=30)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def read_csv_rows(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", required=True)
    p.add_argument("--geotransformer_root", required=True)
    p.add_argument("--geotransformer_checkpoint", required=True)
    p.add_argument("--threedmatch_manifest", required=True)
    p.add_argument("--threedmatch_data_root", required=True)
    p.add_argument("--stage6g_dir", required=True)
    p.add_argument("--stage20b_dir", required=True)
    p.add_argument("--create_isolated_env_if_possible", action="store_true")
    p.add_argument("--install_open3d_in_isolated_env", action="store_true")
    p.add_argument("--run_import_check", action="store_true")
    p.add_argument("--run_checkpoint_load_check", action="store_true")
    p.add_argument("--audit_stage6_data_format", action="store_true")
    p.add_argument("--build_pack_adapter", action="store_true")
    p.add_argument("--run_minimal_smoke", action="store_true")
    p.add_argument("--analyze_fapmatcher_readiness", action="store_true")
    p.add_argument("--max_pairs", type=int, default=5)
    p.add_argument("--skip_scannet", action="store_true")
    p.add_argument("--skip_mot17", action="store_true")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    repo_root = Path(args.repo_root).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    protected = protected_diff_status(repo_root)
    env_name = "geotransformer_py38"

    stage_a = output_dir / "stage20c_a_env"
    env_status = create_env_if_possible(env_name, stage_a, args.create_isolated_env_if_possible)
    install_status = install_deps_in_env(env_name, str(repo_root / args.geotransformer_root), stage_a, args.install_open3d_in_isolated_env) if env_status["env_exists"] else {"dependency_install_status": "ENV_MISSING"}

    stage_b = output_dir / "stage20c_b_import_checkpoint"
    if args.run_import_check or args.run_checkpoint_load_check:
        env_import_check(env_name, str(repo_root / args.geotransformer_root), str(repo_root / args.geotransformer_checkpoint), stage_b)
    import_rows = read_csv_rows(stage_b / "import_check.csv")
    ckpt_rows = read_csv_rows(stage_b / "checkpoint_load_audit.csv")
    open3d_ready = any(r.get("module") == "open3d" and str(r.get("available")).lower() == "true" for r in import_rows)
    gt_import_ready = any(r.get("module") == "geotransformer" and str(r.get("available")).lower() == "true" for r in import_rows)
    ckpt_ready = any(str(r.get("load_ready")).lower() == "true" for r in ckpt_rows)

    stage_c = output_dir / "stage20c_c_data_audit"
    audit = audit_stage6_format(args.threedmatch_manifest, args.threedmatch_data_root, stage_c, args.max_pairs)
    write_csv(stage_c / "stage6_pair_format_audit.csv", audit["rows"])
    write_text(stage_c / "geotransformer_expected_format.md", "GeoTransformer official 3DMatch expects packed `.pth` dataset items under data/3DMatch with keys such as ref_points, src_points, ref_feats, src_feats, transform, and benchmark metadata. The recovered Stage6 manifest stores file references plus GT/correspondence metadata and needs an adapter.\n")
    write_text(stage_c / "format_gap_report.md", "DATA_FORMAT_ADAPTER_REQUIRED: Stage6 pairs resolve physical PLY files, but official GeoTransformer pack tensors are not yet built.\n")

    stage_d = output_dir / "stage20c_d_packed_data"
    pack = build_minimal_pack(audit, stage_d) if args.build_pack_adapter else {"manifest_rows": [], "packed_pair_count": 0, "data_format_ready": False}
    write_csv(stage_d / "packed_pair_manifest.csv", pack["manifest_rows"])
    write_text(stage_d / "pack_adapter_report.md", json.dumps({k: v for k, v in pack.items() if k != "manifest_rows"}, indent=2))

    env_ready = open3d_ready and gt_import_ready
    smoke = smoke_decision(env_ready, ckpt_ready, bool(pack["data_format_ready"]), int(pack["packed_pair_count"]))
    stage_e = output_dir / "stage20c_e_smoke"
    write_csv(stage_e / "geotransformer_pair_metrics.csv", [])
    write_csv(stage_e / "geotransformer_summary.csv", [])
    write_text(stage_e / "geotransformer_smoke_report.md", json.dumps(smoke, indent=2))

    readiness = [
        {"component": "node_descriptors_embeddings", "ready": False, "notes": "Requires successful GeoTransformer pack/inference to expose features."},
        {"component": "local_geometric_graph", "ready": bool(pack["packed_pair_count"]), "notes": "Physical PLY files are available; graph derivation awaits open3d/data adapter."},
        {"component": "candidate_correspondences", "ready": False, "notes": "Requires GeoTransformer forward output."},
        {"component": "clean_geotransformer_scores", "ready": False, "notes": "Requires model forward."},
        {"component": "transform_estimation", "ready": False, "notes": "Requires baseline smoke."},
        {"component": "metric_computation", "ready": False, "notes": "Requires baseline smoke outputs; PIR exact unavailable."},
    ]
    fap_feasible = all(bool(r["ready"]) for r in readiness)
    stage_f = output_dir / "stage20c_f_readiness"
    write_csv(stage_f / "fapmatcher_geotransformer_readiness.csv", readiness)
    write_text(stage_f / "fapmatcher_geotransformer_plan.md", "FAPMatcher integration remains blocked until GeoTransformer environment/import, official pack adapter, and baseline forward/eval work.\n")

    blockers = set(smoke["blockers"])
    if not open3d_ready:
        blockers.add("BLOCKED_OPEN3D_IN_ISOLATED_ENV")
    if not gt_import_ready:
        blockers.add("BLOCKED_GEOTRANSFORMER_IMPORT")
    if not ckpt_ready:
        blockers.add("BLOCKED_CHECKPOINT_LOAD")
    if not pack["data_format_ready"]:
        blockers.add("DATA_FORMAT_ADAPTER_BLOCKED")
    dashboard = {
        "protected_source_diff": protected,
        "isolated_env_created": bool(env_status.get("isolated_env_created")),
        "python_version_used": env_status.get("python_version", ""),
        "open3d_ready": open3d_ready,
        "geotransformer_import_ready": gt_import_ready,
        "checkpoint_load_ready": ckpt_ready,
        "recovered_pair_count": len(audit["rows"]),
        "packed_pair_count": int(pack["packed_pair_count"]),
        "data_format_ready": bool(pack["data_format_ready"]),
        "geotransformer_smoke_run": False,
        "geotransformer_metrics": {},
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "fapmatcher_integration_feasible": fap_feasible,
        "blockers": sorted(blockers),
        "recommended_next_action": "Use the isolated Python 3.8 environment only if Open3D/GeoTransformer imports pass; otherwise create a GeoTransformer-compatible Python 3.8/3.9 env manually. Then implement an official pack-format adapter from Stage6 pairs before running baseline smoke.",
    }
    write_json(output_dir / "stage20c_dashboard.json", dashboard)
    write_text(output_dir / "stage20c_report.md", json.dumps(dashboard, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
