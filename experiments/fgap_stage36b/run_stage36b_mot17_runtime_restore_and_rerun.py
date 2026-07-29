from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from runtime_restore import create_venv_and_install, discover_python_runtime, ensure_dir, venv_python, write_csv, write_json, write_text


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        return list(csv.DictReader(handle))


def protected_status(repo_root: Path) -> tuple[str, bool]:
    if shutil.which("git") is None:
        return "GIT_UNAVAILABLE_DIFF_NOT_COMPUTED", False
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo_root), text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        return "GIT_DIFF_FAILED:" + proc.stderr.strip(), True
    return ("CLEAN" if not proc.stdout.strip() else "DIFF_PRESENT"), True


def validate_inputs(repo_root: Path, mot_root: Path, npy_root: Path, stage34a: Path, stage33a: Path, output_dir: Path) -> dict[str, Any]:
    stage = ensure_dir(output_dir / "stage36b_c_input_validation")
    checks = [
        ("split_verification", stage34a / "stage34a_a_split" / "mot17_split_verification.csv"),
        ("llm_labels", stage34a / "stage34a_c_llm_teacher" / "mot17_llm_parsed.jsonl"),
        ("student_model", stage34a / "stage34a_d_student" / "student_model.pkl"),
        ("student_predictions", stage34a / "stage34a_d_student" / "student_predictions.csv"),
        ("diffusion_forgetting", stage34a / "stage34a_e_forgetting" / "node_forgetting_audit.csv"),
        ("edge_forgetting", stage34a / "stage34a_e_forgetting" / "edge_forgetting_audit.csv"),
        ("measured_sensitivity", stage34a / "stage34a_f_sensitivity" / "node_sensitivity.csv"),
        ("partition_config", stage34a / "stage34a_g_partition" / "selected_config.json"),
        ("stage33a_metrics", stage33a / "stage33a_c_metrics" / "mot17_metric_summary.csv"),
        ("mot17_data", mot_root),
        ("npytrain_gt", npy_root),
    ]
    rows = []
    for name, path in checks:
        rows.append({"component": name, "path": str(path), "exists": path.exists(), "size_bytes": path.stat().st_size if path.exists() and path.is_file() else "", "status": "PRESENT" if path.exists() else "MISSING"})
    write_csv(stage / "stage34a_input_validation.csv", rows, ["component", "path", "exists", "size_bytes", "status"])
    missing = [r["component"] for r in rows if r["status"] == "MISSING"]
    report = ["# Stage 36B Input Validation", "", f"- Missing required components: `{'; '.join(missing) if missing else 'none'}`", ""]
    for r in rows:
        report.append(f"- {r['component']}: `{r['status']}`")
    write_text(stage / "input_validation_report.md", "\n".join(report) + "\n")
    return {"input_rows": rows, "input_missing": missing}


def classify_fidelity(output_dir: Path, dashboard: dict[str, Any]) -> str:
    stage = ensure_dir(output_dir / "stage36b_f_fidelity")
    checks = {
        "LLM Teacher reused": dashboard["llm_teacher_reused"],
        "MOT17 Student reused": dashboard["student_reused"],
        "diffusion-style node forgetting used": dashboard["diffusion_forgetting_used"],
        "edge forgetting used": dashboard["edge_forgetting_used"],
        "measured sensitivity used": dashboard["measured_sensitivity_used"],
        "sensitivity-weighted partition used": dashboard["sensitivity_partition_used"],
        "retained-association outputs generated": dashboard["retained_association_outputs_generated"],
        "fresh MOT tracking metrics recomputed": dashboard["full_fidelity_tracking_metrics_recomputed"],
        "candidate reduction computed": dashboard["candidate_reduction"] not in {"", None},
    }
    status = "FULL_FIDELITY_MOT17_CONTROLLED" if all(checks.values()) else "PARTIAL_FIDELITY_MOT17_CONTROLLED"
    rows = [{"component": k, "active": v} for k, v in checks.items()]
    write_csv(stage / "mot17_full_fidelity_status.csv", rows + [{"component": "STATUS", "active": status}], ["component", "active"])
    write_text(stage / "mot17_full_fidelity_report.md", "# MOT17 Full-Fidelity Status\n\n" + "\n".join(f"- {k}: `{v}`" for k, v in checks.items()) + f"\n\nStatus: `{status}`\n")
    return status


def build_dashboard(output_dir: Path, dashboard: dict[str, Any]) -> None:
    write_json(output_dir / "stage36b_dashboard.json", dashboard)
    lines = [
        "# Stage 36B MOT17 Runtime Restore and Rerun",
        "",
        f"- Venv created: `{dashboard['venv_created']}`",
        f"- Dependencies installed: `{dashboard['dependencies_installed']}`",
        f"- torch/scipy/motmetrics: `{dashboard['torch_available']}` / `{dashboard['scipy_available']}` / `{dashboard['motmetrics_available']}`",
        f"- Retained association outputs generated: `{dashboard['retained_association_outputs_generated']}`",
        f"- Fresh full-fidelity metrics recomputed: `{dashboard['full_fidelity_tracking_metrics_recomputed']}`",
        f"- Method fidelity status: `{dashboard['method_fidelity_status']}`",
        f"- Blockers: `{'; '.join(dashboard['blockers']) if dashboard['blockers'] else 'none'}`",
        "",
        "## Recommended Next Action",
        "",
        dashboard["recommended_next_action"],
    ]
    write_text(output_dir / "stage36b_report.md", "\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--transfer_root", required=True)
    parser.add_argument("--mot_root", required=True)
    parser.add_argument("--npy_root", required=True)
    parser.add_argument("--stage36a_dir", required=True)
    parser.add_argument("--stage34a_dir", required=True)
    parser.add_argument("--stage33a_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--discover_python_runtime", action="store_true")
    parser.add_argument("--create_isolated_venv", action="store_true")
    parser.add_argument("--install_minimal_deps", action="store_true")
    parser.add_argument("--validate_stage34a_inputs", action="store_true")
    parser.add_argument("--generate_retained_associations", action="store_true")
    parser.add_argument("--recompute_fresh_mot_metrics", action="store_true")
    parser.add_argument("--classify_fidelity", action="store_true")
    parser.add_argument("--strict_no_fabrication", action="store_true")
    parser.add_argument("--strict_no_new_llm_api", action="store_true")
    parser.add_argument("--inside_stage36b_venv", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    transfer_root = Path(args.transfer_root).resolve()
    mot_root = Path(args.mot_root).resolve()
    npy_root = Path(args.npy_root).resolve()
    stage34a = (repo_root / args.stage34a_dir).resolve()
    stage33a = (repo_root / args.stage33a_dir).resolve()
    output_dir = ensure_dir((repo_root / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir).resolve())
    venv_dir = repo_root / ".venv_mot17_stage36b"
    prot, git_ok = protected_status(repo_root)
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    if not args.inside_stage36b_venv:
        discovery = discover_python_runtime(repo_root, transfer_root, output_dir) if args.discover_python_runtime else {"working_python": sys.executable, "blocked": False}
        if discovery.get("blocked"):
            dashboard = {"protected_source_diff_status": prot, "git_available": git_ok, "venv_created": False, "dependencies_installed": False, "torch_available": False, "scipy_available": False, "motmetrics_available": False, "mot17_data_found": mot_root.exists(), "npytrain_gt_found": npy_root.exists(), "llm_teacher_reused": False, "student_reused": False, "diffusion_forgetting_used": False, "edge_forgetting_used": False, "measured_sensitivity_used": False, "sensitivity_partition_used": False, "retained_association_outputs_generated": False, "full_fidelity_tracking_metrics_recomputed": False, "baseline_metrics": {}, "stage33a_metrics": {}, "full_fidelity_mot17_metrics": {}, "confidence_top_p_metrics": {}, "random_metrics": {}, "candidate_reduction": "", "missing_mot_metrics": [], "method_fidelity_status": "PARTIAL_FIDELITY_MOT17_CONTROLLED", "blockers": ["BLOCKED_NO_WORKING_PYTHON_RUNTIME"], "recommended_next_action": "Restore a working Python runtime that can create and run a venv."}
            build_dashboard(output_dir, dashboard)
            return 0
        env = create_venv_and_install(repo_root, venv_dir, output_dir, str(discovery["working_python"])) if args.create_isolated_venv and args.install_minimal_deps else {"venv_created": False, "dependencies_installed": False, "install_blocker": "ENV_SETUP_NOT_REQUESTED"}
        if not env["dependencies_installed"]:
            dashboard = {"protected_source_diff_status": prot, "git_available": git_ok, "venv_created": env["venv_created"], "dependencies_installed": False, "torch_available": False, "scipy_available": False, "motmetrics_available": False, "mot17_data_found": mot_root.exists(), "npytrain_gt_found": npy_root.exists(), "llm_teacher_reused": False, "student_reused": False, "diffusion_forgetting_used": False, "edge_forgetting_used": False, "measured_sensitivity_used": False, "sensitivity_partition_used": False, "retained_association_outputs_generated": False, "full_fidelity_tracking_metrics_recomputed": False, "baseline_metrics": {}, "stage33a_metrics": {}, "full_fidelity_mot17_metrics": {}, "confidence_top_p_metrics": {}, "random_metrics": {}, "candidate_reduction": "", "missing_mot_metrics": [], "method_fidelity_status": "PARTIAL_FIDELITY_MOT17_CONTROLLED", "blockers": [env["install_blocker"]], "recommended_next_action": "Install failed; restore old Python environment or export per-frame association ledgers from old device."}
            build_dashboard(output_dir, dashboard)
            print(json.dumps(dashboard, indent=2))
            return 0
        re_args = [str(venv_python(venv_dir)), str(Path(__file__).resolve()), *sys.argv[1:], "--inside_stage36b_venv"]
        child_env = os.environ.copy()
        existing_pythonpath = child_env.get("PYTHONPATH", "")
        child_env["PYTHONPATH"] = str(repo_root) if not existing_pythonpath else str(repo_root) + os.pathsep + existing_pythonpath
        proc = subprocess.run(re_args, cwd=str(repo_root), text=True, env=child_env)
        return proc.returncode

    from mot17_retained_association_generator import generate_retained_associations
    from mot17_fresh_metric_recompute import recompute_metrics

    validation = validate_inputs(repo_root, mot_root, npy_root, stage34a, stage33a, output_dir) if args.validate_stage34a_inputs else {"input_missing": []}
    blockers = list(validation["input_missing"])
    retained = {"retained_generated": False, "retained_blockers": [], "candidate_reduction": ""}
    metrics = {"summary_rows": [], "full_metrics": {}, "baseline_metrics": {}, "stage33a_metrics": {}, "missing_metrics": [], "metric_blockers": []}
    if not blockers and args.generate_retained_associations:
        retained = generate_retained_associations(repo_root, npy_root, stage34a, output_dir)
        blockers.extend(retained["retained_blockers"])
    if not blockers and args.recompute_fresh_mot_metrics:
        metrics = recompute_metrics(repo_root, stage33a, output_dir, retained["candidate_reduction"])
        blockers.extend(metrics["metric_blockers"])

    import torch, scipy, motmetrics

    full_metrics = metrics.get("full_metrics", {})
    dashboard = {
        "protected_source_diff_status": prot,
        "git_available": git_ok,
        "venv_created": True,
        "dependencies_installed": True,
        "torch_available": True,
        "scipy_available": True,
        "motmetrics_available": True,
        "mot17_data_found": mot_root.exists(),
        "npytrain_gt_found": npy_root.exists(),
        "llm_teacher_reused": (stage34a / "stage34a_c_llm_teacher" / "mot17_llm_parsed.jsonl").exists(),
        "student_reused": (stage34a / "stage34a_d_student" / "student_predictions.csv").exists(),
        "diffusion_forgetting_used": (stage34a / "stage34a_e_forgetting" / "node_forgetting_audit.csv").exists(),
        "edge_forgetting_used": (stage34a / "stage34a_e_forgetting" / "edge_forgetting_audit.csv").exists(),
        "measured_sensitivity_used": (stage34a / "stage34a_f_sensitivity" / "node_sensitivity.csv").exists(),
        "sensitivity_partition_used": (stage34a / "stage34a_g_partition" / "selected_config.json").exists(),
        "retained_association_outputs_generated": retained["retained_generated"],
        "full_fidelity_tracking_metrics_recomputed": bool(full_metrics),
        "baseline_metrics": metrics.get("baseline_metrics", {}),
        "stage33a_metrics": metrics.get("stage33a_metrics", {}),
        "full_fidelity_mot17_metrics": full_metrics,
        "confidence_top_p_metrics": next((r for r in metrics.get("summary_rows", []) if r.get("method") == "confidence_top_p_same_retained"), {}),
        "random_metrics": next((r for r in metrics.get("summary_rows", []) if r.get("method") == "random_same_retained"), {}),
        "candidate_reduction": retained["candidate_reduction"],
        "missing_mot_metrics": metrics.get("missing_metrics", []),
        "method_fidelity_status": "UNCLASSIFIED",
        "blockers": sorted(set(str(b) for b in blockers if b)),
        "recommended_next_action": "",
    }
    dashboard["method_fidelity_status"] = classify_fidelity(output_dir, dashboard) if args.classify_fidelity else "NOT_CLASSIFIED"
    if dashboard["method_fidelity_status"] == "FULL_FIDELITY_MOT17_CONTROLLED":
        dashboard["recommended_next_action"] = "Apply Stage 36B MOT full-fidelity patch to final ledger and rerun consistency locks."
    elif dashboard["blockers"]:
        dashboard["recommended_next_action"] = "Partial fidelity remains; resolve listed blockers before claiming MOT17 full fidelity."
    else:
        dashboard["recommended_next_action"] = "Inspect Stage 36B artifacts before ledger patching."
    build_dashboard(output_dir, dashboard)
    print(json.dumps(dashboard, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
