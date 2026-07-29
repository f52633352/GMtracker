from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO_IMPORT_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_IMPORT_ROOT))

from experiments.fgap_stage23.geotransformer_cuda_env_setup import (
    audit_cuda_capability,
    create_or_check_cuda_env,
    flatten_blockers,
    write_audit_outputs,
    write_env_outputs,
)
from experiments.fgap_stage23.geotransformer_cuda_forward_smoke import run_forward_smoke
from experiments.fgap_stage23.geotransformer_cuda_metric_adapter import run_metric_adapter
from experiments.fgap_stage23.geotransformer_official_ext_build import build_official_extension


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 23 GeoTransformer official CUDA-extension smoke.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--geotransformer_root", required=True)
    parser.add_argument("--geotransformer_checkpoint", required=True)
    parser.add_argument("--packed_data_dir", required=True)
    parser.add_argument("--stage20f_dir", required=True)
    parser.add_argument("--audit_cuda", action="store_true")
    parser.add_argument("--create_cuda_env_if_possible", action="store_true")
    parser.add_argument("--build_official_ext", action="store_true")
    parser.add_argument("--run_forward_smoke", action="store_true")
    parser.add_argument("--run_metric_adapter", action="store_true")
    parser.add_argument("--compare_cpu_smoke", action="store_true")
    parser.add_argument("--analyze_fapmatcher_readiness", action="store_true")
    parser.add_argument("--max_pairs", type=int, default=5)
    parser.add_argument("--skip_scannet", action="store_true")
    parser.add_argument("--skip_mot17", action="store_true")
    parser.add_argument("--strict_no_fallback", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    geotransformer_root = (repo_root / args.geotransformer_root).resolve()
    checkpoint = (repo_root / args.geotransformer_checkpoint).resolve()
    packed_data_dir = (repo_root / args.packed_data_dir).resolve()
    stage20f_dir = (repo_root / args.stage20f_dir).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    audit_dir = output_dir / "stage23a_cuda_audit"
    env_dir = output_dir / "stage23b_cuda_env"
    ext_dir = output_dir / "stage23c_ext_build"
    forward_dir = output_dir / "stage23d_forward_smoke"
    metric_dir = output_dir / "stage23e_metrics"
    compare_dir = output_dir / "stage23f_cpu_vs_cuda"
    readiness_dir = output_dir / "stage23g_readiness"

    audit = audit_cuda_capability() if args.audit_cuda else {}
    env_result = {"env_ready": False, "cuda_env_name": "geotransformer_cuda38", "blockers": ["CUDA_AUDIT_NOT_RUN"]}
    if args.create_cuda_env_if_possible:
        env_result = create_or_check_cuda_env("geotransformer_cuda38", audit, env_dir)
    write_audit_outputs(audit, env_result, audit_dir)
    write_env_outputs(env_result, env_dir)

    ext_result = {
        "official_ext_build_attempted": False,
        "official_ext_build_success": False,
        "geotransformer_ext_import_ready": False,
        "blockers": ["OFFICIAL_EXT_BUILD_NOT_RUN"],
    }
    if args.build_official_ext:
        ext_result = build_official_extension(
            geotransformer_root,
            str(env_result.get("cuda_env_name", "geotransformer_cuda38")),
            bool(env_result.get("env_ready")),
            ext_dir,
        )

    forward_result = {"forward_smoke_run": False, "forward_success_count": 0, "outputs_pickle": "", "blockers": ["FORWARD_NOT_RUN"]}
    if args.run_forward_smoke:
        forward_result = run_forward_smoke(
            repo_root,
            geotransformer_root,
            checkpoint,
            packed_data_dir,
            str(env_result.get("cuda_env_name", "geotransformer_cuda38")),
            bool(ext_result.get("geotransformer_ext_import_ready")),
            args.max_pairs,
            forward_dir,
        )

    metric_result = {"metrics": {}, "metric_adapter_ready": False, "blockers": ["METRIC_ADAPTER_NOT_RUN"]}
    if args.run_metric_adapter:
        metric_result = run_metric_adapter(str(forward_result.get("outputs_pickle", "")), metric_dir)

    comparison_available = False
    if args.compare_cpu_smoke:
        comparison_available = write_cpu_vs_cuda(stage20f_dir, metric_result.get("metrics", {}), compare_dir)

    readiness = write_readiness(
        readiness_dir,
        ext_result,
        forward_result,
        metric_result,
    )

    protected = protected_diff_status(repo_root)
    blockers = flatten_blockers(
        [
            env_result.get("blockers", []),
            ext_result.get("blockers", []),
            forward_result.get("blockers", []),
            metric_result.get("blockers", []),
            readiness.get("blockers", []),
        ]
    )
    dashboard = {
        "protected_source_diff": protected,
        "cuda_capability_status": audit.get("cuda_capability_status", "UNKNOWN"),
        "cuda_env_created": bool(env_result.get("cuda_env_created", False)),
        "cuda_env_name": env_result.get("cuda_env_name", "geotransformer_cuda38"),
        "torch_cuda_available": bool(env_result.get("torch_cuda_available", False)),
        "nvcc_available": bool(audit.get("nvcc_available", False)),
        "cuda_home_status": "set" if audit.get("CUDA_HOME") else "unset",
        "official_ext_build_attempted": bool(ext_result.get("official_ext_build_attempted", False)),
        "official_ext_build_success": bool(ext_result.get("official_ext_build_success", False)),
        "geotransformer_ext_import_ready": bool(ext_result.get("geotransformer_ext_import_ready", False)),
        "forward_smoke_run": bool(forward_result.get("forward_smoke_run", False)),
        "forward_success_count": int(forward_result.get("forward_success_count", 0)),
        "geotransformer_cuda_metrics": metric_result.get("metrics", {}),
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "cpu_vs_cuda_comparison_available": comparison_available,
        "fapmatcher_official_integration_ready": bool(readiness.get("fapmatcher_official_integration_ready", False)),
        "blockers": blockers,
        "recommended_next_action": recommend_next_action(blockers, dashboard_stub_success(ext_result, forward_result)),
    }
    (output_dir / "stage23_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    write_final_report(output_dir, dashboard)


def protected_diff_status(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "diff", "--", "GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"],
        cwd=str(repo_root),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        return f"UNKNOWN: {proc.stderr.strip()}"
    return "CLEAN" if not proc.stdout.strip() else "DIRTY"


def write_cpu_vs_cuda(stage20f_dir: Path, cuda_metrics: Dict[str, object], output_dir: Path) -> bool:
    output_dir.mkdir(parents=True, exist_ok=True)
    cpu_dashboard_path = stage20f_dir / "stage20f_dashboard.json"
    cpu_metrics: Dict[str, object] = {}
    if cpu_dashboard_path.exists():
        cpu_metrics = json.loads(cpu_dashboard_path.read_text(encoding="utf-8")).get("geotransformer_metrics", {})
    rows = []
    if cpu_metrics:
        rows.append({"method": "GeoTransformer CPU-smoke adapter", **cpu_metrics})
    if cuda_metrics:
        rows.append({"method": "GeoTransformer official CUDA extension", **cuda_metrics})
    with (output_dir / "cpu_vs_cuda_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = sorted({key for row in rows for key in row.keys()}) or ["method"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    report = [
        "# Stage 23 CPU-Smoke vs Official CUDA Comparison",
        "",
        f"- CPU-smoke metrics available: `{bool(cpu_metrics)}`",
        f"- Official CUDA metrics available: `{bool(cuda_metrics)}`",
    ]
    (output_dir / "cpu_vs_cuda_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return bool(cpu_metrics and cuda_metrics)


def write_readiness(
    output_dir: Path,
    ext_result: Dict[str, object],
    forward_result: Dict[str, object],
    metric_result: Dict[str, object],
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    ready = bool(
        ext_result.get("geotransformer_ext_import_ready")
        and int(forward_result.get("forward_success_count", 0)) > 0
        and metric_result.get("metric_adapter_ready")
    )
    blockers = [] if ready else ["OFFICIAL_GEOTRANSFORMER_BASELINE_NOT_READY"]
    rows = [
        {
            "component": "official_extension_baseline",
            "ready": ready,
            "details": "Official CUDA extension forward and metrics available." if ready else "Official CUDA extension baseline did not run.",
        },
        {
            "component": "fapmatcher_official_integration",
            "ready": ready,
            "details": "Proceed to Stage 24 only after official extension baseline succeeds.",
        },
    ]
    with (output_dir / "fapmatcher_official_geotransformer_readiness.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["component", "ready", "details"])
        writer.writeheader()
        writer.writerows(rows)
    plan = [
        "# FAPMatcher Official GeoTransformer Readiness",
        "",
        f"- Official extension import ready: `{ext_result.get('geotransformer_ext_import_ready')}`",
        f"- Forward success count: `{forward_result.get('forward_success_count', 0)}`",
        f"- Metric adapter ready: `{metric_result.get('metric_adapter_ready')}`",
        f"- FAPMatcher official integration ready: `{ready}`",
    ]
    (output_dir / "fapmatcher_official_geotransformer_plan.md").write_text("\n".join(plan) + "\n", encoding="utf-8")
    return {"fapmatcher_official_integration_ready": ready, "blockers": blockers}


def dashboard_stub_success(ext_result: Dict[str, object], forward_result: Dict[str, object]) -> bool:
    return bool(ext_result.get("official_ext_build_success") and int(forward_result.get("forward_success_count", 0)) > 0)


def recommend_next_action(blockers: List[str], success: bool) -> str:
    if success:
        return "Stage 24 can integrate FAPMatcher with the official GeoTransformer CUDA-extension baseline."
    if "BLOCKED_SYSTEM_COMPILER" in blockers:
        return (
            "Official CUDA extension is blocked by missing Windows system compiler/MSVC build tools. "
            "Ask for approval to install/configure Visual Studio Build Tools and CUDA/NVCC, or continue with CPU-smoke fidelity upgrades."
        )
    if "BLOCKED_NVCC_UNAVAILABLE" in blockers or "CUDA_ENV_NOT_READY" in blockers:
        return "Configure a CUDA-capable isolated environment with CUDA torch and nvcc, then rerun Stage 23."
    return "Resolve the listed official CUDA-extension blockers before attempting FAPMatcher integration."


def write_final_report(output_dir: Path, dashboard: Dict[str, object]) -> None:
    report = [
        "# Stage 23 GeoTransformer Official CUDA Extension Smoke",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- CUDA capability status: `{dashboard['cuda_capability_status']}`",
        f"- CUDA env created: `{dashboard['cuda_env_created']}`",
        f"- Torch CUDA available: `{dashboard['torch_cuda_available']}`",
        f"- nvcc available: `{dashboard['nvcc_available']}`",
        f"- CUDA_HOME: `{dashboard['cuda_home_status']}`",
        f"- Official extension build attempted: `{dashboard['official_ext_build_attempted']}`",
        f"- Official extension build success: `{dashboard['official_ext_build_success']}`",
        f"- geotransformer.ext import ready: `{dashboard['geotransformer_ext_import_ready']}`",
        f"- Forward smoke run: `{dashboard['forward_smoke_run']}`",
        f"- Forward success count: `{dashboard['forward_success_count']}`",
        f"- Exact PIR available: `{dashboard['exact_pir_available']}`",
        f"- PIR_proxy used: `{dashboard['pir_proxy_used']}`",
        f"- FAPMatcher official integration ready: `{dashboard['fapmatcher_official_integration_ready']}`",
        f"- Blockers: `{', '.join(dashboard['blockers']) or 'none'}`",
        "",
        f"Recommended next action: {dashboard['recommended_next_action']}",
    ]
    (output_dir / "stage23_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
