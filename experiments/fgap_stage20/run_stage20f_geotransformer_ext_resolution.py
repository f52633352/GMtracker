from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List

import torch

from geotransformer_cpu_ext_adapter import install_cpu_smoke_adapter, patch_torch_cuda_noop_for_cpu_smoke
from geotransformer_ext_builder import classify_build_failure, import_ext_check, run_conda_python
from geotransformer_ext_resolution import (
    audit_cuda_toolchain,
    cpu_feasibility_report,
    cuda_audit_report,
    import_trace_rows,
    inspect_extension_sources,
    nvcc_version,
    operator_inventory_rows,
)
from geotransformer_forward_after_ext import load_packed_items
from geotransformer_forward_cpu_smoke import run_cpu_adapter_forward
from geotransformer_smoke_runner import collate_validate


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]
ENV_NAME = "geotransformer_py38"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Dict[str, object]], fieldnames: List[str] | None = None) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    keys: List[str] = []
    if fieldnames is None:
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def protected_source_diff(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "diff", "--", *PROTECTED],
        cwd=repo_root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def build_cuda_if_available(cuda_row: Dict[str, object], geotransformer_root: Path) -> Dict[str, object]:
    if not (cuda_row["torch_cuda_available"] and cuda_row["cuda_home_set"] and cuda_row["nvcc_available"]):
        return {"attempted": False, "success": False, "blocker": "CUDA_NOT_AVAILABLE_FOR_OFFICIAL_BUILD"}
    result = run_conda_python(ENV_NAME, geotransformer_root, ["setup.py", "build", "develop"], timeout_sec=600)
    success = result["returncode"] == 0
    return {
        "attempted": True,
        "success": success,
        "command": result["command"],
        "stdout": result["stdout"],
        "stderr": result["stderr"],
        "blocker": "" if success else classify_build_failure(str(result["stdout"]), str(result["stderr"])),
    }


def readiness_rows(forward_success_count: int, metric_ready: bool) -> List[Dict[str, object]]:
    return [
        {"component": "clean_geotransformer_correspondences", "ready": forward_success_count > 0, "notes": "Requires forward output."},
        {"component": "score_outputs", "ready": forward_success_count > 0, "notes": "GeoTransformer output should include corr_scores."},
        {"component": "embeddings_or_descriptors", "ready": forward_success_count > 0, "notes": "Coarse/fine features are available only after forward."},
        {"component": "geometric_graph", "ready": forward_success_count > 0, "notes": "Collate neighbors available if adapter/extension validates."},
        {"component": "measured_sensitivity_future", "ready": forward_success_count > 0, "notes": "Requires rerunnable clean/forgotten forward path."},
        {"component": "local_partition_future", "ready": forward_success_count > 0, "notes": "Requires candidate correspondences and local graph."},
        {"component": "metric_adapter", "ready": metric_ready, "notes": "IR/FMR/RR/RRE/RTE require forward outputs; exact PIR unavailable."},
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--geotransformer_root", required=True)
    parser.add_argument("--geotransformer_checkpoint", required=True)
    parser.add_argument("--stage20d_dir", required=True)
    parser.add_argument("--stage20e_dir", required=True)
    parser.add_argument("--packed_data_dir", required=True)
    parser.add_argument("--audit_cuda_toolchain", action="store_true")
    parser.add_argument("--inspect_ext_source", action="store_true")
    parser.add_argument("--try_cuda_build_if_available", action="store_true")
    parser.add_argument("--try_cpu_extension_or_adapter_if_no_cuda", action="store_true")
    parser.add_argument("--run_forward_smoke_if_ready", action="store_true")
    parser.add_argument("--run_metric_adapter_if_ready", action="store_true")
    parser.add_argument("--analyze_fapmatcher_readiness", action="store_true")
    parser.add_argument("--max_pairs", type=int, default=5)
    parser.add_argument("--skip_scannet", action="store_true")
    parser.add_argument("--skip_mot17", action="store_true")
    parser.add_argument("--strict_no_fallback", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    geotransformer_root = (repo_root / args.geotransformer_root).resolve()
    checkpoint_path = (repo_root / args.geotransformer_checkpoint).resolve()
    packed_data_dir = (repo_root / args.packed_data_dir).resolve()
    output_dir = ensure_dir((repo_root / args.output_dir).resolve())

    stage_a = ensure_dir(output_dir / "stage20f_a_cuda_audit")
    stage_b = ensure_dir(output_dir / "stage20f_b_ext_source_inspection")
    stage_c = ensure_dir(output_dir / "stage20f_c_cuda_build")
    stage_d = ensure_dir(output_dir / "stage20f_d_cpu_adapter")
    stage_e = ensure_dir(output_dir / "stage20f_e_forward_smoke")
    stage_f = ensure_dir(output_dir / "stage20f_f_metrics")
    stage_g = ensure_dir(output_dir / "stage20f_g_readiness")

    cuda_row = audit_cuda_toolchain()
    if args.audit_cuda_toolchain:
        cuda_row["nvcc_version"] = nvcc_version()
        write_csv(stage_a / "cuda_toolchain_audit.csv", [cuda_row])
        write_text(stage_a / "cuda_toolchain_report.md", cuda_audit_report(cuda_row))

    ext_info: Dict[str, object] = {}
    if args.inspect_ext_source:
        ext_info = inspect_extension_sources(geotransformer_root)
        write_csv(stage_b / "extension_operator_inventory.csv", operator_inventory_rows(ext_info))
        write_csv(stage_b / "extension_import_trace.csv", import_trace_rows(ext_info))
        write_text(stage_b / "cpu_feasibility_report.md", cpu_feasibility_report(ext_info))

    cuda_build = {"attempted": False, "success": False, "blocker": "NOT_REQUESTED"}
    official_import_ready = False
    if args.try_cuda_build_if_available:
        cuda_build = build_cuda_if_available(cuda_row, geotransformer_root)
        write_text(
            stage_c / "cuda_ext_build_log.txt",
            "COMMAND\n=======\n"
            + str(cuda_build.get("command", "not attempted"))
            + "\n\nSTDOUT\n======\n"
            + str(cuda_build.get("stdout", ""))
            + "\n\nSTDERR\n======\n"
            + str(cuda_build.get("stderr", "")),
        )
        official_import = import_ext_check(ENV_NAME, geotransformer_root)
        official_import_ready = official_import["returncode"] == 0 and "IMPORT_OK" in str(official_import["stdout"])
        write_csv(
            stage_c / "cuda_ext_import_check.csv",
            [{"module": "geotransformer.ext", "import_ready": official_import_ready, "returncode": official_import["returncode"], "stdout": official_import["stdout"], "stderr": official_import["stderr"]}],
        )
        write_text(
            stage_c / "cuda_build_report.md",
            "# CUDA Build Report\n\n"
            f"- Attempted: `{str(cuda_build['attempted']).lower()}`\n"
            f"- Success: `{str(cuda_build['success']).lower()}`\n"
            f"- Blocker: `{cuda_build.get('blocker', '')}`\n",
        )

    cpu_extension_attempted = False
    cpu_extension_success = False
    cpu_smoke_adapter_used = False
    adapter_validated = False
    extension_mode = "NONE"
    adapter_info: Dict[str, object] = {}
    if args.try_cpu_extension_or_adapter_if_no_cuda and not official_import_ready:
        cpu_extension_attempted = False
        cpu_extension_success = False
        adapter_info = install_cpu_smoke_adapter()
        cuda_patch_info = patch_torch_cuda_noop_for_cpu_smoke()
        items = load_packed_items(packed_data_dir, args.max_pairs)
        collate_rows = collate_validate(geotransformer_root, items)
        adapter_validated = any(row.get("collate_ready") for row in collate_rows)
        cpu_smoke_adapter_used = True
        extension_mode = "CPU_SMOKE_ADAPTER" if adapter_validated else "CPU_SMOKE_ADAPTER_BLOCKED"
        write_text(stage_d / "cpu_extension_build_log.txt", "CPU extension build was not attempted; setup.py uses CUDAExtension. A process-local CPU smoke adapter was used instead.\n")
        write_csv(
            stage_d / "cpu_adapter_operator_mapping.csv",
            [
                {"operator": "grid_subsampling", "adapter": "numpy voxel mean"},
                {"operator": "radius_neighbors", "adapter": "sklearn.neighbors.NearestNeighbors radius query"},
                {"operator": "torch.Tensor.cuda", "adapter": "no-op for CPU smoke only", "patched": cuda_patch_info.get("patched", False)},
            ],
        )
        write_csv(stage_d / "cpu_adapter_validation.csv", collate_rows)
        write_text(
            stage_d / "cpu_adapter_report.md",
            "# CPU Adapter Report\n\n"
            f"- Adapter used: `{str(cpu_smoke_adapter_used).lower()}`\n"
            f"- Adapter validated by collate: `{str(adapter_validated).lower()}`\n"
            "- This is labeled `GEOTRANSFORMER_CPU_SMOKE_ADAPTER`, not an official benchmark path.\n",
        )

    forward_rows: List[Dict[str, object]] = []
    metric_rows: List[Dict[str, object]] = []
    metric_summary: Dict[str, object] = {
        "num_pairs": 0,
        "PIR": "NA",
        "PIR_proxy": "NA",
        "FMR": "NA",
        "IR": "NA",
        "RR": "NA",
        "RRE": "NA",
        "RTE": "NA",
    }
    forward_info: Dict[str, object] = {}
    if args.run_forward_smoke_if_ready and official_import_ready:
        # The official extension path is available in a subprocess import, but this process has not imported it.
        # Stage 20E runner should handle official extension forward in that case; Stage 20F focuses on CPU adapter when CUDA is absent.
        forward_info = {"status": "skipped", "reason": "official extension forward path not used by Stage20F runner"}
    elif args.run_forward_smoke_if_ready and adapter_validated:
        result = run_cpu_adapter_forward(geotransformer_root, checkpoint_path, packed_data_dir, args.max_pairs)
        forward_rows = result["forward_rows"]
        metric_rows = result["metric_rows"] if args.run_metric_adapter_if_ready else []
        metric_summary = result["metric_summary"] if args.run_metric_adapter_if_ready else metric_summary
        forward_info = result["model_info"]
        forward_info["adapter_info"] = result.get("adapter_info", {})
        forward_info["cuda_patch"] = result.get("cuda_patch", {})
        forward_info["view_patch"] = result.get("view_patch", {})
    else:
        forward_info = {"status": "skipped", "reason": "no validated extension or CPU adapter"}

    write_csv(stage_e / "forward_smoke_pair_outputs.csv", forward_rows)
    write_json(stage_e / "forward_output_key_audit.json", forward_info)
    forward_success_count = sum(1 for row in forward_rows if row.get("forward_success"))
    write_text(
        stage_e / "forward_smoke_report.md",
        "# Forward Smoke Report\n\n"
        f"- Extension mode: `{extension_mode}`\n"
        f"- Forward run: `{str(bool(forward_rows)).lower()}`\n"
        f"- Forward success count: `{forward_success_count}`\n"
        f"- Reason/status: `{forward_info.get('reason', '')}`\n",
    )

    write_csv(stage_f / "geotransformer_pair_metrics.csv", metric_rows)
    write_csv(stage_f / "geotransformer_summary.csv", [metric_summary])
    write_text(
        stage_f / "metric_adapter_report.md",
        "# Metric Adapter Report\n\n"
        f"- Extension mode: `{extension_mode}`\n"
        "- Exact PIR labels are unavailable; exact PIR is not reported.\n"
        f"- PIR_proxy used: `false`\n"
        f"- Metric rows computed: `{len(metric_rows)}`\n",
    )

    readiness = readiness_rows(forward_success_count, bool(metric_rows))
    feasible = all(row["ready"] for row in readiness)
    if args.analyze_fapmatcher_readiness:
        write_csv(stage_g / "fapmatcher_geotransformer_readiness.csv", readiness)
        write_text(
            stage_g / "fapmatcher_geotransformer_plan.md",
            "# FAPMatcher GeoTransformer Readiness\n\n"
            f"- Feasible now: `{str(feasible).lower()}`\n"
            f"- Extension mode: `{extension_mode}`\n"
            "- Do not implement FAPMatcher integration until the baseline forward/metric path is usable.\n",
        )

    blockers: List[str] = []
    if not cuda_row["torch_cuda_available"]:
        blockers.append("CUDA_UNAVAILABLE")
    if args.try_cuda_build_if_available and not cuda_build["attempted"]:
        blockers.append(str(cuda_build.get("blocker", "CUDA_NOT_AVAILABLE_FOR_OFFICIAL_BUILD")))
    if not official_import_ready and not adapter_validated:
        blockers.append("BLOCKED_GEOTRANSFORMER_EXT_IMPORT")
    if cpu_smoke_adapter_used and not adapter_validated:
        blockers.append("BLOCKED_CPU_SMOKE_ADAPTER_COLLATE")
    if args.run_forward_smoke_if_ready and adapter_validated and forward_success_count == 0:
        blockers.append("BLOCKED_FORWARD_SMOKE")
    if args.run_metric_adapter_if_ready and not metric_rows:
        blockers.append("BLOCKED_METRIC_ADAPTER_NO_FORWARD_OUTPUTS")

    dashboard = {
        "protected_source_diff": protected_source_diff(repo_root),
        "env_name": ENV_NAME,
        "python_version": cuda_row["python_version"],
        "torch_version": cuda_row["torch_version"],
        "torch_cuda_available": cuda_row["torch_cuda_available"],
        "cuda_home_set": cuda_row["cuda_home_set"],
        "nvcc_available": cuda_row["nvcc_available"],
        "official_cuda_build_attempted": bool(cuda_build["attempted"]),
        "official_cuda_build_success": bool(cuda_build["success"]),
        "cpu_extension_attempted": cpu_extension_attempted,
        "cpu_extension_success": cpu_extension_success,
        "cpu_smoke_adapter_used": cpu_smoke_adapter_used,
        "geotransformer_ext_import_ready": official_import_ready or adapter_validated,
        "forward_smoke_run": bool(forward_rows),
        "forward_success_count": forward_success_count,
        "extension_mode": extension_mode,
        "geotransformer_metrics": metric_summary,
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "metric_adapter_ready": bool(metric_rows),
        "fapmatcher_integration_feasible": feasible,
        "blockers": blockers,
        "recommended_next_action": recommended_next_action(blockers, extension_mode),
    }
    write_json(output_dir / "stage20f_dashboard.json", dashboard)
    write_text(output_dir / "stage20f_report.md", report_text(dashboard))
    print(json.dumps(dashboard, indent=2))


def recommended_next_action(blockers: List[str], extension_mode: str) -> str:
    if "BLOCKED_FORWARD_SMOKE" in blockers:
        return "Inspect CPU smoke forward traceback. If the adapter path is acceptable, patch only the smoke wrapper; otherwise move to a CUDA-capable GeoTransformer environment."
    if "BLOCKED_CPU_SMOKE_ADAPTER_COLLATE" in blockers:
        return "Fix CPU adapter semantics for stack-mode collate, or use CUDA-capable GeoTransformer environment."
    if "CUDA_UNAVAILABLE" in blockers and extension_mode.startswith("CPU_SMOKE_ADAPTER"):
        return "Use CPU smoke results only as non-official evidence; for metric-aligned GeoTransformer baseline, prefer a CUDA-capable environment."
    if "CUDA_UNAVAILABLE" in blockers:
        return "Use a CUDA-capable environment/toolchain for official GeoTransformer extension build, or approve more CPU smoke adapter work."
    return "Proceed based on readiness matrix."


def report_text(dashboard: Dict[str, object]) -> str:
    return "\n".join(
        [
            "# Stage 20F GeoTransformer Extension Resolution",
            "",
            f"- Protected source diff: `{dashboard['protected_source_diff']}`",
            f"- Torch CUDA available: `{str(dashboard['torch_cuda_available']).lower()}`",
            f"- CUDA_HOME set: `{str(dashboard['cuda_home_set']).lower()}`",
            f"- nvcc available: `{str(dashboard['nvcc_available']).lower()}`",
            f"- Official CUDA build attempted: `{str(dashboard['official_cuda_build_attempted']).lower()}`",
            f"- CPU smoke adapter used: `{str(dashboard['cpu_smoke_adapter_used']).lower()}`",
            f"- Extension mode: `{dashboard['extension_mode']}`",
            f"- Forward success count: `{dashboard['forward_success_count']}`",
            f"- Metric adapter ready: `{str(dashboard['metric_adapter_ready']).lower()}`",
            f"- FAPMatcher integration feasible: `{str(dashboard['fapmatcher_integration_feasible']).lower()}`",
            f"- Blockers: `{'; '.join(dashboard['blockers']) if dashboard['blockers'] else 'none'}`",
            "",
            "No FAPMatcher integration is implemented in this stage.",
        ]
    ) + "\n"


if __name__ == "__main__":
    main()
