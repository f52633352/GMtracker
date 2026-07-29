from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List

from geotransformer_ext_builder import (
    classify_build_failure,
    find_built_extensions,
    import_ext_check,
    inspect_extension,
    inspection_markdown,
    run_conda_python,
)
from geotransformer_forward_after_ext import run_forward_and_metrics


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
            for key in row.keys():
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


def run_build(geotransformer_root: Path) -> Dict[str, object]:
    # README-documented command: python setup.py build develop.
    result = run_conda_python(ENV_NAME, geotransformer_root, ["setup.py", "build", "develop"], timeout_sec=600)
    result["built_extensions"] = find_built_extensions(geotransformer_root)
    result["success"] = result["returncode"] == 0
    if not result["success"]:
        result["blocker"] = classify_build_failure(str(result["stdout"]), str(result["stderr"]))
    else:
        result["blocker"] = ""
    return result


def readiness_rows(forward_success_count: int, metric_ready: bool) -> List[Dict[str, object]]:
    return [
        {"component": "clean_geotransformer_correspondences", "ready": forward_success_count > 0, "notes": "Requires successful forward output."},
        {"component": "confidence_or_score_outputs", "ready": forward_success_count > 0, "notes": "GeoTransformer exposes `corr_scores` after forward."},
        {"component": "node_descriptors_or_embeddings", "ready": forward_success_count > 0, "notes": "Coarse/fine feature tensors are available after forward."},
        {"component": "local_geometric_graph", "ready": forward_success_count > 0, "notes": "Stack-mode collate builds multi-stage neighbors after extension import succeeds."},
        {"component": "transform_estimation_output", "ready": forward_success_count > 0, "notes": "GeoTransformer output should include `estimated_transform`."},
        {"component": "metric_adapter", "ready": metric_ready, "notes": "IR/FMR/RR/RRE/RTE require forward outputs; exact PIR labels remain unavailable."},
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--geotransformer_root", required=True)
    parser.add_argument("--geotransformer_checkpoint", required=True)
    parser.add_argument("--stage20d_dir", required=True)
    parser.add_argument("--packed_data_dir", required=True)
    parser.add_argument("--inspect_ext", action="store_true")
    parser.add_argument("--build_ext", action="store_true")
    parser.add_argument("--run_ext_import_check", action="store_true")
    parser.add_argument("--run_forward_smoke", action="store_true")
    parser.add_argument("--run_metric_adapter", action="store_true")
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

    stage_a = ensure_dir(output_dir / "stage20e_a_ext_inspection")
    stage_b = ensure_dir(output_dir / "stage20e_b_ext_build")
    stage_c = ensure_dir(output_dir / "stage20e_c_forward")
    stage_d = ensure_dir(output_dir / "stage20e_d_metrics")
    stage_e = ensure_dir(output_dir / "stage20e_e_readiness")

    ext_info: Dict[str, object] = {}
    if args.inspect_ext:
        ext_info = inspect_extension(geotransformer_root)
        write_json(stage_a / "geotransformer_ext_build_inspection.json", ext_info)
        write_text(stage_a / "geotransformer_ext_build_inspection.md", inspection_markdown(ext_info))

    build_result: Dict[str, object] = {"success": False, "command": "", "blocker": "BUILD_NOT_ATTEMPTED"}
    if args.build_ext:
        build_result = run_build(geotransformer_root)
        write_text(stage_b / "ext_build_command.txt", str(build_result["command"]) + "\n")
        write_text(
            stage_b / "ext_build_log.txt",
            "STDOUT\n======\n"
            + str(build_result.get("stdout", ""))
            + "\n\nSTDERR\n======\n"
            + str(build_result.get("stderr", "")),
        )
        write_text(
            stage_b / "ext_build_report.md",
            "# Extension Build Report\n\n"
            f"- Command: `{build_result.get('command', '')}`\n"
            f"- Return code: `{build_result.get('returncode', '')}`\n"
            f"- Success: `{str(build_result.get('success', False)).lower()}`\n"
            f"- Blocker: `{build_result.get('blocker', '')}`\n"
            f"- Built extension files: `{'; '.join(build_result.get('built_extensions', []))}`\n",
        )

    ext_import_ready = False
    import_result: Dict[str, object] = {}
    if args.run_ext_import_check:
        import_result = import_ext_check(ENV_NAME, geotransformer_root)
        ext_import_ready = import_result["returncode"] == 0 and "IMPORT_OK" in str(import_result["stdout"])
        write_csv(
            stage_b / "ext_import_check.csv",
            [
                {
                    "module": "geotransformer.ext",
                    "import_ready": ext_import_ready,
                    "returncode": import_result["returncode"],
                    "stdout": import_result["stdout"].strip(),
                    "stderr": import_result["stderr"].strip(),
                }
            ],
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
    if args.run_forward_smoke and ext_import_ready:
        result = run_forward_and_metrics(geotransformer_root, checkpoint_path, packed_data_dir, args.max_pairs)
        forward_rows = result["forward_rows"]
        metric_rows = result["metric_rows"] if args.run_metric_adapter else []
        metric_summary = result["metric_summary"] if args.run_metric_adapter else metric_summary
        forward_info = result["model_info"]
    elif args.run_forward_smoke:
        forward_info = {"status": "skipped", "reason": "geotransformer.ext import is not ready"}

    write_csv(stage_c / "forward_smoke_pair_outputs.csv", forward_rows)
    write_json(stage_c / "forward_output_key_audit.json", forward_info)
    forward_success_count = sum(1 for row in forward_rows if row.get("forward_success"))
    write_text(
        stage_c / "forward_smoke_report.md",
        "# Forward Smoke Report\n\n"
        f"- Forward attempted: `{str(bool(forward_rows)).lower()}`\n"
        f"- Forward success count: `{forward_success_count}`\n"
        f"- Skip/status reason: `{forward_info.get('reason', '')}`\n",
    )

    write_csv(stage_d / "geotransformer_pair_metrics.csv", metric_rows)
    write_csv(stage_d / "geotransformer_summary.csv", [metric_summary])
    write_text(
        stage_d / "metric_adapter_report.md",
        "# Metric Adapter Report\n\n"
        "- Exact PIR labels are unavailable, so exact PIR is not reported.\n"
        f"- Metric rows computed: `{len(metric_rows)}`\n",
    )

    readiness = readiness_rows(forward_success_count, bool(metric_rows))
    feasible = all(row["ready"] for row in readiness)
    if args.analyze_fapmatcher_readiness:
        write_csv(stage_e / "fapmatcher_geotransformer_readiness.csv", readiness)
        write_text(
            stage_e / "fapmatcher_geotransformer_plan.md",
            "# FAPMatcher GeoTransformer Readiness\n\n"
            f"- Feasible now: `{str(feasible).lower()}`\n"
            "- Integration remains blocked until GeoTransformer forward and metric outputs are available.\n",
        )

    blockers: List[str] = []
    if not build_result.get("success", False):
        blockers.append(str(build_result.get("blocker", "BUILD_NOT_ATTEMPTED")))
    if not ext_import_ready:
        blockers.append("BLOCKED_GEOTRANSFORMER_EXT_IMPORT")
    if args.run_forward_smoke and ext_import_ready and not forward_success_count:
        blockers.append("BLOCKED_FORWARD_SMOKE")
    if args.run_metric_adapter and not metric_rows:
        blockers.append("BLOCKED_METRIC_ADAPTER_NO_FORWARD_OUTPUTS")

    dashboard = {
        "protected_source_diff": protected_source_diff(repo_root),
        "env_name": ENV_NAME,
        "python_version": platform.python_version(),
        "ext_inspected": bool(ext_info),
        "ext_build_attempted": bool(args.build_ext),
        "ext_build_success": bool(build_result.get("success", False)),
        "geotransformer_ext_import_ready": ext_import_ready,
        "forward_smoke_run": bool(forward_rows),
        "forward_success_count": forward_success_count,
        "geotransformer_metrics": metric_summary,
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "metric_adapter_ready": bool(metric_rows),
        "fapmatcher_integration_feasible": feasible,
        "blockers": blockers,
        "recommended_next_action": recommended_next_action(blockers),
    }
    write_json(output_dir / "stage20e_dashboard.json", dashboard)
    write_text(output_dir / "stage20e_report.md", report_text(dashboard, build_result, import_result))
    print(json.dumps(dashboard, indent=2))


def recommended_next_action(blockers: List[str]) -> str:
    if "BLOCKED_CUDA_EXTENSION_REQUIRED" in blockers:
        return "Use a CUDA-capable GeoTransformer environment/toolchain or create an explicitly approved CPU-only extension build patch; then rerun Stage 20E."
    if "BLOCKED_NO_COMPILER" in blockers or "BLOCKED_WINDOWS_BUILD" in blockers:
        return "Install a compatible C++ build toolchain for the isolated environment, then rerun Stage 20E."
    if "BLOCKED_GEOTRANSFORMER_EXT_IMPORT" in blockers:
        return "Resolve native extension build/import before model forward smoke."
    return "If forward metrics are available, proceed to a GeoTransformer+FAPMatcher integration plan; otherwise resolve listed blockers."


def report_text(dashboard: Dict[str, object], build_result: Dict[str, object], import_result: Dict[str, object]) -> str:
    return "\n".join(
        [
            "# Stage 20E GeoTransformer Extension Smoke",
            "",
            f"- Protected source diff: `{dashboard['protected_source_diff']}`",
            f"- Build command: `{build_result.get('command', '')}`",
            f"- Extension build success: `{str(dashboard['ext_build_success']).lower()}`",
            f"- Extension import ready: `{str(dashboard['geotransformer_ext_import_ready']).lower()}`",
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
