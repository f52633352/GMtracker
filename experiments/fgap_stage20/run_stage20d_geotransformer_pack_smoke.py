from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch

from geotransformer_format_inspector import expected_format_markdown, inspect_expected_format, loader_trace_rows
from geotransformer_metric_adapter import compute_pair_metrics, summarize_metrics
from geotransformer_real_pack_adapter import make_item, read_manifest, save_items, validate_item
from geotransformer_smoke_runner import collate_validate, run_forward_smoke


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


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
    if fieldnames is None:
        keys = []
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


def audit_manifest_pairs(pairs: List[Dict[str, object]], data_root: Path) -> List[Dict[str, object]]:
    rows = []
    for pair in pairs:
        try:
            _, audit = make_item(pair, data_root)
            status = "ok"
            error = ""
        except Exception as exc:  # noqa: BLE001
            audit = {
                "pair_id": pair.get("pair_id", ""),
                "scene": pair.get("scene_id", ""),
                "source_fragment": pair.get("source_fragment", ""),
                "target_fragment": pair.get("target_fragment", ""),
            }
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
        audit["status"] = status
        audit["error"] = error
        audit["available_fields"] = ";".join(sorted(pair.keys()))
        rows.append(audit)
    return rows


def build_packed_items(pairs: List[Dict[str, object]], data_root: Path, out_dir: Path) -> tuple[List[Dict[str, object]], List[Dict[str, object]], List[Path]]:
    items = []
    validation_rows = []
    for pair in pairs:
        try:
            item, _ = make_item(pair, data_root)
            validation = validate_item(item)
            validation["pack_status"] = "ok" if validation["valid"] else "invalid"
            validation["error"] = ""
            if validation["valid"]:
                items.append(item)
        except Exception as exc:  # noqa: BLE001
            validation = {
                "pair_id": pair.get("pair_id", ""),
                "valid": False,
                "pack_status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        validation_rows.append(validation)
    paths = save_items(items, out_dir) if items else []
    for validation, path in zip([row for row in validation_rows if row.get("valid")], paths):
        validation["packed_path"] = str(path)
    return items, validation_rows, paths


def metric_rows_from_outputs(outputs: List[Dict[str, object]]) -> List[Dict[str, object]]:
    rows = []
    for output in outputs:
        if output.get("estimated_transform") is None:
            continue
        rows.append(compute_pair_metrics(output))
    return rows


def readiness_rows(forward_success_count: int, metric_ready: bool) -> List[Dict[str, object]]:
    return [
        {
            "component": "clean_correspondence_scores",
            "ready": forward_success_count > 0,
            "notes": "Available from `corr_scores` if model forward succeeds.",
        },
        {
            "component": "node_descriptors_or_embeddings",
            "ready": forward_success_count > 0,
            "notes": "Available as coarse/fine features in GeoTransformer output only after forward.",
        },
        {
            "component": "local_geometric_graph",
            "ready": forward_success_count > 0,
            "notes": "GeoTransformer collate provides multi-stage points/neighbors when collate succeeds.",
        },
        {
            "component": "candidate_correspondences",
            "ready": forward_success_count > 0,
            "notes": "Available as ref/src correspondence points if model forward succeeds.",
        },
        {
            "component": "metric_adapter",
            "ready": metric_ready,
            "notes": "IR/FMR/RR/RRE/RTE can be computed from correspondences and transform; exact PIR remains unavailable.",
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--geotransformer_root", required=True)
    parser.add_argument("--geotransformer_checkpoint", required=True)
    parser.add_argument("--threedmatch_manifest", required=True)
    parser.add_argument("--threedmatch_data_root", required=True)
    parser.add_argument("--stage6g_dir", required=True)
    parser.add_argument("--stage20c_dir", required=True)
    parser.add_argument("--inspect_format", action="store_true")
    parser.add_argument("--audit_stage6_pairs", action="store_true")
    parser.add_argument("--build_real_pack_adapter", action="store_true")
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
    manifest_path = Path(args.threedmatch_manifest)
    data_root = Path(args.threedmatch_data_root)
    output_dir = ensure_dir((repo_root / args.output_dir).resolve())

    stage_a = ensure_dir(output_dir / "stage20d_a_format_inspection")
    stage_b = ensure_dir(output_dir / "stage20d_b_stage6_pair_audit")
    stage_c = ensure_dir(output_dir / "stage20d_c_packed_data")
    stage_d = ensure_dir(output_dir / "stage20d_d_forward_smoke")
    stage_e = ensure_dir(output_dir / "stage20d_e_metrics")
    stage_f = ensure_dir(output_dir / "stage20d_f_readiness")

    expected_info = inspect_expected_format(geotransformer_root)
    if args.inspect_format:
        write_text(stage_a / "geotransformer_expected_item_format.md", expected_format_markdown(expected_info))
        write_csv(stage_a / "geotransformer_loader_trace.csv", loader_trace_rows(expected_info))
        write_json(stage_a / "geotransformer_forward_input_keys.json", expected_info["forward_required_keys"])
        write_text(
            stage_a / "format_inspection_report.md",
            "# Format Inspection Report\n\n"
            "The inspected official/demo-compatible GeoTransformer item requires `ref_points`, `src_points`, "
            "`ref_feats`, `src_feats`, and `transform`; stack-mode collate then creates the model input dictionary.\n",
        )

    pairs = read_manifest(manifest_path, max(args.max_pairs, 10))
    selected_pairs = pairs[: args.max_pairs]
    if args.audit_stage6_pairs:
        audit_rows = audit_manifest_pairs(pairs[:10], data_root)
        write_csv(stage_b / "stage6_pair_audit.csv", audit_rows)
        fields = sorted({key for pair in pairs[:10] for key in pair.keys()})
        write_json(stage_b / "stage6_available_fields.json", fields)
        write_text(
            stage_b / "stage6_pair_format_report.md",
            "# Stage 6 Pair Format Report\n\n"
            f"- Manifest: `{manifest_path}`\n"
            f"- Audited pairs: `{len(audit_rows)}`\n"
            "- Key fields include fragment paths, source/target keypoint and descriptor paths, a 4x4 `gt_transform`, "
            "and correspondence metadata.\n",
        )

    packed_items: List[Dict[str, object]] = []
    validation_rows: List[Dict[str, object]] = []
    collate_rows: List[Dict[str, object]] = []
    packed_paths: List[Path] = []
    if args.build_real_pack_adapter:
        packed_items, validation_rows, packed_paths = build_packed_items(selected_pairs, data_root, stage_c / "packed_items")
        write_csv(stage_c / "packed_pair_manifest.csv", [{"pair_id": item.get("pair_id", ""), "path": str(path)} for item, path in zip(packed_items, packed_paths)])
        write_csv(stage_c / "packed_item_validation.csv", validation_rows)
        if packed_items:
            collate_rows = collate_validate(geotransformer_root, packed_items)
        write_csv(stage_c / "packed_collate_validation.csv", collate_rows)
        valid_count = sum(1 for row in validation_rows if row.get("valid"))
        collate_count = sum(1 for row in collate_rows if row.get("collate_ready"))
        write_text(
            stage_c / "packed_data_report.md",
            "# Packed Data Report\n\n"
            f"- Requested pairs: `{len(selected_pairs)}`\n"
            f"- Packed valid items: `{valid_count}`\n"
            f"- Collate-ready items: `{collate_count}`\n"
            "- Adapter uses physical PLY fragments, one-valued features, and Stage 6 `gt_transform` as source-to-reference transform.\n",
        )

    forward_rows: List[Dict[str, object]] = []
    forward_outputs: List[Dict[str, object]] = []
    model_info: Dict[str, object] = {}
    if args.run_forward_smoke and packed_items:
        forward_rows, forward_outputs, model_info = run_forward_smoke(
            geotransformer_root, checkpoint_path, packed_items, args.max_pairs
        )
    write_csv(stage_d / "forward_smoke_pair_outputs.csv", forward_rows)
    write_json(stage_d / "forward_output_key_audit.json", model_info)
    forward_success_count = sum(1 for row in forward_rows if row.get("forward_success"))
    if not forward_rows:
        forward_status = "not_run"
    elif forward_success_count:
        forward_status = "success"
    else:
        forward_status = "failed"
    write_text(
        stage_d / "forward_smoke_report.md",
        "# Forward Smoke Report\n\n"
        f"- Status: `{forward_status}`\n"
        f"- Successful forwards: `{forward_success_count}`\n"
        f"- Model device: `{model_info.get('device', '')}`\n"
        f"- Model loaded: `{model_info.get('model_loaded', False)}`\n",
    )

    pair_metric_rows: List[Dict[str, object]] = []
    metric_summary: Dict[str, object] = summarize_metrics([])
    if args.run_metric_adapter and forward_outputs:
        pair_metric_rows = metric_rows_from_outputs(forward_outputs)
        metric_summary = summarize_metrics(pair_metric_rows)
    write_csv(stage_e / "geotransformer_pair_metrics.csv", pair_metric_rows)
    write_csv(stage_e / "geotransformer_summary.csv", [metric_summary])
    write_text(
        stage_e / "metric_adapter_report.md",
        "# Metric Adapter Report\n\n"
        "- Exact PIR labels are unavailable locally, so exact PIR is not reported.\n"
        "- If forward outputs exist, IR/FMR/RR/RRE/RTE are computed from GeoTransformer correspondences, estimated transform, and Stage 6 transform.\n"
        f"- Metric rows computed: `{len(pair_metric_rows)}`\n",
    )

    readiness = readiness_rows(forward_success_count, bool(pair_metric_rows))
    if args.analyze_fapmatcher_readiness:
        write_csv(stage_f / "fapmatcher_geotransformer_readiness.csv", readiness)
        feasible = all(row["ready"] for row in readiness)
        write_text(
            stage_f / "fapmatcher_geotransformer_plan.md",
            "# FAPMatcher-GeoTransformer Readiness\n\n"
            f"- Integration feasible now: `{str(feasible).lower()}`\n"
            "- Do not implement integration until a clean baseline forward/eval path exists.\n",
        )
    else:
        feasible = False

    protected_status = protected_source_diff(repo_root)
    blockers: List[str] = []
    if not checkpoint_path.exists():
        blockers.append("BLOCKED_CHECKPOINT_MISSING")
    if not packed_items:
        blockers.append("DATA_FORMAT_ADAPTER_BLOCKED")
    elif not any(row.get("collate_ready") for row in collate_rows):
        blockers.append("BLOCKED_COLLATE_FORMAT")
    if args.run_forward_smoke and forward_status == "failed":
        errors = [str(row.get("error", "")) for row in forward_rows if row.get("error")]
        if any("geotransformer.ext" in err or "grid_subsampling" in err or "radius" in err for err in errors):
            blockers.append("BLOCKED_GEOTRANSFORMER_EXTENSION")
        elif any("cuda" in err.lower() for err in errors):
            blockers.append("BLOCKED_CPU_INFERENCE")
        else:
            blockers.append("BLOCKED_RUNTIME_ERROR")
    if model_info.get("load_error"):
        load_error = str(model_info.get("load_error"))
        if "geotransformer.ext" in load_error:
            blockers.append("BLOCKED_GEOTRANSFORMER_EXTENSION")
        elif "cuda" in load_error.lower():
            blockers.append("BLOCKED_CPU_INFERENCE")
        else:
            blockers.append("BLOCKED_CHECKPOINT_LOAD")
    if args.run_metric_adapter and not pair_metric_rows:
        blockers.append("BLOCKED_METRIC_ADAPTER_NO_FORWARD_OUTPUTS")

    dashboard = {
        "protected_source_diff": protected_status,
        "env_name": "geotransformer_py38",
        "python_version": platform.python_version(),
        "open3d_ready": "open3d" in sys.modules or import_check("open3d"),
        "checkpoint_load_ready": bool(model_info.get("model_loaded", checkpoint_path.exists())),
        "expected_format_inspected": bool(args.inspect_format),
        "stage6_pair_count_available": count_lines(manifest_path),
        "packed_pair_count": len(packed_items),
        "packed_data_ready": bool(packed_items),
        "collate_ready": any(row.get("collate_ready") for row in collate_rows),
        "forward_smoke_run": bool(forward_rows),
        "forward_success_count": forward_success_count,
        "geotransformer_metrics": metric_summary,
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "metric_adapter_ready": bool(pair_metric_rows),
        "fapmatcher_integration_feasible": bool(feasible),
        "blockers": blockers,
        "recommended_next_action": recommended_next_action(blockers, forward_success_count),
    }
    write_json(output_dir / "stage20d_dashboard.json", dashboard)
    write_text(output_dir / "stage20d_report.md", stage_report(dashboard, expected_info, validation_rows, forward_rows))
    print(json.dumps(dashboard, indent=2))


def import_check(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:  # noqa: BLE001
        return False


def count_lines(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def recommended_next_action(blockers: List[str], forward_success_count: int) -> str:
    if forward_success_count > 0:
        return "Review GeoTransformer smoke metrics; if acceptable, design FAPMatcher integration against GeoTransformer correspondences and features."
    if "BLOCKED_GEOTRANSFORMER_EXTENSION" in blockers:
        return "Build/install GeoTransformer CPU extensions in the isolated environment, then rerun Stage 20D."
    if "BLOCKED_CPU_INFERENCE" in blockers:
        return "Patch or wrap CPU-incompatible GeoTransformer inference operations non-invasively, or run in a CUDA-capable environment."
    if "BLOCKED_COLLATE_FORMAT" in blockers:
        return "Fix the adapter to satisfy GeoTransformer stack-mode collate requirements."
    return "Inspect Stage 20D forward traceback and resolve the first runtime blocker before FAPMatcher integration."


def stage_report(
    dashboard: Dict[str, object],
    expected_info: Dict[str, object],
    validation_rows: List[Dict[str, object]],
    forward_rows: List[Dict[str, object]],
) -> str:
    valid = sum(1 for row in validation_rows if row.get("valid"))
    forward_success = sum(1 for row in forward_rows if row.get("forward_success"))
    lines = [
        "# Stage 20D GeoTransformer Pack Smoke",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- Expected minimum item keys: `{', '.join(expected_info['minimum_item_keys'])}`",
        f"- Packed pair count: `{valid}`",
        f"- Forward success count: `{forward_success}`",
        f"- Exact PIR available: `{str(dashboard['exact_pir_available']).lower()}`",
        f"- PIR_proxy used: `{str(dashboard['pir_proxy_used']).lower()}`",
        f"- FAPMatcher integration feasible: `{str(dashboard['fapmatcher_integration_feasible']).lower()}`",
        f"- Blockers: `{'; '.join(dashboard['blockers']) if dashboard['blockers'] else 'none'}`",
        "",
        "This stage only builds/runs a GeoTransformer baseline smoke path; it does not implement FAPMatcher integration.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
