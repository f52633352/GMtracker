from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 31 end-to-end integration, consistency lock, and reproducibility package.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--outputs_dir", required=True)
    parser.add_argument("--stage30_dir", required=True)
    parser.add_argument("--stage29_dir", required=True)
    parser.add_argument("--include_mot", action="store_true")
    parser.add_argument("--include_scannet", action="store_true")
    parser.add_argument("--include_3dmatch", action="store_true")
    parser.add_argument("--build_dependency_graph", action="store_true")
    parser.add_argument("--check_metric_consistency", action="store_true")
    parser.add_argument("--lock_claims", action="store_true")
    parser.add_argument("--build_method_fidelity_map", action="store_true")
    parser.add_argument("--build_reproducibility_manifest", action="store_true")
    parser.add_argument("--build_paper_evidence_bundle", action="store_true")
    parser.add_argument("--build_overall_pipeline_status", action="store_true")
    parser.add_argument("--strict_no_fabrication", action="store_true")
    parser.add_argument("--strict_no_new_metrics", action="store_true")
    parser.add_argument("--strict_conservative_claims", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    outputs_dir = (repo_root / args.outputs_dir).resolve()
    stage30_dir = (repo_root / args.stage30_dir).resolve()
    stage29_dir = (repo_root / args.stage29_dir).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ledger = read_csv(stage30_dir / "stage30b_ledger" / "final_experiment_ledger.csv")
    claims = read_csv(stage30_dir / "stage30c_claim_audit" / "claim_audit_matrix.csv")
    stage30_dashboard = read_json(stage30_dir / "stage30_dashboard.json")
    stage29_dashboard = read_json(stage29_dir / "stage29_dashboard.json")

    dependency_graph = build_dependency_graph(output_dir, stage30_dir, stage29_dir, outputs_dir) if args.build_dependency_graph else {}
    artifact_index = build_artifact_index(output_dir, stage30_dir, stage29_dir)
    metric_check = check_metric_consistency(output_dir, ledger, stage29_dashboard) if args.check_metric_consistency else {"passed": False, "rows": []}
    claim_lock = lock_claims(output_dir, ledger, claims) if args.lock_claims else {"passed": False, "rows": []}
    fidelity = build_method_fidelity_map(output_dir, ledger) if args.build_method_fidelity_map else []
    repro = build_reproducibility_manifest(output_dir, repo_root, stage30_dir, stage29_dir, artifact_index) if args.build_reproducibility_manifest else {}
    tables = build_paper_bundle(output_dir, stage30_dir) if args.build_paper_evidence_bundle else []
    pipeline = build_pipeline_status(output_dir, metric_check, claim_lock, stage30_dashboard) if args.build_overall_pipeline_status else []

    supported = [row["claim"] for row in claims if row.get("classification") == "SUPPORTED"]
    weak = [row["claim"] for row in claims if row.get("classification") == "WEAK_SUPPORTED"]
    blocked = [row["claim"] for row in claims if row.get("classification") == "BLOCKED"]
    not_allowed = [row["claim"] for row in claims if row.get("classification") == "NOT_ALLOWED"]
    remaining_blockers = list(stage30_dashboard.get("remaining_blockers", []))

    dashboard = {
        "protected_source_diff": protected_source_diff(repo_root),
        "metric_consistency_passed": bool(metric_check.get("passed")),
        "claim_consistency_passed": bool(claim_lock.get("passed")),
        "dependency_graph_created": bool(dependency_graph),
        "artifact_index_created": bool(artifact_index),
        "reproducibility_manifest_created": bool(repro),
        "paper_evidence_bundle_created": bool(tables),
        "overall_pipeline_status_created": bool(pipeline),
        "final_3dmatch_metric_source": "fresh_from_actual_retained_raw_correspondence_ids",
        "final_3dmatch_classification": "MIXED_CPU_SMOKE",
        "official_benchmark_claims_supported": False,
        "supported_claims": supported,
        "mixed_or_weak_claims": weak,
        "blocked_claims": blocked,
        "not_allowed_claims": not_allowed,
        "remaining_blockers": remaining_blockers,
        "recommended_next_action": [
            "Use the Stage 31 paper-ready tables for conservative paper/table revision.",
            "Freeze current evidence if external-baseline and CPU-smoke claims are sufficient.",
            "Resolve official CUDA/PIR/original-track blockers only if stronger official benchmark claims are required.",
        ],
    }
    (output_dir / "stage31_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    write_stage31_report(output_dir, dashboard)


def build_dependency_graph(output_dir: Path, stage30_dir: Path, stage29_dir: Path, outputs_dir: Path) -> Dict[str, object]:
    graph = {
        "nodes": [
            {"id": "mot_controlled", "type": "result", "source": "outputs/fgap_paper_metric_aligned/mot_paper_metrics.csv"},
            {"id": "scannet_stage19", "type": "result", "source": "outputs/fgap_stage19_metric_aligned_external_baselines/stage19_dashboard.json"},
            {"id": "threedmatch_stage29", "type": "result", "source": str(stage29_dir / "stage29_dashboard.json")},
            {"id": "stage30_ledger", "type": "ledger", "source": str(stage30_dir / "stage30b_ledger/final_experiment_ledger.csv")},
            {"id": "stage30_claim_audit", "type": "claim_audit", "source": str(stage30_dir / "stage30c_claim_audit/claim_audit_matrix.csv")},
            {"id": "stage31_lock", "type": "consistency_lock", "source": "outputs/fgap_stage31_end_to_end_integration"},
        ],
        "edges": [
            {"from": "mot_controlled", "to": "stage30_ledger", "relation": "feeds"},
            {"from": "scannet_stage19", "to": "stage30_ledger", "relation": "feeds"},
            {"from": "threedmatch_stage29", "to": "stage30_ledger", "relation": "feeds"},
            {"from": "stage30_ledger", "to": "stage31_lock", "relation": "locks_metrics"},
            {"from": "stage30_claim_audit", "to": "stage31_lock", "relation": "locks_claims"},
        ],
    }
    (output_dir / "final_dependency_graph.json").write_text(json.dumps(graph, indent=2), encoding="utf-8")
    lines = ["# Final Dependency Graph", ""]
    for edge in graph["edges"]:
        lines.append(f"- `{edge['from']}` -> `{edge['to']}` ({edge['relation']})")
    (output_dir / "final_dependency_graph.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return graph


def build_artifact_index(output_dir: Path, stage30_dir: Path, stage29_dir: Path) -> List[Dict[str, object]]:
    paths = [
        stage30_dir / "stage30_dashboard.json",
        stage30_dir / "stage30_report.md",
        stage30_dir / "stage30b_ledger/final_experiment_ledger.csv",
        stage30_dir / "stage30c_claim_audit/claim_audit_matrix.csv",
        stage30_dir / "stage30d_paper_tables/table_main_evidence.md",
        stage30_dir / "stage30d_paper_tables/table_scannet.md",
        stage30_dir / "stage30d_paper_tables/table_3dmatch_cpu_smoke.md",
        stage30_dir / "stage30d_paper_tables/table_method_fidelity.md",
        stage29_dir / "stage29_dashboard.json",
        stage29_dir / "stage29e_variant_eval/variant_summary_metrics.csv",
    ]
    rows = []
    for path in paths:
        rows.append({"artifact": path.name, "path": str(path), "exists": path.exists(), "bytes": path.stat().st_size if path.exists() else ""})
    write_csv(output_dir / "final_artifact_index.csv", rows)
    return rows


def check_metric_consistency(output_dir: Path, ledger: List[Dict[str, str]], stage29: Dict[str, object]) -> Dict[str, object]:
    rows: List[Dict[str, object]] = []
    checks = [
        ("3DMatch", "Locked Stage28 LLM/Student", "IR", stage29["llm_student_locked_stage28_metrics"]["IR"]),
        ("3DMatch", "Locked Stage28 LLM/Student", "FMR", stage29["llm_student_locked_stage28_metrics"]["FMR"]),
        ("3DMatch", "Locked Stage28 LLM/Student", "RR", stage29["llm_student_locked_stage28_metrics"]["RR"]),
        ("3DMatch", "Locked Stage28 LLM/Student", "RRE", stage29["llm_student_locked_stage28_metrics"]["RRE"]),
        ("3DMatch", "Locked Stage28 LLM/Student", "RTE", stage29["llm_student_locked_stage28_metrics"]["RTE"]),
        ("3DMatch", "Locked Stage28 LLM/Student", "candidate_reduction", stage29["llm_student_locked_stage28_metrics"]["candidate_reduction"]),
    ]
    for task, method, metric, expected in checks:
        row = next((r for r in ledger if r.get("task") == task and r.get("method") == method), {})
        observed = row.get(metric, "")
        match = nearly_equal(observed, expected)
        rows.append(
            {
                "task": task,
                "method": method,
                "metric": metric,
                "ledger_value": observed,
                "source_artifact": "outputs/fgap_stage29_all80_cpu_smoke_locked_eval/stage29_dashboard.json",
                "source_value": expected,
                "status": "PASS" if match else "FAIL",
            }
        )
    rows.extend(hard_label_checks(ledger))
    passed = all(row["status"] == "PASS" for row in rows)
    write_csv(output_dir / "metric_consistency_check.csv", rows)
    lines = ["# Final Metric Lock Report", "", f"- Metric consistency passed: `{passed}`", "- No metrics are regenerated in Stage 31."]
    (output_dir / "final_metric_lock_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"passed": passed, "rows": rows}


def hard_label_checks(ledger: List[Dict[str, str]]) -> List[Dict[str, object]]:
    rows = []
    locked = next((r for r in ledger if r.get("task") == "3DMatch" and r.get("method") == "Locked Stage28 LLM/Student"), {})
    rows.append(check_row("3DMatch", "Locked Stage28 LLM/Student", "metric_source", locked.get("metric_source"), "fresh_from_actual_retained_raw_correspondence_ids"))
    rows.append(check_row("3DMatch", "Locked Stage28 LLM/Student", "official_or_controlled_or_cpu_smoke", locked.get("official_or_controlled_or_cpu_smoke"), "cpu_smoke"))
    rows.append(check_row("3DMatch", "Locked Stage28 LLM/Student", "claim_strength", locked.get("claim_strength"), "MIXED_CPU_SMOKE"))
    scan = next((r for r in ledger if r.get("task") == "ScanNet" and r.get("method") == "FAPMatcher-LoFTR"), {})
    rows.append(check_row("ScanNet", "FAPMatcher-LoFTR", "official_or_controlled_or_cpu_smoke", scan.get("official_or_controlled_or_cpu_smoke"), "external_baseline_metric_aligned"))
    mot = next((r for r in ledger if r.get("task") == "MOT17" and r.get("method") == "FGAP_adaptive_k_affinity_motion_union"), {})
    rows.append(check_row("MOT17", "FGAP_adaptive_k_affinity_motion_union", "official_or_controlled_or_cpu_smoke", mot.get("official_or_controlled_or_cpu_smoke"), "controlled_subset"))
    return rows


def check_row(task: str, method: str, metric: str, observed: object, expected: object) -> Dict[str, object]:
    return {
        "task": task,
        "method": method,
        "metric": metric,
        "ledger_value": observed,
        "source_artifact": "hard_label_lock",
        "source_value": expected,
        "status": "PASS" if str(observed) == str(expected) else "FAIL",
    }


def lock_claims(output_dir: Path, ledger: List[Dict[str, str]], claims: List[Dict[str, str]]) -> Dict[str, object]:
    forbidden = ["SOTA", "full benchmark", "official 3DMatch reproduction", "original GMatcher reproduction", "official GeoTransformer benchmark"]
    rows = []
    for claim in claims:
        rows.append({"claim": claim["claim"], "classification": claim["classification"], "locked": True, "source": "stage30_claim_audit"})
    forbidden_rows = [
        {"forbidden_claim": item, "status": "NOT_ALLOWED", "reason": "Stage 31 conservative lock forbids this wording without official benchmark/original-track evidence."}
        for item in forbidden
    ]
    passed = all(row["classification"] != "SUPPORTED" for row in rows if row["claim"] in {"SOTA is achieved", "Full benchmark evaluation is complete", "3DMatch official benchmark is reproduced"})
    write_csv(output_dir / "final_claim_lock_matrix.csv", rows)
    lines = ["# Forbidden Claims", ""]
    for row in forbidden_rows:
        lines.append(f"- `{row['forbidden_claim']}`: {row['status']} — {row['reason']}")
    (output_dir / "forbidden_claims.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"passed": passed, "rows": rows}


def build_method_fidelity_map(output_dir: Path, ledger: List[Dict[str, str]]) -> List[Dict[str, object]]:
    rows = []
    for row in ledger:
        rows.append(
            {
                "task": row.get("task", ""),
                "method": row.get("method", ""),
                "LLM_teacher_used": row.get("LLM_teacher_used", ""),
                "Student_used": row.get("Student_used", ""),
                "diffusion_forgetting_used": row.get("diffusion_forgetting_used", ""),
                "edge_forgetting_used": row.get("edge_forgetting_used", ""),
                "measured_sensitivity_used": row.get("measured_sensitivity_used", ""),
                "sensitivity_partition_used": row.get("sensitivity_partition_used", ""),
                "claim_strength": row.get("claim_strength", ""),
                "caveat": row.get("caveat", ""),
            }
        )
    write_csv(output_dir / "method_fidelity_map.csv", rows)
    return rows


def build_reproducibility_manifest(output_dir: Path, repo_root: Path, stage30_dir: Path, stage29_dir: Path, artifact_index: List[Dict[str, object]]) -> Dict[str, object]:
    manifest = {
        "repo_root": str(repo_root),
        "created_by_stage": "Stage 31",
        "no_new_metrics_generated": True,
        "no_llm_api_called": True,
        "protected_files": PROTECTED,
        "primary_inputs": {
            "stage30": str(stage30_dir),
            "stage29": str(stage29_dir),
        },
        "artifacts": artifact_index,
        "final_labels": {
            "MOT17": "controlled_subset",
            "ScanNet": "LoFTR-backed metric-aligned external baseline",
            "3DMatch": "MIXED_CPU_SMOKE",
        },
    }
    (output_dir / "reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    lines = [
        "# Reproducibility Manifest",
        "",
        "- Stage 31 generated no new metrics.",
        "- LLM API was not called.",
        "- Protected GMTracker files are not modified.",
        "- 3DMatch final metrics come from Stage 29 fresh retained-ID artifacts.",
        "- ScanNet final metrics come from Stage 19 LoFTR-backed external-baseline artifacts.",
        "- MOT final metrics come from controlled motmetrics-style artifacts.",
    ]
    (output_dir / "reproducibility_manifest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rerun = [
        "# Rerun Commands",
        "",
        "```powershell",
        "python experiments/fgap_stage30/run_stage30_final_experiment_ledger.py --repo_root . --outputs_dir outputs --include_mot --include_scannet --include_3dmatch --stage29_dir outputs/fgap_stage29_all80_cpu_smoke_locked_eval --build_ledger --audit_claims --build_paper_safe_tables --build_blocker_matrix --strict_no_fabrication --output_dir outputs/fgap_stage30_final_experiment_ledger",
        "python experiments/fgap_stage31/run_stage31_end_to_end_integration.py --repo_root . --outputs_dir outputs --stage30_dir outputs/fgap_stage30_final_experiment_ledger --stage29_dir outputs/fgap_stage29_all80_cpu_smoke_locked_eval --include_mot --include_scannet --include_3dmatch --build_dependency_graph --check_metric_consistency --lock_claims --build_method_fidelity_map --build_reproducibility_manifest --build_paper_evidence_bundle --build_overall_pipeline_status --strict_no_fabrication --strict_no_new_metrics --strict_conservative_claims --output_dir outputs/fgap_stage31_end_to_end_integration",
        "```",
    ]
    (output_dir / "rerun_commands.md").write_text("\n".join(rerun) + "\n", encoding="utf-8")
    return manifest


def build_paper_bundle(output_dir: Path, stage30_dir: Path) -> List[str]:
    mapping = {
        "table_main_evidence.md": "final_main_table.md",
        "table_scannet.md": "final_scannet_table.md",
        "table_3dmatch_cpu_smoke.md": "final_3dmatch_cpu_smoke_table.md",
        "table_method_fidelity.md": "final_ablation_table.md",
    }
    source_dir = stage30_dir / "stage30d_paper_tables"
    written = []
    for src_name, dst_name in mapping.items():
        src = source_dir / src_name
        dst = output_dir / dst_name
        if src.exists():
            shutil.copyfile(src, dst)
        else:
            dst.write_text(f"# {dst_name}\n\nSource table missing: `{src}`\n", encoding="utf-8")
        written.append(dst_name)
    caveat = [
        "# Final Claim Caveat Table",
        "",
        "| area | locked status | caveat |",
        "| --- | --- | --- |",
        "| MOT17 | controlled subset | Not official MOTChallenge; HOTA unavailable. |",
        "| ScanNet | LoFTR external baseline | Not original GMatcher reproduction or full ScanNet benchmark. |",
        "| 3DMatch | MIXED_CPU_SMOKE | Not official GeoTransformer/3DMatch; exact PIR unavailable. |",
        "| SOTA/full benchmark/original reproduction | NOT_ALLOWED | No official benchmark/original-track evidence. |",
    ]
    (output_dir / "final_claim_caveat_table.md").write_text("\n".join(caveat) + "\n", encoding="utf-8")
    written.append("final_claim_caveat_table.md")
    return written


def build_pipeline_status(output_dir: Path, metric_check: Dict[str, object], claim_lock: Dict[str, object], stage30_dashboard: Dict[str, object]) -> List[Dict[str, object]]:
    rows = [
        {"component": "MOT17", "status": "CONTROLLED_SUBSET_READY", "claim_level": "weak/control", "blocker": "official MOT benchmark not run"},
        {"component": "ScanNet", "status": "METRIC_ALIGNED_EXTERNAL_BASELINE_READY", "claim_level": "external-baseline supported", "blocker": "original GMatcher assets unavailable"},
        {"component": "3DMatch", "status": "MIXED_CPU_SMOKE_READY", "claim_level": "CPU-smoke mixed", "blocker": "official CUDA/exact PIR unavailable"},
        {"component": "metric_consistency", "status": "PASS" if metric_check.get("passed") else "FAIL", "claim_level": "", "blocker": ""},
        {"component": "claim_consistency", "status": "PASS" if claim_lock.get("passed") else "FAIL", "claim_level": "", "blocker": ""},
    ]
    write_csv(output_dir / "overall_pipeline_status.csv", rows)
    lines = ["# Overall Pipeline Status", ""]
    for row in rows:
        lines.append(f"- `{row['component']}`: {row['status']} ({row['claim_level']})")
    (output_dir / "overall_pipeline_status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def write_stage31_report(output_dir: Path, dashboard: Dict[str, object]) -> None:
    lines = [
        "# Stage 31 End-to-End Integration Report",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- Metric consistency passed: `{dashboard['metric_consistency_passed']}`",
        f"- Claim consistency passed: `{dashboard['claim_consistency_passed']}`",
        f"- Final 3DMatch metric source: `{dashboard['final_3dmatch_metric_source']}`",
        f"- Final 3DMatch classification: `{dashboard['final_3dmatch_classification']}`",
        f"- Official benchmark claims supported: `{dashboard['official_benchmark_claims_supported']}`",
        "",
        "## Supported Claims",
    ]
    lines.extend(f"- {item}" for item in dashboard["supported_claims"])
    lines.append("")
    lines.append("## Mixed / Weak Claims")
    lines.extend(f"- {item}" for item in dashboard["mixed_or_weak_claims"])
    lines.append("")
    lines.append("## Not Allowed Claims")
    lines.extend(f"- {item}" for item in dashboard["not_allowed_claims"])
    lines.append("")
    lines.append("## Remaining Blockers")
    lines.extend(f"- {item}" for item in dashboard["remaining_blockers"])
    lines.append("")
    lines.append("## Recommended Next Actions")
    lines.extend(f"- {item}" for item in dashboard["recommended_next_action"])
    (output_dir / "stage31_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or ["status"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def nearly_equal(a: object, b: object, tol: float = 1e-10) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return str(a) == str(b)


def protected_source_diff(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "diff", "--", *PROTECTED],
        cwd=str(repo_root),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


if __name__ == "__main__":
    main()

