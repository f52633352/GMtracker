from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List

from geotransformer_cuda_gate import audit_cuda, classify_cuda_route, cuda_report
from threedmatch_llm_teacher_plan import (
    build_graph_summaries,
    build_prompts,
    estimate_cost,
    load_candidate_stats,
    plan_markdown,
    student_schema_markdown,
)
from threedmatch_pir_label_resolver import exact_pir_available, pir_proxy_definition, pir_status_markdown, search_pir_assets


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


def write_jsonl(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_csv(path: Path, rows: Iterable[Dict[str, object]], fieldnames: List[str] | None = None) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def protected_source_diff(repo_root: Path) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=repo_root, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def recommended_route(cuda_status: str, exact_pir: bool) -> str:
    if cuda_status == "OFFICIAL_CUDA_ROUTE_READY":
        return "Rerun GeoTransformer with official CUDA extension baseline before further FAPMatcher claims."
    if cuda_status == "OFFICIAL_CUDA_ROUTE_POSSIBLE_WITH_APPROVAL":
        return "Ask for approval to configure CUDA/toolchain and CUDA torch, then rerun official extension route."
    if not exact_pir:
        return "Proceed with CPU-smoke LLM/Student fidelity upgrade using clearly labeled PIR_proxy unless exact PIR labels are provided."
    return "Proceed with CPU-smoke LLM/Student fidelity upgrade while preserving exact/verified label status."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--geotransformer_root", required=True)
    parser.add_argument("--geotransformer_checkpoint", required=True)
    parser.add_argument("--stage20f_dir", required=True)
    parser.add_argument("--stage21_dir", required=True)
    parser.add_argument("--threedmatch_manifest", required=True)
    parser.add_argument("--threedmatch_data_root", required=True)
    parser.add_argument("--audit_cuda_gate", action="store_true")
    parser.add_argument("--resolve_pir_labels", action="store_true")
    parser.add_argument("--prepare_llm_student_plan", action="store_true")
    parser.add_argument("--prepare_next_experiment_plan", action="store_true")
    parser.add_argument("--skip_scannet", action="store_true")
    parser.add_argument("--skip_mot17", action="store_true")
    parser.add_argument("--strict_no_fallback", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    geotransformer_root = (repo_root / args.geotransformer_root).resolve()
    stage20f_dir = (repo_root / args.stage20f_dir).resolve()
    stage21_dir = (repo_root / args.stage21_dir).resolve()
    data_root = Path(args.threedmatch_data_root)
    manifest = Path(args.threedmatch_manifest)
    output_dir = ensure_dir((repo_root / args.output_dir).resolve())

    stage_a = ensure_dir(output_dir / "stage22a_cuda_gate")
    stage_b = ensure_dir(output_dir / "stage22b_pir_labels")
    stage_c = ensure_dir(output_dir / "stage22c_llm_student_plan")
    stage_d = ensure_dir(output_dir / "stage22d_next_experiment_plan")

    cuda_row: Dict[str, object] = {}
    cuda_status = "OFFICIAL_CUDA_ROUTE_NOT_AVAILABLE_CURRENT_MACHINE"
    if args.audit_cuda_gate:
        cuda_row = audit_cuda(geotransformer_root)
        cuda_status = classify_cuda_route(cuda_row)
        write_csv(stage_a / "cuda_feasibility_audit.csv", [cuda_row])
        write_text(stage_a / "cuda_gate_report.md", cuda_report(cuda_row, cuda_status))

    exact_pir = False
    if args.resolve_pir_labels:
        roots = [
            geotransformer_root,
            data_root,
            manifest.parent,
            stage20f_dir,
            stage21_dir,
            repo_root / "external" / "threedmatch_baselines" / "FCGF",
            repo_root / "experiments",
            repo_root / "outputs" / "fgap_stage6g_3dmatch_paper_metrics",
        ]
        hits = search_pir_assets(roots)
        exact_pir = exact_pir_available(hits)
        write_csv(stage_b / "pir_label_search.csv", hits)
        write_text(stage_b / "pir_label_status.md", pir_status_markdown(exact_pir))
        write_text(stage_b / "pir_proxy_definition.md", pir_proxy_definition())

    prompt_count = 0
    cost = {"estimated_llm_cases": 0, "estimated_tokens": 0, "estimated_llm_cost": 0.0}
    if args.prepare_llm_student_plan:
        stats = load_candidate_stats(stage21_dir)
        summaries = build_graph_summaries(stats)
        prompts = build_prompts(summaries)
        prompt_count = len(prompts)
        cost = estimate_cost(prompt_count)
        write_jsonl(stage_c / "threedmatch_graph_summaries.jsonl", summaries)
        write_jsonl(stage_c / "threedmatch_llm_prompts.jsonl", prompts)
        write_text(stage_c / "threedmatch_student_feature_schema.md", student_schema_markdown())
        write_text(stage_c / "threedmatch_llm_student_plan.md", plan_markdown(prompt_count, cost))

    route = recommended_route(cuda_status, exact_pir)
    if args.prepare_next_experiment_plan:
        write_text(
            stage_d / "cpu_smoke_fuller_fidelity_plan.md",
            "# CPU-Smoke Fuller-Fidelity Plan\n\n"
            "Use the same 5 packed pairs first. With explicit user approval, call the 3DMatch LLM Teacher on the prepared compact prompts, train a 3DMatch-specific Student, then rerun diffusion forgetting, edge forgetting, measured sensitivity, sensitivity partition, and metric adapter.\n",
        )
        write_text(
            stage_d / "official_cuda_plan.md",
            "# Official CUDA Plan\n\n"
            "Prepare a CUDA-capable environment with CUDA torch and `CUDA_HOME`/`nvcc`, build GeoTransformer via `python setup.py build develop`, rerun the packed-pair baseline, then compare baseline vs FAPMatcher on the same pairs.\n",
        )
        write_text(
            stage_d / "decision_tree.md",
            "# Decision Tree\n\n"
            "1. If official CUDA route is ready, rerun official GeoTransformer extension first.\n"
            "2. If CUDA route requires approval, ask before installing CUDA/toolchain or changing torch.\n"
            "3. If CUDA is unavailable, proceed only with CPU-smoke LLM/Student fidelity upgrade.\n"
            "4. If exact PIR labels remain unavailable, report PIR_proxy only and label it clearly.\n",
        )

    blockers = []
    if cuda_status != "OFFICIAL_CUDA_ROUTE_READY":
        blockers.append(cuda_status)
    if not exact_pir:
        blockers.append("EXACT_PIR_LABELS_NOT_CONFIRMED")
    if prompt_count > 0:
        blockers.append("LLM_APPROVAL_REQUIRED_BEFORE_API_CALL")

    dashboard = {
        "protected_source_diff": protected_source_diff(repo_root),
        "official_cuda_route_status": cuda_status,
        "cuda_approval_needed": cuda_status == "OFFICIAL_CUDA_ROUTE_POSSIBLE_WITH_APPROVAL",
        "exact_pir_available": exact_pir,
        "pir_proxy_only": not exact_pir,
        "llm_prompts_prepared": prompt_count > 0,
        "llm_approval_needed": prompt_count > 0,
        "estimated_llm_cases": cost["estimated_llm_cases"],
        "estimated_llm_cost": cost["estimated_llm_cost"],
        "recommended_route": route,
        "blockers": blockers,
    }
    write_json(output_dir / "stage22_dashboard.json", dashboard)
    write_text(
        output_dir / "stage22_report.md",
        "# Stage 22 3DMatch Next Gate\n\n"
        f"- CUDA route status: `{cuda_status}`\n"
        f"- Exact PIR available: `{str(exact_pir).lower()}`\n"
        f"- LLM prompts prepared: `{prompt_count}`\n"
        f"- Recommended route: {route}\n",
    )
    print(json.dumps(dashboard, indent=2))


if __name__ == "__main__":
    main()
