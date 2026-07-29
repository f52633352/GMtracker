from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_IMPORT_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_IMPORT_ROOT))

from experiments.fgap_stage24.fapmatcher_geotransformer_llm_cpu_smoke import (  # noqa: E402
    run_eval_or_skip,
    write_comparison,
    write_fidelity,
)
from experiments.fgap_stage24.threedmatch_llm_teacher import (  # noqa: E402
    call_openai_teacher,
    load_prompts,
    validate_prompts,
    write_prompt_validation,
)
from experiments.fgap_stage24.threedmatch_student_importance import train_student_or_skip  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 24 3DMatch CPU-smoke LLM/Student fidelity upgrade.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--stage20f_dir", required=True)
    parser.add_argument("--stage21_dir", required=True)
    parser.add_argument("--stage22_dir", required=True)
    parser.add_argument("--packed_data_dir", required=True)
    parser.add_argument("--geotransformer_checkpoint", required=True)
    parser.add_argument("--threedmatch_manifest", required=True)
    parser.add_argument("--threedmatch_data_root", required=True)
    parser.add_argument("--api_key_file", default="api")
    parser.add_argument("--validate_prompts", action="store_true")
    parser.add_argument("--run_llm_teacher", action="store_true")
    parser.add_argument("--train_student", action="store_true")
    parser.add_argument("--run_fapmatcher_eval", action="store_true")
    parser.add_argument("--compare_stage21", action="store_true")
    parser.add_argument("--classify_method_fidelity", action="store_true")
    parser.add_argument("--max_llm_cases", type=int, default=5)
    parser.add_argument("--max_usd", type=float, default=0.10)
    parser.add_argument("--skip_cuda", action="store_true")
    parser.add_argument("--skip_scannet", action="store_true")
    parser.add_argument("--skip_mot17", action="store_true")
    parser.add_argument("--strict_no_fallback", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    stage21_dir = (repo_root / args.stage21_dir).resolve()
    stage22_dir = (repo_root / args.stage22_dir).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    api_status = load_api_key_for_current_process(repo_root, args.api_key_file)

    prompts = load_prompts(stage22_dir, args.max_llm_cases)
    validation_rows, validation_passed = validate_prompts(prompts)
    if args.validate_prompts:
        write_prompt_validation(validation_rows, validation_passed, output_dir / "stage24a_prompt_validation")

    blockers: List[str] = []
    if not validation_passed:
        blockers.append("BLOCKED_PROMPT_LEAKAGE")

    teacher = {"llm_teacher_used": False, "parse_success_rate": 0.0, "llm_cost": 0.0, "parsed_labels": [], "blockers": []}
    if args.run_llm_teacher and validation_passed:
        teacher = call_openai_teacher(prompts, output_dir / "stage24b_llm_teacher", args.max_usd)
        blockers.extend(teacher.get("blockers", []))
    elif args.run_llm_teacher:
        blockers.append("LLM_TEACHER_SKIPPED_PROMPT_LEAKAGE")

    student = {"student_trained": False, "blockers": ["STUDENT_NOT_RUN"]}
    if args.train_student:
        student = train_student_or_skip(teacher.get("parsed_labels", []), output_dir / "stage24c_student")
        blockers.extend(student.get("blockers", []))

    eval_result: Dict[str, object] = {}
    if args.run_fapmatcher_eval:
        eval_result = run_eval_or_skip(
            bool(student.get("student_trained")),
            bool(teacher.get("llm_teacher_used")),
            stage21_dir,
            output_dir / "stage24d_fapmatcher_eval",
        )
        blockers.extend(eval_result.get("blockers", []))

    if args.compare_stage21:
        write_comparison(eval_result, output_dir / "stage24e_comparison")

    fidelity_status = "NOT_CLASSIFIED"
    if args.classify_method_fidelity:
        fidelity_status = write_fidelity(
            output_dir / "stage24f_method_fidelity",
            bool(teacher.get("llm_teacher_used")),
            bool(student.get("student_trained")),
            eval_result,
        )

    protected = protected_diff_status(repo_root)
    stage21_metrics = eval_result.get("stage21_fapmatcher", {})
    stage24_metrics = eval_result.get("stage24_metrics", {})
    candidate_reduction = float(stage24_metrics.get("candidate_reduction", 0.0)) if stage24_metrics else 0.0
    dashboard = {
        "protected_source_diff": protected,
        "extension_mode": "CPU_SMOKE_ADAPTER",
        "benchmark_status": "CPU_SMOKE_METHOD_FIDELITY_EXPERIMENT_NOT_OFFICIAL",
        "api_key_file_found": api_status["key_file_found"],
        "api_key_loaded": api_status["key_loaded"],
        "api_key_masked": api_status["masked_key"],
        "api_key_length": api_status["key_length"],
        "api_gitignored": api_status["api_gitignored"],
        "api_key_source": api_status["key_source"],
        "pair_count": len(prompts),
        "llm_teacher_used": bool(teacher.get("llm_teacher_used")),
        "llm_parse_success_rate": teacher.get("parse_success_rate", 0.0),
        "llm_cost": teacher.get("llm_cost", 0.0),
        "leakage_check_passed": validation_passed,
        "student_trained": bool(student.get("student_trained")),
        "diffusion_forgetting_used": bool(eval_result.get("diffusion_forgetting_used", False)),
        "edge_forgetting_used": bool(eval_result.get("edge_forgetting_used", False)),
        "measured_sensitivity_used": bool(eval_result.get("measured_sensitivity_used", False)),
        "sensitivity_partition_used": bool(eval_result.get("sensitivity_partition_used", False)),
        "baseline_metrics": eval_result.get("baseline", {}),
        "stage21_fapmatcher_metrics": stage21_metrics,
        "stage24_fapmatcher_metrics": stage24_metrics,
        "confidence_top_p_metrics": eval_result.get("confidence_top_p", {}),
        "random_pruning_metrics": eval_result.get("random_pruning", {}),
        "candidate_reduction": candidate_reduction,
        "exact_pir_available": False,
        "pir_proxy_used": False,
        "method_fidelity_status": fidelity_status,
        "can_claim_cpu_smoke_llm_student_fidelity": bool(teacher.get("llm_teacher_used") and student.get("student_trained") and eval_result.get("measured_sensitivity_used")),
        "can_claim_candidate_reduction": candidate_reduction > 0,
        "can_claim_improvement_over_stage21": can_claim_improvement(stage21_metrics, stage24_metrics),
        "blockers": sorted(set(str(b) for b in blockers if b)),
        "recommended_next_action": recommend_next_action(blockers),
    }
    (output_dir / "stage24_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    write_report(output_dir, dashboard)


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


def load_api_key_for_current_process(repo_root: Path, api_key_file: str) -> Dict[str, object]:
    api_gitignored = ensure_api_ignored(repo_root)
    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    found_path, extra_gitignore_root = find_api_key_file(repo_root, api_key_file)
    if extra_gitignore_root is not None:
        api_gitignored = ensure_api_ignored(extra_gitignore_root) and api_gitignored
    if env_key:
        return {
            "key_file_found": found_path is not None,
            "key_loaded": True,
            "key_source": "environment",
            "masked_key": mask_key(env_key),
            "key_length": len(env_key),
            "api_gitignored": api_gitignored,
        }

    if found_path is None or not found_path.exists() or not found_path.is_file():
        return {
            "key_file_found": False,
            "key_loaded": False,
            "key_source": "none",
            "masked_key": "",
            "key_length": 0,
            "api_gitignored": api_gitignored,
        }
    raw = found_path.read_text(encoding="utf-8", errors="ignore").strip()
    key = parse_api_key(raw)
    if not key:
        return {
            "key_file_found": True,
            "key_loaded": False,
            "key_source": "file_empty",
            "masked_key": "",
            "key_length": 0,
            "api_gitignored": api_gitignored,
        }
    os.environ["OPENAI_API_KEY"] = key
    return {
        "key_file_found": True,
        "key_loaded": True,
        "key_source": "api_key_file",
        "masked_key": mask_key(key),
        "key_length": len(key),
        "api_gitignored": api_gitignored,
    }


def find_api_key_file(repo_root: Path, api_key_file: str) -> Tuple[Optional[Path], Optional[Path]]:
    configured = Path(api_key_file)
    candidates: List[Path] = []
    if configured.is_absolute():
        candidates.append(configured)
    else:
        candidates.append(repo_root / configured)
        candidates.append(repo_root.parent / configured)
    for candidate in candidates:
        if candidate.exists():
            extra_gitignore_root = candidate.parent if candidate.parent != repo_root else None
            return candidate, extra_gitignore_root
    return None, None


def parse_api_key(raw: str) -> str:
    if not raw:
        return ""
    first_line = raw.splitlines()[0].strip()
    if "=" in first_line:
        name, value = first_line.split("=", 1)
        if name.strip() == "OPENAI_API_KEY":
            first_line = value.strip()
    return first_line.strip().strip('"').strip("'")


def mask_key(key: str) -> str:
    if not key:
        return ""
    return f"{key[:3]}...{key[-4:] if len(key) >= 4 else ''}"


def ensure_api_ignored(root: Path) -> bool:
    gitignore = root / ".gitignore"
    if gitignore.exists():
        lines = gitignore.read_text(encoding="utf-8", errors="ignore").splitlines()
    else:
        lines = []
    if "api" not in [line.strip() for line in lines]:
        prefix = "\n" if lines else ""
        with gitignore.open("a", encoding="utf-8") as f:
            f.write(prefix + "api\n")
    updated = gitignore.read_text(encoding="utf-8", errors="ignore").splitlines()
    return "api" in [line.strip() for line in updated]


def can_claim_improvement(stage21: Dict[str, object], stage24: Dict[str, object]) -> bool:
    if not stage21 or not stage24:
        return False
    return (
        float(stage24.get("IR", 0.0)) > float(stage21.get("IR", 0.0))
        or float(stage24.get("RR", 0.0)) > float(stage21.get("RR", 0.0))
        or float(stage24.get("FMR", 0.0)) > float(stage21.get("FMR", 0.0))
        or float(stage24.get("RRE", 999.0)) < float(stage21.get("RRE", 999.0))
        or float(stage24.get("RTE", 999.0)) < float(stage21.get("RTE", 999.0))
    )


def recommend_next_action(blockers: List[str]) -> str:
    if "API_BLOCKED" in blockers:
        return "Provide an LLM API key/model in the environment, then rerun Stage 24; do not use proxy labels."
    if blockers:
        return "Resolve the listed blockers before claiming LLM/Student fidelity."
    return "Review Stage 24 metrics; if favorable, keep claims limited to CPU-smoke method fidelity."


def write_report(output_dir: Path, dashboard: Dict[str, object]) -> None:
    report = [
        "# Stage 24 3DMatch CPU-Smoke LLM/Student Fidelity Upgrade",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- Benchmark status: `{dashboard['benchmark_status']}`",
        f"- API key file found: `{dashboard['api_key_file_found']}`",
        f"- API key loaded: `{dashboard['api_key_loaded']}`",
        f"- API key masked: `{dashboard['api_key_masked']}`",
        f"- API key length: `{dashboard['api_key_length']}`",
        f"- api ignored by git: `{dashboard['api_gitignored']}`",
        f"- Pair count: `{dashboard['pair_count']}`",
        f"- Prompt leakage check passed: `{dashboard['leakage_check_passed']}`",
        f"- LLM teacher used: `{dashboard['llm_teacher_used']}`",
        f"- LLM parse success rate: `{dashboard['llm_parse_success_rate']}`",
        f"- LLM cost: `{dashboard['llm_cost']}`",
        f"- Student trained: `{dashboard['student_trained']}`",
        f"- Method fidelity status: `{dashboard['method_fidelity_status']}`",
        f"- Candidate reduction: `{dashboard['candidate_reduction']}`",
        f"- Exact PIR available: `{dashboard['exact_pir_available']}`",
        f"- PIR_proxy used: `{dashboard['pir_proxy_used']}`",
        f"- Blockers: `{', '.join(dashboard['blockers']) or 'none'}`",
        "",
        f"Recommended next action: {dashboard['recommended_next_action']}",
    ]
    (output_dir / "stage24_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
