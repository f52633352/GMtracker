from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage27.geotransformer_cpu_forward_serializer import write_csv
from experiments.fgap_stage28.expanded_fapmatcher_eval import (
    mean_summary,
    run_one_config,
)


LOCKED_STAGE28_CONFIG = {
    "llm_prior_weight": 0.5,
    "anchor": "top75",
    "target": 0.6,
    "sensitivity_keep_weight": 2.0,
    "patch": 0.0,
    "overlap": 0.1,
}

STAGE27_FIXED_CONFIG = {
    "llm_prior_weight": 2.0,
    "anchor": "top75",
    "target": 0.6,
    "sensitivity_keep_weight": 2.0,
    "patch": 0.0,
    "overlap": 0.1,
}


def run_locked_variants(raw_dir: Path, stage24_dir: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_paths = sorted(raw_dir.glob("*.npz"))
    all_pair_metrics: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    retained_by_method: Dict[str, Dict[str, List[str]]] = {}

    configs = [
        ("GeoTransformer CPU-smoke baseline", 0.0, "top90", 0.0, "baseline"),
        ("LOCAL_PROXY_ONLY", 0.5, "top90", 0.0, "local"),
        ("LLM_STUDENT_LOCKED_STAGE28", 0.6, "top75", 0.5, "llm_full"),
        ("LLM_STUDENT_STAGE27_FIXED_DIAGNOSTIC", 0.6, "top75", 2.0, "llm_full"),
        ("confidence_top_p", 0.6, "top75", 0.0, "confidence"),
    ]
    for method, target, anchor, llm_weight, mode in configs:
        result = run_one_config(raw_paths, stage24_dir, output_dir, method, target, anchor, llm_weight, mode)
        all_pair_metrics.extend(result["pair_metrics"])
        summary_rows.append(result["summary"])
        retained_by_method[method] = result["retained_by_pair"]

    random_pair_metrics: List[Dict[str, object]] = []
    random_seed_summaries: List[Dict[str, object]] = []
    for seed in [11, 17, 23, 29, 31]:
        result = run_one_config(raw_paths, stage24_dir, output_dir, "random_pruning", 0.6, "top75", 0.0, "random", seed=seed)
        random_pair_metrics.extend(result["pair_metrics"])
        seed_summary = dict(result["summary"])
        seed_summary["seed"] = seed
        random_seed_summaries.append(seed_summary)
    random_summary = mean_summary(random_seed_summaries, "random_pruning")
    all_pair_metrics.extend(random_pair_metrics)
    summary_rows.append(random_summary)

    write_csv(output_dir / "variant_pair_metrics.csv", all_pair_metrics)
    write_csv(output_dir / "variant_summary_metrics.csv", summary_rows)
    write_csv(output_dir / "random_seed_summaries.csv", random_seed_summaries)
    report = [
        "# Stage 29 Locked-Config Variant Evaluation",
        "",
        f"- Successful raw pairs evaluated: `{len(raw_paths)}`",
        "- Main LLM/Student config is locked from Stage 28.",
        "- No main grid tuning is performed on the 80-pair run.",
        "- All metrics are freshly recomputed from retained raw correspondence IDs.",
        "- Exact PIR unavailable; PIR_proxy not used.",
    ]
    (output_dir / "variant_eval_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {
        "summary_rows": summary_rows,
        "pair_metrics": all_pair_metrics,
        "locked_config": LOCKED_STAGE28_CONFIG,
        "stage27_fixed_config": STAGE27_FIXED_CONFIG,
        "retained_by_method": retained_by_method,
    }

