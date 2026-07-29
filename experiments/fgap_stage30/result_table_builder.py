from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage30.final_experiment_ledger import read_json, write_csv


def build_tables(repo_root: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = repo_root / "outputs"
    stage19 = read_json(outputs / "fgap_stage19_metric_aligned_external_baselines" / "stage19_dashboard.json")
    stage29 = read_json(outputs / "fgap_stage29_all80_cpu_smoke_locked_eval" / "stage29_dashboard.json")
    mot_rows = read_csv_simple(outputs / "fgap_paper_metric_aligned" / "mot_paper_metrics.csv")

    main_rows = [
        ["MOT17", "GMTracker controlled adapter", "FGAP adaptive motion union", "controlled internal subset", "MOTA 0.7333 / IDF1 0.7786", "0.3301", "controlled only; HOTA unavailable"],
        ["ScanNet", "LoFTR corrected", "FAPMatcher-LoFTR", "held-out ScanNet-mini 6 pairs", f"AUC@20 {fmt(stage19.get('scannet_fapmatcher_auc20'))}, P {fmt(stage19.get('scannet_fapmatcher_P'))}", fmt(stage19.get("scannet_candidate_reduction_loftr_graph")), "external baseline; not original GMatcher"],
        ["3DMatch", "GeoTransformer CPU-smoke", "Locked Stage28 LLM/Student", "80 local recovered pairs", f"FMR {fmt(stage29['llm_student_locked_stage28_metrics']['FMR'])}, IR {fmt(stage29['llm_student_locked_stage28_metrics']['IR'])}, RR {fmt(stage29['llm_student_locked_stage28_metrics']['RR'])}", fmt(stage29.get("candidate_reduction")), "CPU-smoke only; mixed metrics"],
    ]
    write_md(output_dir / "table_main_evidence.md", ["task", "baseline", "method", "split", "core metrics", "candidate reduction", "status/caveat"], main_rows, "Main Evidence Summary")

    scannet_rows = [
        ["LoFTR corrected", fmt(stage19.get("scannet_baseline_auc5")), fmt(stage19.get("scannet_baseline_auc10")), fmt(stage19.get("scannet_baseline_auc20")), fmt(stage19.get("scannet_baseline_P")), fmt(stage19.get("scannet_baseline_MS")), "0.0000"],
        ["FAPMatcher-LoFTR", fmt(stage19.get("scannet_fapmatcher_auc5")), fmt(stage19.get("scannet_fapmatcher_auc10")), fmt(stage19.get("scannet_fapmatcher_auc20")), fmt(stage19.get("scannet_fapmatcher_P")), fmt(stage19.get("scannet_fapmatcher_MS")), fmt(stage19.get("scannet_candidate_reduction_loftr_graph"))],
    ]
    write_md(output_dir / "table_scannet.md", ["method", "AUC@5", "AUC@10", "AUC@20", "P", "MS", "Cand.Red."], scannet_rows, "ScanNet LoFTR External-Baseline Table")

    threed_rows = []
    for key, label in [
        ("baseline_metrics", "GeoTransformer CPU-smoke baseline"),
        ("local_proxy_metrics", "LOCAL_PROXY_ONLY"),
        ("llm_student_locked_stage28_metrics", "Locked Stage28 LLM/Student"),
        ("stage27_fixed_llm_student_metrics", "Stage27 fixed diagnostic"),
        ("confidence_top_p_metrics", "Confidence top-p"),
        ("random_pruning_metrics", "Random pruning"),
    ]:
        metrics = stage29[key]
        threed_rows.append([label, fmt(metrics.get("FMR")), fmt(metrics.get("IR")), fmt(metrics.get("RR")), fmt(metrics.get("RRE")), fmt(metrics.get("RTE")), fmt(metrics.get("candidate_reduction"))])
    write_md(output_dir / "table_3dmatch_cpu_smoke.md", ["method", "FMR", "IR", "RR", "RRE", "RTE", "Cand.Red."], threed_rows, "3DMatch CPU-Smoke Table")

    fidelity_rows = [
        ["ScanNet FAPMatcher-LoFTR", "adapter/no new API", "yes", "yes", "yes", "yes", "yes", "supported external-baseline"],
        ["3DMatch locked LLM/Student CPU-smoke", "yes, Stage24 reused", "yes", "yes", "yes", "yes", "yes", "mixed CPU-smoke"],
        ["MOT controlled FGAP", "not active in final result", "not active", "partial", "partial", "controlled", "controlled", "weak controlled-subset"],
    ]
    write_md(output_dir / "table_method_fidelity.md", ["method", "LLM Teacher", "Student", "diffusion", "edge forgetting", "measured sensitivity", "partition", "claim status"], fidelity_rows, "Method Fidelity / Ablation Table")
    return {"paper_safe_tables_created": True}


def read_csv_simple(path: Path) -> List[Dict[str, str]]:
    import csv

    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_md(path: Path, headers: List[str], rows: List[List[str]], title: str) -> None:
    lines = [f"# {title}", "", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def fmt(value: object) -> str:
    if value in {"", None}:
        return ""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)

