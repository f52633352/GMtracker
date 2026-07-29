from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


LEDGER_COLUMNS = [
    "task",
    "dataset_or_split",
    "baseline",
    "method",
    "evaluation_status",
    "metric_source",
    "pair_or_frame_count",
    "official_or_controlled_or_cpu_smoke",
    "MOTA",
    "IDF1",
    "HOTA",
    "AUC@5",
    "AUC@10",
    "AUC@20",
    "P",
    "MS",
    "FMR",
    "IR",
    "RR",
    "RRE",
    "RTE",
    "candidate_reduction",
    "exact_PIR_status",
    "LLM_teacher_used",
    "Student_used",
    "diffusion_forgetting_used",
    "edge_forgetting_used",
    "measured_sensitivity_used",
    "sensitivity_partition_used",
    "claim_strength",
    "caveat",
]


def read_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[Dict[str, object]], fieldnames: List[str] | None = None) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or ["status"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def discover_outputs(outputs_dir: Path, output_dir: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for path in sorted(outputs_dir.rglob("*dashboard.json")):
        try:
            data = read_json(path)
        except Exception as exc:  # noqa: BLE001
            data = {"read_error": f"{type(exc).__name__}: {exc}"}
        stage = path.parent.name
        task = infer_task(stage, data)
        rows.append(
            {
                "stage_name": stage,
                "dashboard_path": str(path),
                "task": task,
                "protected_source_diff": data.get("protected_source_diff", ""),
                "metric_source": data.get("metric_source", ""),
                "candidate_reduction": first_present(
                    data,
                    [
                        "candidate_reduction",
                        "scannet_candidate_reduction_loftr_graph",
                        "fapmatcher_candidate_reduction",
                    ],
                ),
                "benchmark_status": infer_benchmark_status(stage, data),
                "method_fidelity_status": data.get("method_fidelity_status", data.get("claim_strength", "")),
                "blockers": ";".join(str(x) for x in data.get("blockers", [])) if isinstance(data.get("blockers", []), list) else data.get("blockers", ""),
            }
        )
    write_csv(output_dir / "discovered_outputs.csv", rows)
    report = [
        "# Stage 30 Discovery",
        "",
        f"- Dashboards discovered: `{len(rows)}`",
        "- Discovery scans existing outputs only; no experiments are run.",
    ]
    (output_dir / "discovery_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return rows


def build_ledger(repo_root: Path, output_dir: Path) -> List[Dict[str, object]]:
    outputs = repo_root / "outputs"
    stage19 = read_json(outputs / "fgap_stage19_metric_aligned_external_baselines" / "stage19_dashboard.json")
    stage29 = read_json(outputs / "fgap_stage29_all80_cpu_smoke_locked_eval" / "stage29_dashboard.json")
    mot_rows = read_csv(outputs / "fgap_paper_metric_aligned" / "mot_paper_metrics.csv")
    ledger: List[Dict[str, object]] = []

    for row in mot_rows:
        if row.get("sequence") == "OVERALL" and row.get("method") in {"baseline_full_gm_adapter", "FGAP_adaptive_k_affinity_motion_union"}:
            ledger.append(
                blank_row(
                    task="MOT17",
                    dataset_or_split="controlled internal subset, 4 sequences x 50 frames",
                    baseline="GMTracker controlled adapter",
                    method=row.get("method", ""),
                    evaluation_status="WEAK_SUPPORTED_CONTROLLED_SUBSET",
                    metric_source="controlled motmetrics-style output; not official MOTChallenge",
                    pair_or_frame_count=row.get("frames", ""),
                    official_or_controlled_or_cpu_smoke="controlled_subset",
                    MOTA=row.get("MOTA", ""),
                    IDF1=row.get("IDF1", ""),
                    HOTA=row.get("HOTA", ""),
                    candidate_reduction=row.get("candidate_reduction", ""),
                    claim_strength="WEAK_SUPPORTED",
                    caveat=row.get("metric_notes", ""),
                )
            )

    ledger.extend(
        [
            blank_row(
                task="ScanNet",
                dataset_or_split="held-out ScanNet-mini 6 pairs",
                baseline="LoFTR corrected external baseline",
                method="LoFTR corrected baseline",
                evaluation_status="METRIC_ALIGNED_EXTERNAL_BASELINE",
                metric_source="Stage 19 held-out same split",
                pair_or_frame_count=stage19.get("scannet_eval_pair_count", ""),
                official_or_controlled_or_cpu_smoke="external_baseline_metric_aligned",
                **{
                    "AUC@5": stage19.get("scannet_baseline_auc5", ""),
                    "AUC@10": stage19.get("scannet_baseline_auc10", ""),
                    "AUC@20": stage19.get("scannet_baseline_auc20", ""),
                    "P": stage19.get("scannet_baseline_P", ""),
                    "MS": stage19.get("scannet_baseline_MS", ""),
                },
                candidate_reduction=0.0,
                claim_strength="SUPPORTED_EXTERNAL_BASELINE",
                caveat="LoFTR-backed external baseline; not original GMatcher reproduction or full ScanNet benchmark.",
            ),
            blank_row(
                task="ScanNet",
                dataset_or_split="held-out ScanNet-mini 6 pairs",
                baseline="LoFTR corrected external baseline",
                method="FAPMatcher-LoFTR",
                evaluation_status="FAPMATCHER_EXTERNAL_BASELINE_INTEGRATION",
                metric_source="Stage 19 held-out same split",
                pair_or_frame_count=stage19.get("scannet_eval_pair_count", ""),
                official_or_controlled_or_cpu_smoke="external_baseline_metric_aligned",
                **{
                    "AUC@5": stage19.get("scannet_fapmatcher_auc5", ""),
                    "AUC@10": stage19.get("scannet_fapmatcher_auc10", ""),
                    "AUC@20": stage19.get("scannet_fapmatcher_auc20", ""),
                    "P": stage19.get("scannet_fapmatcher_P", ""),
                    "MS": stage19.get("scannet_fapmatcher_MS", ""),
                },
                candidate_reduction=stage19.get("scannet_candidate_reduction_loftr_graph", ""),
                LLM_teacher_used="adapter/no new API in Stage 19",
                Student_used=True,
                diffusion_forgetting_used=True,
                edge_forgetting_used=True,
                measured_sensitivity_used=True,
                sensitivity_partition_used=True,
                claim_strength="SUPPORTED_EXTERNAL_BASELINE",
                caveat="Metric-aligned LoFTR external-baseline integration only.",
            ),
        ]
    )

    for key, label in [
        ("baseline_metrics", "GeoTransformer CPU-smoke baseline"),
        ("local_proxy_metrics", "LOCAL_PROXY_ONLY"),
        ("llm_student_locked_stage28_metrics", "Locked Stage28 LLM/Student"),
        ("stage27_fixed_llm_student_metrics", "Stage27 fixed LLM/Student diagnostic"),
        ("confidence_top_p_metrics", "confidence top-p"),
        ("random_pruning_metrics", "random pruning"),
    ]:
        metrics = stage29.get(key, {})
        if not isinstance(metrics, dict):
            metrics = {}
        ledger.append(
            blank_row(
                task="3DMatch",
                dataset_or_split="all recovered local pairs, 80 pairs",
                baseline="GeoTransformer CPU-smoke adapter",
                method=label,
                evaluation_status="CPU_SMOKE_LOCAL_RECOVERED_PAIRS",
                metric_source=stage29.get("metric_source", ""),
                pair_or_frame_count=metrics.get("num_pairs", stage29.get("successful_pair_count", "")),
                official_or_controlled_or_cpu_smoke="cpu_smoke",
                FMR=metrics.get("FMR", ""),
                IR=metrics.get("IR", ""),
                RR=metrics.get("RR", ""),
                RRE=metrics.get("RRE", ""),
                RTE=metrics.get("RTE", ""),
                candidate_reduction=metrics.get("candidate_reduction", ""),
                exact_PIR_status="unavailable",
                LLM_teacher_used=label in {"Locked Stage28 LLM/Student", "Stage27 fixed LLM/Student diagnostic"},
                Student_used=label in {"Locked Stage28 LLM/Student", "Stage27 fixed LLM/Student diagnostic"},
                diffusion_forgetting_used=label not in {"GeoTransformer CPU-smoke baseline", "confidence top-p", "random pruning"},
                edge_forgetting_used=label not in {"GeoTransformer CPU-smoke baseline", "confidence top-p", "random pruning"},
                measured_sensitivity_used=label not in {"GeoTransformer CPU-smoke baseline", "confidence top-p", "random pruning"},
                sensitivity_partition_used=label not in {"GeoTransformer CPU-smoke baseline", "confidence top-p", "random pruning"},
                claim_strength="MIXED_CPU_SMOKE" if label == "Locked Stage28 LLM/Student" else "CPU_SMOKE_REFERENCE",
                caveat="CPU-smoke adapter only; not official GeoTransformer or full 3DMatch benchmark.",
            )
        )

    write_csv(output_dir / "final_experiment_ledger.csv", ledger, LEDGER_COLUMNS)
    (output_dir / "final_experiment_ledger.md").write_text(markdown_table(ledger, LEDGER_COLUMNS), encoding="utf-8")
    return ledger


def blank_row(**kwargs: object) -> Dict[str, object]:
    row = {key: "" for key in LEDGER_COLUMNS}
    row.update(kwargs)
    return row


def markdown_table(rows: List[Dict[str, object]], columns: List[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, "")).replace("\n", " ") for col in columns) + " |")
    return "\n".join(lines) + "\n"


def first_present(data: Dict[str, object], keys: List[str]) -> object:
    for key in keys:
        if key in data:
            return data[key]
    return ""


def infer_task(stage: str, data: Dict[str, object]) -> str:
    text = json.dumps(data).lower() + " " + stage.lower()
    if "mot" in text:
        return "MOT17"
    if "scannet" in text or "loftr" in text:
        return "ScanNet"
    if "3dmatch" in text or "geotransformer" in text:
        return "3DMatch"
    return "unknown"


def infer_benchmark_status(stage: str, data: Dict[str, object]) -> str:
    text = json.dumps(data).lower() + " " + stage.lower()
    if "cpu-smoke" in text or "cpu_smoke" in text:
        return "CPU_SMOKE"
    if "controlled" in text:
        return "CONTROLLED_SUBSET"
    if "external_baseline" in text or "loftr" in text:
        return "METRIC_ALIGNED_EXTERNAL_BASELINE"
    return ""

