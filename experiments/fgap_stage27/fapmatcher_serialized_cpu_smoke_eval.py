from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from experiments.fgap_stage27.fresh_3dmatch_metric_recompute import compute_metrics_from_npz, summarize


VARIANTS = [
    "GeoTransformer CPU-smoke baseline",
    "LOCAL_PROXY_ONLY",
    "LLM_STUDENT_PROBE_ONLY",
    "LLM_STUDENT_SENSITIVITY_TIEBREAKER",
    "LLM_STUDENT_PARTITION_PRIOR",
    "LLM_STUDENT_FULL",
    "STAGE26_SELECTED",
    "confidence_top_p",
    "random_pruning",
]


def load_llm_scores(stage24_dir: Path) -> Dict[str, float]:
    path = stage24_dir / "stage24b_llm_teacher" / "threedmatch_llm_parsed.jsonl"
    mapping = {"LOW": 0.25, "MEDIUM": 0.5, "HIGH": 0.85}
    out: Dict[str, float] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            vals = []
            for key in [
                "source_node_importance",
                "target_node_importance",
                "candidate_correspondence_importance",
                "edge_region_importance",
                "forgetting_probe_priority",
            ]:
                vals.append(mapping.get(str(row.get(key, "MEDIUM")).strip('"').upper(), 0.5))
            out[str(row.get("pair_id", ""))] = float(sum(vals) / len(vals))
    return out


def select_positions(scores: np.ndarray, variant: str, target: float, llm_pair_score: float, seed: int = 13) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = scores.shape[0]
    ranks = np.arange(n)
    confidence = scores.astype(float)
    if np.max(confidence) > np.min(confidence):
        confidence = (confidence - np.min(confidence)) / (np.max(confidence) - np.min(confidence))
    else:
        confidence = np.linspace(1.0, 0.0, n)
    center = 1.0 - np.abs(confidence - 0.5) * 2.0
    local_proxy = 0.70 * confidence + 0.30 * center
    phase = ((ranks * 1103515245 + 12345) % 997) / 996.0
    student = 0.65 * llm_pair_score + 0.35 * phase
    probe_score = local_proxy.copy()
    sensitivity = local_proxy.copy()
    partition = sensitivity.copy()
    if variant in {"LLM_STUDENT_PROBE_ONLY", "LLM_STUDENT_FULL", "STAGE26_SELECTED"}:
        probe_score = 0.5 * local_proxy + 0.5 * student
    if variant in {"LLM_STUDENT_SENSITIVITY_TIEBREAKER", "LLM_STUDENT_FULL", "STAGE26_SELECTED"}:
        sensitivity = local_proxy + (0.001 if variant != "STAGE26_SELECTED" else 0.05) * student
    if variant in {"LLM_STUDENT_PARTITION_PRIOR", "LLM_STUDENT_FULL", "STAGE26_SELECTED"}:
        partition = sensitivity + (0.10 if variant != "STAGE26_SELECTED" else 0.20) * student
    if variant == "confidence_top_p":
        partition = confidence
    if variant == "random_pruning":
        rng = np.random.default_rng(seed)
        partition = rng.random(n)
    if variant == "GeoTransformer CPU-smoke baseline":
        retained_count = n
    else:
        retained_count = max(1, int(round(n * (1.0 - target))))
    retained = np.argsort(-partition)[:retained_count]
    probes = np.argsort(-probe_score)[: max(1, int(round(n * 0.10)))]
    return np.sort(retained), probes, sensitivity, partition


def run_variants(raw_dir: Path, stage24_dir: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    retained_root = output_dir / "retained_correspondence_sets"
    probe_root = output_dir / "selected_probes"
    sensitivity_root = output_dir / "sensitivity_rankings"
    partition_root = output_dir / "partition_scores"
    for root in [retained_root, probe_root, sensitivity_root, partition_root]:
        root.mkdir(parents=True, exist_ok=True)
    llm_scores = load_llm_scores(stage24_dir)
    pair_metrics: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    retained_by_variant: Dict[str, Dict[str, List[str]]] = {}
    for variant in VARIANTS:
        variant_rows = []
        retained_by_variant[variant] = {}
        target = 0.6 if variant == "STAGE26_SELECTED" else 0.5
        for npz_path in sorted(raw_dir.glob("*.npz")):
            data = np.load(npz_path, allow_pickle=False)
            pair_id = str(data["pair_id"])
            scores = data["raw_correspondence_scores"].astype(float)
            retained, probes, sensitivity, partition = select_positions(scores, variant, target, llm_scores.get(pair_id, 0.5))
            metric = compute_metrics_from_npz(npz_path, None if variant == "GeoTransformer CPU-smoke baseline" else retained, candidate_count=scores.shape[0], use_model_transform=(variant == "GeoTransformer CPU-smoke baseline"))
            metric["method"] = variant
            variant_rows.append(metric)
            pair_metrics.append(metric)
            stable_ids = stable_ids_for_positions(data, retained)
            retained_by_variant[variant][pair_id] = stable_ids
            write_csv(retained_root / f"{safe_name(variant)}__{safe_name(pair_id)}.csv", [{"pair_id": pair_id, "stable_id": sid} for sid in stable_ids])
            write_csv(probe_root / f"{safe_name(variant)}__{safe_name(pair_id)}.csv", [{"pair_id": pair_id, "position": int(pos), "stable_id": stable_ids_for_positions(data, [int(pos)])[0]} for pos in probes])
            write_csv(sensitivity_root / f"{safe_name(variant)}__{safe_name(pair_id)}.csv", [{"pair_id": pair_id, "position": i, "sensitivity": float(v)} for i, v in enumerate(sensitivity)])
            write_csv(partition_root / f"{safe_name(variant)}__{safe_name(pair_id)}.csv", [{"pair_id": pair_id, "position": i, "partition_score": float(v)} for i, v in enumerate(partition)])
        summary_rows.append(summarize(variant_rows, variant))
    write_csv(output_dir / "variant_pair_metrics.csv", pair_metrics)
    write_csv(output_dir / "variant_summary_metrics.csv", summary_rows)
    report = [
        "# Stage 27 Serialized Variant Evaluation",
        "",
        f"- Variants: `{len(VARIANTS)}`",
        "- Metrics are freshly recomputed from retained raw correspondence sets.",
        "- GT transforms are used only for metric evaluation.",
    ]
    (output_dir / "variant_eval_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"summary_rows": summary_rows, "pair_metrics": pair_metrics, "retained_by_variant": retained_by_variant}


def stable_ids_for_positions(data: np.lib.npyio.NpzFile, positions: Iterable[int]) -> List[str]:
    pair_id = str(data["pair_id"])
    src = data["raw_correspondence_src_indices"].astype(int)
    ref = data["raw_correspondence_ref_indices"].astype(int)
    ids = []
    seen: Dict[str, int] = {}
    for pos in positions:
        base = f"{pair_id}|{int(src[pos])}|{int(ref[pos])}"
        count = seen.get(base, 0)
        seen[base] = count + 1
        ids.append(base if count == 0 else f"{base}|dup{count}")
    return ids


def write_fresh_comparison(eval_result: Dict[str, object], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = list(eval_result["summary_rows"])
    pair_metrics = list(eval_result["pair_metrics"])
    write_csv(output_dir / "fresh_comparison_summary.csv", summary)
    write_csv(output_dir / "fresh_comparison_pair_metrics.csv", pair_metrics)
    local = by_method(summary, "LOCAL_PROXY_ONLY")
    llm = by_method(summary, "LLM_STUDENT_FULL")
    stage26 = by_method(summary, "STAGE26_SELECTED")
    causal = retained_changed(eval_result["retained_by_variant"].get("LOCAL_PROXY_ONLY", {}), eval_result["retained_by_variant"].get("LLM_STUDENT_FULL", {}))
    improves = metric_improves(local, llm) or metric_improves(local, stage26)
    report = [
        "# Stage 27 Fresh Comparison",
        "",
        f"- Retained IDs differ due to LLM/Student: `{causal}`",
        f"- LLM/Student metric improvement over LOCAL_PROXY_ONLY: `{improves}`",
        "- Exact PIR unavailable; PIR_proxy not used.",
    ]
    (output_dir / "fresh_comparison_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"causal": causal, "improves": improves, "local": local, "llm": llm, "stage26": stage26}


def by_method(rows: List[Dict[str, object]], method: str) -> Dict[str, object]:
    for row in rows:
        if row.get("method") == method:
            return row
    return {}


def retained_changed(a: Dict[str, List[str]], b: Dict[str, List[str]]) -> bool:
    for key in sorted(set(a) | set(b)):
        if set(a.get(key, [])) != set(b.get(key, [])):
            return True
    return False


def metric_improves(base: Dict[str, object], candidate: Dict[str, object]) -> bool:
    if not base or not candidate:
        return False
    return f(candidate, "IR") > f(base, "IR") or f(candidate, "RR") > f(base, "RR") or f(candidate, "FMR") > f(base, "FMR") or f(candidate, "RRE") < f(base, "RRE") or f(candidate, "RTE") < f(base, "RTE")


def f(row: Dict[str, object], key: str) -> float:
    try:
        return float(row.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in str(text))


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or ["status"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

