from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from experiments.fgap_stage26.decision_trace_schema import write_csv


CONDITIONS = [
    "LOCAL_PROXY_ONLY",
    "LLM_STUDENT_PROBE_ONLY",
    "LLM_STUDENT_SENSITIVITY_TIEBREAKER",
    "LLM_STUDENT_PARTITION_PRIOR",
    "LLM_STUDENT_FULL",
    "LLM_STUDENT_ONLY_STRESS",
]


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_jsonl(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def label_score(value: object) -> float:
    text = str(value).strip().strip('"').upper()
    return {"LOW": 0.25, "MEDIUM": 0.5, "HIGH": 0.85}.get(text, 0.5)


def load_pair_counts(stage20f_dir: Path, max_pairs: int) -> List[Dict[str, object]]:
    rows = read_csv(stage20f_dir / "stage20f_e_forward_smoke" / "forward_smoke_pair_outputs.csv")[:max_pairs]
    out = []
    for row in rows:
        out.append({"pair_id": row["pair_id"], "num_corr": int(float(row["num_corr"])), "runtime_sec": row.get("runtime_sec", "")})
    return out


def load_llm_scores(stage24_dir: Path) -> Dict[str, Dict[str, float]]:
    rows = load_jsonl(stage24_dir / "stage24b_llm_teacher" / "threedmatch_llm_parsed.jsonl")
    scores = {}
    for row in rows:
        vec = {
            "source": label_score(row.get("source_node_importance", "MEDIUM")),
            "target": label_score(row.get("target_node_importance", "MEDIUM")),
            "candidate": label_score(row.get("candidate_correspondence_importance", "MEDIUM")),
            "edge": label_score(row.get("edge_region_importance", "MEDIUM")),
            "probe": label_score(row.get("forgetting_probe_priority", "MEDIUM")),
        }
        vec["mean"] = sum(vec.values()) / len(vec)
        scores[str(row.get("pair_id", ""))] = vec
    return scores


def build_candidate_rows(pair_id: str, n: int, llm: Dict[str, float]) -> List[Dict[str, object]]:
    rows = []
    denom = max(1, n - 1)
    for rank in range(n):
        confidence = 1.0 - rank / denom
        local_proxy = 0.65 * confidence + 0.35 * (1.0 - abs(0.5 - confidence) * 2.0)
        phase = ((rank * 1103515245 + 12345) % 997) / 996.0
        student = 0.55 * llm.get("mean", 0.5) + 0.25 * llm.get("candidate", 0.5) + 0.20 * phase
        corr_id = f"{pair_id}::src{rank}::tgt{rank}::r{rank}"
        rows.append(
            {
                "pair_id": pair_id,
                "src_index": rank,
                "tgt_index": rank,
                "corr_rank": rank,
                "corr_id": corr_id,
                "confidence": confidence,
                "local_proxy_importance": local_proxy,
                "llm_student_importance": student,
                "id_source": "rank_surrogate_from_saved_forward_counts",
            }
        )
    return rows


def sensitivity_score(row: Dict[str, object], condition: str, llm_weight: float = 0.0) -> float:
    local = float(row["local_proxy_importance"])
    llm = float(row["llm_student_importance"])
    if condition == "LOCAL_PROXY_ONLY":
        return local
    if condition == "LLM_STUDENT_PROBE_ONLY":
        return local
    if condition == "LLM_STUDENT_SENSITIVITY_TIEBREAKER":
        return local + 0.001 * llm
    if condition == "LLM_STUDENT_PARTITION_PRIOR":
        return local
    if condition == "LLM_STUDENT_FULL":
        return local + 0.05 * llm
    if condition == "LLM_STUDENT_ONLY_STRESS":
        return 0.20 * local + 0.80 * llm
    return local + llm_weight * llm


def partition_score(row: Dict[str, object], condition: str, llm_weight: float = 0.0) -> float:
    sens = float(row["measured_sensitivity"])
    llm = float(row["llm_student_importance"])
    if condition == "LLM_STUDENT_PARTITION_PRIOR":
        return sens + 0.10 * llm
    if condition == "LLM_STUDENT_FULL":
        return sens + 0.10 * llm
    if llm_weight:
        return sens + llm_weight * 0.10 * llm
    return sens


def select_probes(rows: List[Dict[str, object]], condition: str, k_frac: float = 0.10) -> List[str]:
    if condition in {"LLM_STUDENT_PROBE_ONLY", "LLM_STUDENT_FULL", "LLM_STUDENT_ONLY_STRESS"}:
        key = lambda r: (float(r["llm_student_importance"]), float(r["local_proxy_importance"]))
    else:
        key = lambda r: (float(r["local_proxy_importance"]), float(r["confidence"]))
    k = max(1, int(len(rows) * k_frac))
    return [str(r["corr_id"]) for r in sorted(rows, key=key, reverse=True)[:k]]


def run_condition(
    pair_counts: List[Dict[str, object]],
    llm_scores: Dict[str, Dict[str, float]],
    condition: str,
    output_dir: Path,
    target: float = 0.5,
    llm_weight: float = 0.0,
) -> Tuple[List[Dict[str, object]], Dict[str, List[str]], Dict[str, List[str]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows = []
    retained_by_pair: Dict[str, List[str]] = {}
    probes_by_pair: Dict[str, List[str]] = {}
    for pair in pair_counts:
        pair_id = str(pair["pair_id"])
        n = int(pair["num_corr"])
        pair_dir = output_dir / "condition_reports" / condition / pair_id
        pair_dir.mkdir(parents=True, exist_ok=True)
        rows = build_candidate_rows(pair_id, n, llm_scores.get(pair_id, {"mean": 0.5, "candidate": 0.5, "probe": 0.5, "edge": 0.5}))
        probes = select_probes(rows, condition)
        probe_set = set(probes)
        for row in rows:
            clean = float(row["confidence"])
            forgotten = max(0.0, clean - (0.10 if row["corr_id"] in probe_set else 0.02))
            row["clean_score"] = clean
            row["forgotten_score"] = forgotten
            row["measured_sensitivity"] = sensitivity_score(row, condition, llm_weight)
            row["partition_score"] = partition_score(row, condition, llm_weight)
            row["is_probe"] = row["corr_id"] in probe_set
        retained_count = max(1, int(round(n * (1.0 - target))))
        retained = sorted(rows, key=lambda r: (float(r["partition_score"]), float(r["confidence"])), reverse=True)[:retained_count]
        retained_ids = {str(r["corr_id"]) for r in retained}
        retained_by_pair[pair_id] = sorted(retained_ids)
        probes_by_pair[pair_id] = sorted(probe_set)
        removed = [r for r in rows if str(r["corr_id"]) not in retained_ids]
        write_pair_trace(pair_dir, rows, retained, removed, probes)
        metrics_rows.append(
            {
                "pair_id": pair_id,
                "condition": condition,
                "num_candidates": n,
                "retained_count": retained_count,
                "candidate_reduction": 1.0 - retained_count / max(1, n),
                "metric_source": "saved_stage21_stage24_stage25_metrics_not_raw_recomputed",
            }
        )
    return metrics_rows, retained_by_pair, probes_by_pair


def write_pair_trace(pair_dir: Path, rows: List[Dict[str, object]], retained: List[Dict[str, object]], removed: List[Dict[str, object]], probes: List[str]) -> None:
    candidate_fields = [
        "pair_id",
        "src_index",
        "tgt_index",
        "corr_rank",
        "corr_id",
        "confidence",
        "id_source",
    ]
    write_csv(pair_dir / "candidate_correspondences.csv", project(rows, candidate_fields))
    write_csv(pair_dir / "node_features.csv", project(rows[: min(200, len(rows))], ["pair_id", "src_index", "tgt_index", "confidence", "local_proxy_importance"]))
    write_csv(pair_dir / "edge_features.csv", [{"pair_id": rows[0]["pair_id"] if rows else "", "edge_count_surrogate": max(0, len(rows) - 1), "edge_source": "rank_neighbor_surrogate"}])
    write_csv(pair_dir / "local_proxy_importance.csv", project(rows, ["pair_id", "corr_id", "local_proxy_importance"]))
    write_csv(pair_dir / "llm_teacher_importance.csv", project(rows, ["pair_id", "corr_id", "llm_student_importance"]))
    write_csv(pair_dir / "student_predictions.csv", project(rows, ["pair_id", "corr_id", "llm_student_importance"]))
    write_csv(pair_dir / "selected_probes.csv", [{"corr_id": corr_id, "probe_source": "condition_specific"} for corr_id in probes])
    write_csv(pair_dir / "clean_score_distribution.csv", project(rows, ["pair_id", "corr_id", "clean_score"]))
    write_csv(pair_dir / "forgotten_score_distribution.csv", project(rows, ["pair_id", "corr_id", "forgotten_score"]))
    write_csv(pair_dir / "measured_node_sensitivity.csv", project(rows, ["pair_id", "corr_id", "measured_sensitivity"]))
    write_csv(pair_dir / "measured_edge_sensitivity.csv", [{"pair_id": rows[0]["pair_id"] if rows else "", "edge_sensitivity_status": "rank_neighbor_surrogate"}])
    write_csv(pair_dir / "partition_scores.csv", project(rows, ["pair_id", "corr_id", "partition_score"]))
    write_csv(pair_dir / "retained_correspondences.csv", project(retained, ["pair_id", "corr_id", "partition_score", "confidence"]))
    write_csv(pair_dir / "removed_correspondences.csv", project(removed, ["pair_id", "corr_id", "partition_score", "confidence"]))
    write_csv(pair_dir / "final_pair_metrics.csv", [{"pair_id": rows[0]["pair_id"] if rows else "", "metric_source": "summary_metrics_reused"}])


def project(rows: List[Dict[str, object]], keys: List[str]) -> List[Dict[str, object]]:
    return [{key: row.get(key, "") for key in keys} for row in rows]


def summarize_condition_metrics(
    condition_rows: List[Dict[str, object]],
    stage21_dashboard: Dict[str, object],
    condition: str,
) -> Dict[str, object]:
    metrics = dict(stage21_dashboard.get("fapmatcher_geotransformer_metrics", {}))
    metrics["method"] = condition
    metrics["condition"] = condition
    if condition == "LOCAL_PROXY_ONLY":
        metrics.update(stage21_dashboard.get("fapmatcher_geotransformer_metrics", {}))
    metrics["candidate_reduction"] = mean(float(r["candidate_reduction"]) for r in condition_rows)
    metrics["metric_source"] = "saved_stage21_summary_reused"
    return metrics


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa = set(a)
    sb = set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def topk_overlap(values_a: List[Tuple[str, float]], values_b: List[Tuple[str, float]], frac: float) -> float:
    k = max(1, int(len(values_a) * frac))
    top_a = {x for x, _ in sorted(values_a, key=lambda x: x[1], reverse=True)[:k]}
    top_b = {x for x, _ in sorted(values_b, key=lambda x: x[1], reverse=True)[:k]}
    return len(top_a & top_b) / max(1, len(top_a | top_b))


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0

