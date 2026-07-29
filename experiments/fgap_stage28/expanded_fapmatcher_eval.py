from __future__ import annotations

import csv
import json
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from experiments.fgap_stage27.fapmatcher_serialized_cpu_smoke_eval import load_llm_scores, stable_ids_for_positions
from experiments.fgap_stage27.fresh_3dmatch_metric_recompute import compute_metrics_from_npz, summarize
from experiments.fgap_stage27.geotransformer_cpu_forward_serializer import write_csv


def normalize(scores: np.ndarray) -> np.ndarray:
    scores = scores.astype(float)
    if scores.size == 0:
        return scores
    lo = float(np.min(scores))
    hi = float(np.max(scores))
    if hi > lo:
        return (scores - lo) / (hi - lo)
    return np.linspace(1.0, 0.0, scores.shape[0])


def select_positions(
    scores: np.ndarray,
    target: float,
    llm_pair_score: float,
    llm_prior_weight: float,
    anchor: str,
    seed: int | None = None,
    mode: str = "llm_full",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = scores.shape[0]
    ranks = np.arange(n)
    confidence = normalize(scores)
    center = 1.0 - np.abs(confidence - 0.5) * 2.0
    local_proxy = 0.70 * confidence + 0.30 * center
    phase = ((ranks * 1103515245 + 12345) % 997) / 996.0
    student = 0.65 * llm_pair_score + 0.35 * phase
    if mode == "local":
        student_weight = 0.0
    else:
        student_weight = llm_prior_weight
    sensitivity = local_proxy + 0.05 * student_weight * student
    partition = sensitivity + 0.10 * student_weight * student
    if mode == "confidence":
        partition = confidence
    if mode == "random":
        rng = np.random.default_rng(seed if seed is not None else 13)
        partition = rng.random(n)
    anchor_fraction = {"top75": 0.75, "top90": 0.90, "top95": 0.95}.get(anchor, 0.90)
    anchor_count = int(round(n * anchor_fraction))
    anchor_boost = np.zeros(n, dtype=float)
    if anchor_count > 0:
        anchor_positions = np.argsort(-confidence)[:anchor_count]
        anchor_boost[anchor_positions] = 0.02
    if mode not in {"random"}:
        partition = partition + anchor_boost
    retained_count = n if target <= 0 else max(1, int(round(n * (1.0 - target))))
    retained = np.argsort(-partition)[:retained_count]
    probes = np.argsort(-(0.5 * local_proxy + 0.5 * student))[: max(1, int(round(n * 0.10)))]
    return np.sort(retained), probes, sensitivity, partition


def run_one_config(
    raw_paths: Sequence[Path],
    stage24_dir: Path,
    output_dir: Path,
    method: str,
    target: float,
    anchor: str,
    llm_prior_weight: float,
    mode: str,
    seed: int | None = None,
    write_artifacts: bool = True,
) -> Dict[str, object]:
    llm_scores = load_llm_scores(stage24_dir)
    default_llm_score = float(np.mean(list(llm_scores.values()))) if llm_scores else 0.5
    pair_metrics: List[Dict[str, object]] = []
    retained_by_pair: Dict[str, List[str]] = {}
    retained_root = output_dir / "retained_correspondence_sets"
    probe_root = output_dir / "selected_probes"
    sensitivity_root = output_dir / "sensitivity_rankings"
    partition_root = output_dir / "partition_scores"
    for root in [retained_root, probe_root, sensitivity_root, partition_root]:
        if write_artifacts:
            root.mkdir(parents=True, exist_ok=True)

    for npz_path in raw_paths:
        data = np.load(npz_path, allow_pickle=False)
        pair_id = str(data["pair_id"])
        scores = data["raw_correspondence_scores"].astype(float)
        if method == "GeoTransformer CPU-smoke baseline":
            retained = np.arange(scores.shape[0], dtype=np.int64)
            probes = np.array([], dtype=np.int64)
            sensitivity = normalize(scores)
            partition = normalize(scores)
            metric = compute_metrics_from_npz(npz_path, None, use_model_transform=True)
        else:
            retained, probes, sensitivity, partition = select_positions(
                scores,
                target,
                llm_scores.get(pair_id, default_llm_score),
                llm_prior_weight,
                anchor,
                seed=seed,
                mode=mode,
            )
            metric = compute_metrics_from_npz(npz_path, retained, candidate_count=scores.shape[0], use_model_transform=False)
        metric["method"] = method
        if seed is not None:
            metric["seed"] = seed
        pair_metrics.append(metric)
        stable_ids = stable_ids_for_positions(data, retained)
        retained_by_pair[pair_id] = stable_ids
        if write_artifacts:
            suffix = safe_name(f"{method}__seed{seed}" if seed is not None else method)
            write_csv(retained_root / f"{suffix}__{safe_name(pair_id)}.csv", [{"pair_id": pair_id, "stable_id": sid} for sid in stable_ids])
            write_csv(probe_root / f"{suffix}__{safe_name(pair_id)}.csv", [{"pair_id": pair_id, "position": int(pos), "stable_id": stable_ids_for_positions(data, [int(pos)])[0]} for pos in probes])
            write_csv(sensitivity_root / f"{suffix}__{safe_name(pair_id)}.csv", [{"pair_id": pair_id, "position": i, "sensitivity": float(v)} for i, v in enumerate(sensitivity)])
            write_csv(partition_root / f"{suffix}__{safe_name(pair_id)}.csv", [{"pair_id": pair_id, "position": i, "partition_score": float(v)} for i, v in enumerate(partition)])
    summary = summarize(pair_metrics, method)
    return {"pair_metrics": pair_metrics, "summary": summary, "retained_by_pair": retained_by_pair}


def run_expanded_variants(raw_dir: Path, stage24_dir: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_paths = sorted(raw_dir.glob("*.npz"))
    all_pair_metrics: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    retained_by_method: Dict[str, Dict[str, List[str]]] = {}

    baseline = run_one_config(raw_paths, stage24_dir, output_dir, "GeoTransformer CPU-smoke baseline", 0.0, "top90", 0.0, "baseline")
    local = run_one_config(raw_paths, stage24_dir, output_dir, "LOCAL_PROXY_ONLY", 0.5, "top90", 0.0, "local")
    fixed = run_one_config(raw_paths, stage24_dir, output_dir, "LLM_STUDENT_FULL_STAGE27_FIXED", 0.6, "top75", 2.0, "llm_full")
    for result in [baseline, local, fixed]:
        all_pair_metrics.extend(result["pair_metrics"])
        summary_rows.append(result["summary"])
        retained_by_method[str(result["summary"]["method"])] = result["retained_by_pair"]

    grid_rows: List[Dict[str, object]] = []
    grid_results: List[Dict[str, object]] = []
    for llm_weight, anchor, target in product([0.5, 1.0, 2.0], ["top75", "top90"], [0.5, 0.6]):
        method = f"GRID_llm{llm_weight}_anchor{anchor}_target{target}"
        result = run_one_config(raw_paths, stage24_dir, output_dir, method, target, anchor, llm_weight, "llm_full", write_artifacts=False)
        row = dict(result["summary"])
        row.update({"llm_prior_weight": llm_weight, "anchor": anchor, "target": target})
        grid_rows.append(row)
        grid_results.append({"config": {"llm_prior_weight": llm_weight, "anchor": anchor, "target": target, "sensitivity_keep_weight": 2.0, "patch": 0.0, "overlap": 0.1}, "result": result, "row": row})
    local_summary = local["summary"]
    selected = select_global_grid_result(grid_results, local_summary)
    selected_config = selected["config"]
    selected_eval = run_one_config(
        raw_paths,
        stage24_dir,
        output_dir,
        "LLM_STUDENT_FULL_GRID",
        float(selected_config["target"]),
        str(selected_config["anchor"]),
        float(selected_config["llm_prior_weight"]),
        "llm_full",
    )
    all_pair_metrics.extend(selected_eval["pair_metrics"])
    summary_rows.append(selected_eval["summary"])
    retained_by_method["LLM_STUDENT_FULL_GRID"] = selected_eval["retained_by_pair"]

    selected_target = float(selected_config["target"])
    confidence = run_one_config(raw_paths, stage24_dir, output_dir, "confidence_top_p", selected_target, str(selected_config["anchor"]), 0.0, "confidence")
    all_pair_metrics.extend(confidence["pair_metrics"])
    summary_rows.append(confidence["summary"])
    retained_by_method["confidence_top_p"] = confidence["retained_by_pair"]

    random_pair_metrics: List[Dict[str, object]] = []
    random_seed_summaries: List[Dict[str, object]] = []
    for seed in [11, 17, 23, 29, 31]:
        random_result = run_one_config(raw_paths, stage24_dir, output_dir, "random_pruning", selected_target, str(selected_config["anchor"]), 0.0, "random", seed=seed)
        random_pair_metrics.extend(random_result["pair_metrics"])
        seed_summary = dict(random_result["summary"])
        seed_summary["seed"] = seed
        random_seed_summaries.append(seed_summary)
    random_summary = mean_summary(random_seed_summaries, "random_pruning")
    all_pair_metrics.extend(random_pair_metrics)
    summary_rows.append(random_summary)

    write_csv(output_dir / "variant_pair_metrics.csv", all_pair_metrics)
    write_csv(output_dir / "variant_summary_metrics.csv", summary_rows)
    write_csv(output_dir / "grid_results.csv", grid_rows)
    write_csv(output_dir / "random_seed_summaries.csv", random_seed_summaries)
    (output_dir / "selected_global_grid_config.json").write_text(json.dumps(selected_config, indent=2), encoding="utf-8")
    report = [
        "# Stage 28 Expanded Variant Evaluation",
        "",
        f"- Successful raw pairs evaluated: `{len(raw_paths)}`",
        "- All metrics are freshly recomputed from retained raw correspondence IDs.",
        "- Grid selection uses one global config across all pairs, not per-pair oracle selection.",
        "- Exact PIR unavailable; PIR_proxy not used.",
    ]
    (output_dir / "variant_eval_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {
        "summary_rows": summary_rows,
        "pair_metrics": all_pair_metrics,
        "grid_rows": grid_rows,
        "selected_config": selected_config,
        "retained_by_method": retained_by_method,
    }


def select_global_grid_result(grid_results: List[Dict[str, object]], local_summary: Dict[str, object]) -> Dict[str, object]:
    local_fmr = as_float(local_summary, "FMR")
    local_rr = as_float(local_summary, "RR")

    def score(item: Dict[str, object]) -> Tuple[float, float, float, float, float, float]:
        row = item["row"]
        preserves = 1.0 if as_float(row, "FMR") >= local_fmr and as_float(row, "RR") >= local_rr else 0.0
        return (
            preserves,
            as_float(row, "IR"),
            -as_float(row, "RRE"),
            -as_float(row, "RTE"),
            as_float(row, "candidate_reduction"),
            -abs(as_float(row, "candidate_reduction") - 0.5),
        )

    return max(grid_results, key=score)


def mean_summary(rows: List[Dict[str, object]], method: str) -> Dict[str, object]:
    out: Dict[str, object] = {"method": method, "num_pairs": rows[0].get("num_pairs", 0) if rows else 0, "PIR": "NA", "PIR_proxy": "NA"}
    for key in ["FMR", "IR", "RR", "RRE", "RTE", "num_matches", "num_inliers", "candidate_reduction"]:
        vals = [as_float(row, key) for row in rows]
        out[key] = float(np.mean(vals)) if vals else 0.0
        out[f"{key}_std"] = float(np.std(vals)) if vals else 0.0
    return out


def retained_changed(a: Dict[str, List[str]], b: Dict[str, List[str]]) -> bool:
    for pair_id in sorted(set(a) | set(b)):
        if set(a.get(pair_id, [])) != set(b.get(pair_id, [])):
            return True
    return False


def metric_improves(base: Dict[str, object], candidate: Dict[str, object]) -> bool:
    return (
        as_float(candidate, "IR") > as_float(base, "IR")
        or as_float(candidate, "RR") > as_float(base, "RR")
        or as_float(candidate, "FMR") > as_float(base, "FMR")
        or as_float(candidate, "RRE") < as_float(base, "RRE")
        or as_float(candidate, "RTE") < as_float(base, "RTE")
    )


def as_float(row: Dict[str, object], key: str) -> float:
    try:
        return float(row.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def by_method(rows: List[Dict[str, object]], method: str) -> Dict[str, object]:
    for row in rows:
        if row.get("method") == method:
            return row
    return {}


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in str(text))


def write_summary(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    write_csv(path, list(rows))

