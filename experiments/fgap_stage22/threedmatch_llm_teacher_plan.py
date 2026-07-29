from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List


def load_candidate_stats(stage21_dir: Path) -> List[Dict[str, object]]:
    path = stage21_dir / "stage21a_candidate_graph" / "geotransformer_candidate_graph_stats.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_graph_summaries(stats: List[Dict[str, object]]) -> List[Dict[str, object]]:
    summaries = []
    for row in stats:
        candidate_count = int(float(row.get("correspondences", 0) or 0))
        summaries.append(
            {
                "pair_id": row.get("pair_id", ""),
                "source_nodes": int(float(row.get("source_points", candidate_count) or 0)),
                "target_nodes": int(float(row.get("target_points", candidate_count) or 0)),
                "candidate_correspondence_count": candidate_count,
                "confidence_mean": float(row.get("mean_confidence", 0.0) or 0.0),
                "geometric_edge_count": int(float(row.get("geometric_edge_count", 0) or 0)),
                "candidate_graph_density": float(row.get("candidate_graph_density", 0.0) or 0.0),
                "notes": "No raw points, descriptors, GT transform, final metrics, checkpoint data, or baseline assignments included.",
            }
        )
    return summaries


def build_prompts(summaries: List[Dict[str, object]]) -> List[Dict[str, object]]:
    prompts = []
    for summary in summaries:
        prompt = (
            "Given this compact 3DMatch correspondence graph summary, assign qualitative node/edge importance "
            "and probe priority for forgetting-based sensitivity measurement. Do not infer from GT labels; only use "
            "the graph statistics provided.\n"
            + json.dumps(summary, sort_keys=True)
        )
        prompts.append({"pair_id": summary["pair_id"], "prompt": prompt, "requested_labels": ["node_importance", "edge_importance", "probe_priority", "partition_risk"]})
    return prompts


def estimate_cost(num_prompts: int) -> Dict[str, object]:
    estimated_tokens = num_prompts * 700
    estimated_cost = estimated_tokens / 1_000_000 * 5.0
    return {"estimated_llm_cases": num_prompts, "estimated_tokens": estimated_tokens, "estimated_llm_cost": round(estimated_cost, 4)}


def student_schema_markdown() -> str:
    return "\n".join(
        [
            "# 3DMatch Student Feature Schema",
            "",
            "- Candidate graph size features: source/target node counts, candidate count, density.",
            "- Confidence features: mean/std/min/max and margin statistics from correspondence scores.",
            "- Geometric features: local edge count, coordinate spread, redundancy/overlap proxies.",
            "- Component features: connected component count and largest component ratio when available.",
            "",
            "The MOT and ScanNet students are not reused directly because their feature schemas are task-specific.",
        ]
    ) + "\n"


def plan_markdown(num_prompts: int, cost: Dict[str, object]) -> str:
    return "\n".join(
        [
            "# 3DMatch LLM/Student Plan",
            "",
            "No LLM API call was made.",
            f"- Prepared prompt cases: `{num_prompts}`",
            f"- Estimated tokens: `{cost['estimated_tokens']}`",
            f"- Estimated cost: `${cost['estimated_llm_cost']}`",
            "",
            "Prompts contain only compact graph statistics. They exclude raw point clouds, raw descriptors, GT transforms, final metrics, checkpoint data, and baseline assignments.",
        ]
    ) + "\n"
