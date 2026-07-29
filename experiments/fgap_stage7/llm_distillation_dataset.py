import csv
import json
import os
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


STRATEGIES = ["fixed_k", "adaptive_k", "affinity_union", "motion_union", "fullgm_fallback"]


def read_jsonl(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(path: str, rows: Sequence[Dict[str, object]], columns: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _graph_stats(summary: Dict[str, object]) -> Dict[str, float]:
    margin = summary.get("affinity_margin_stats", summary.get("top1_top2_affinity_margin_stats", {}))
    comp = summary.get("component_stats", {})
    motion = summary.get("motion_iou_stats", {})
    return {
        "n_src": float(summary.get("n_src", 0)),
        "n_tgt": float(summary.get("n_tgt", 0)),
        "candidate_before": float(summary.get("candidate_before", 0)),
        "component_count": float(comp.get("component_count", 0)),
        "singleton_ratio": float(comp.get("singleton_ratio", 0.0)),
        "rectangular_component_ratio": float(comp.get("rectangular_component_ratio", 0.0)),
        "max_component_size": float(comp.get("max_component_size", 0)),
        "mean_graph_margin": float(margin.get("mean_top1_top2_margin", margin.get("mean", 0.0))),
        "min_graph_margin": float(margin.get("min_top1_top2_margin", margin.get("min", 0.0))),
        "std_graph_margin": float(margin.get("std_margin", margin.get("std", 0.0))),
        "low_margin_count": float(margin.get("low_margin_count", 0)),
        "mean_iou": float(motion.get("mean_iou", 0.0)),
        "min_iou": float(motion.get("min_iou", 0.0)),
        "low_iou_count": float(motion.get("low_iou_count", 0)),
    }


def _node_proxy_risk(node: Dict[str, object], graph: Dict[str, float]) -> float:
    margin = float(node.get("margin", 0.0))
    degree = float(node.get("degree_in_candidate_graph", 0.0))
    low_margin = 1.0 if node.get("low_margin_flag", False) else 0.0
    motion_risk = 1.0 if node.get("motion_risk_flag", False) else 0.0
    margin_ref = max(1e-9, float(graph.get("mean_graph_margin", 0.0)) + float(graph.get("std_graph_margin", 0.0)))
    margin_risk = max(0.0, min(1.0, 1.0 - margin / margin_ref))
    degree_risk = min(1.0, degree / max(1.0, max(graph.get("n_src", 1.0), graph.get("n_tgt", 1.0))))
    return float(0.45 * margin_risk + 0.25 * low_margin + 0.20 * motion_risk + 0.10 * degree_risk)


def _node_row(case_id: str, node: Dict[str, object], graph: Dict[str, float]) -> Dict[str, object]:
    side = str(node.get("side", "src"))
    n_side = graph["n_src"] if side == "src" else graph["n_tgt"]
    return {
        "case_id": case_id,
        "side": side,
        "side_id": 0 if side == "src" else 1,
        "node_index": int(node.get("node_index", 0)),
        "node_index_norm": float(node.get("node_index", 0)) / max(1.0, n_side - 1.0),
        "top1_affinity": float(node.get("top1_affinity", 0.0)),
        "top2_affinity": float(node.get("top2_affinity", 0.0)),
        "affinity_margin": float(node.get("margin", 0.0)),
        "degree_in_candidate_graph": float(node.get("degree_in_candidate_graph", 0.0)),
        "low_margin_flag": int(bool(node.get("low_margin_flag", False))),
        "motion_risk_flag": int(bool(node.get("motion_risk_flag", False))),
        **graph,
    }


def build_distillation_datasets(
    teacher_output_dir: str,
    output_dir: str,
    edge_cap_per_case: int = 128,
) -> Dict[str, object]:
    summaries = read_jsonl(os.path.join(teacher_output_dir, "llm_graph_summaries.jsonl"))
    predictions = read_jsonl(os.path.join(teacher_output_dir, "llm_parsed_predictions.jsonl"))
    pred_by_case = {
        str(row.get("case_id")): row
        for row in predictions
        if row.get("llm_prediction_available", False) and row.get("case_id")
    }
    node_rows: List[Dict[str, object]] = []
    edge_rows: List[Dict[str, object]] = []
    strategy_rows: List[Dict[str, object]] = []

    for summary in summaries:
        case_id = str(summary.get("case_id"))
        pred = pred_by_case.get(case_id)
        if not pred:
            continue
        graph = _graph_stats(summary)
        nodes = list(summary.get("per_node_summary", []))
        node_by_side_idx = {(str(n.get("side")), int(n.get("node_index", 0))): n for n in nodes}
        src_probe = {int(idx) for idx in pred.get("probe_nodes_src", [])}
        tgt_probe = {int(idx) for idx in pred.get("probe_nodes_tgt", [])}
        proxy_values = []
        node_base_rows = []
        for node in nodes:
            row = _node_row(case_id, node, graph)
            proxy = _node_proxy_risk(node, graph)
            row["y_proxy_risk"] = proxy
            proxy_values.append(proxy)
            node_base_rows.append(row)
        min_proxy = min(proxy_values) if proxy_values else 0.0
        max_proxy = max(proxy_values) if proxy_values else 1.0
        for row in node_base_rows:
            is_src = row["side"] == "src"
            idx = int(row["node_index"])
            y = int(idx in src_probe) if is_src else int(idx in tgt_probe)
            denom = max(1e-9, max_proxy - min_proxy)
            normalized_proxy = (float(row["y_proxy_risk"]) - min_proxy) / denom
            row["y_llm_probe"] = y
            row["y_node_soft"] = float(0.7 * y + 0.3 * normalized_proxy)
            node_rows.append(row)

        positive_edges = {(int(a), int(b)) for a, b in pred.get("candidate_priority_edges", []) if len([a, b]) == 2}
        n_src = int(summary.get("n_src", 0))
        n_tgt = int(summary.get("n_tgt", 0))
        all_edges: List[Tuple[int, int]] = sorted(positive_edges)
        for src_idx in range(n_src):
            for tgt_idx in range(n_tgt):
                edge = (src_idx, tgt_idx)
                if edge not in positive_edges:
                    all_edges.append(edge)
        all_edges = all_edges[: max(edge_cap_per_case, len(positive_edges))]
        for src_idx, tgt_idx in all_edges:
            src_node = node_by_side_idx.get(("src", src_idx), {})
            tgt_node = node_by_side_idx.get(("tgt", tgt_idx), {})
            src_row = _node_row(case_id, src_node, graph)
            tgt_row = _node_row(case_id, tgt_node, graph)
            edge_rows.append(
                {
                    "case_id": case_id,
                    "src_idx": src_idx,
                    "tgt_idx": tgt_idx,
                    "src_top1_affinity": src_row["top1_affinity"],
                    "src_top2_affinity": src_row["top2_affinity"],
                    "src_margin": src_row["affinity_margin"],
                    "src_degree": src_row["degree_in_candidate_graph"],
                    "src_low_margin_flag": src_row["low_margin_flag"],
                    "src_motion_risk_flag": src_row["motion_risk_flag"],
                    "tgt_top1_affinity": tgt_row["top1_affinity"],
                    "tgt_top2_affinity": tgt_row["top2_affinity"],
                    "tgt_margin": tgt_row["affinity_margin"],
                    "tgt_degree": tgt_row["degree_in_candidate_graph"],
                    "tgt_low_margin_flag": tgt_row["low_margin_flag"],
                    "tgt_motion_risk_flag": tgt_row["motion_risk_flag"],
                    "affinity_proxy": 0.5 * (float(src_row["top1_affinity"]) + float(tgt_row["top1_affinity"])),
                    "candidate_rank_proxy": float(src_idx + tgt_idx),
                    "same_component_flag": 0,
                    **graph,
                    "y_llm_edge": int((src_idx, tgt_idx) in positive_edges),
                }
            )

        strategy = str(pred.get("recommended_strategy", "adaptive_k"))
        strategy_rows.append({"case_id": case_id, **graph, "recommended_strategy": strategy})

    node_columns = [
        "case_id", "side", "side_id", "node_index", "node_index_norm", "top1_affinity", "top2_affinity",
        "affinity_margin", "degree_in_candidate_graph", "low_margin_flag", "motion_risk_flag", "n_src", "n_tgt",
        "candidate_before", "component_count", "singleton_ratio", "rectangular_component_ratio", "max_component_size",
        "mean_graph_margin", "min_graph_margin", "std_graph_margin", "low_margin_count", "mean_iou", "min_iou",
        "low_iou_count", "y_proxy_risk", "y_llm_probe", "y_node_soft",
    ]
    edge_columns = [
        "case_id", "src_idx", "tgt_idx", "src_top1_affinity", "src_top2_affinity", "src_margin", "src_degree",
        "src_low_margin_flag", "src_motion_risk_flag", "tgt_top1_affinity", "tgt_top2_affinity", "tgt_margin",
        "tgt_degree", "tgt_low_margin_flag", "tgt_motion_risk_flag", "affinity_proxy", "candidate_rank_proxy",
        "same_component_flag", "n_src", "n_tgt", "candidate_before", "component_count", "singleton_ratio",
        "rectangular_component_ratio", "max_component_size", "mean_graph_margin", "min_graph_margin",
        "std_graph_margin", "low_margin_count", "mean_iou", "min_iou", "low_iou_count", "y_llm_edge",
    ]
    strategy_columns = [
        "case_id", "n_src", "n_tgt", "candidate_before", "component_count", "singleton_ratio",
        "rectangular_component_ratio", "max_component_size", "mean_graph_margin", "min_graph_margin",
        "std_graph_margin", "low_margin_count", "mean_iou", "min_iou", "low_iou_count", "recommended_strategy",
    ]
    os.makedirs(output_dir, exist_ok=True)
    write_csv(os.path.join(output_dir, "distill_node_dataset.csv"), node_rows, node_columns)
    write_csv(os.path.join(output_dir, "distill_edge_dataset.csv"), edge_rows, edge_columns)
    write_csv(os.path.join(output_dir, "distill_strategy_dataset.csv"), strategy_rows, strategy_columns)

    summary_payload = {
        "cases": len(strategy_rows),
        "node_rows": len(node_rows),
        "positive_node_label_rate": float(np.mean([r["y_llm_probe"] for r in node_rows])) if node_rows else 0.0,
        "edge_rows": len(edge_rows),
        "positive_edge_label_rate": float(np.mean([r["y_llm_edge"] for r in edge_rows])) if edge_rows else 0.0,
        "strategy_label_distribution": dict(Counter(str(r["recommended_strategy"]) for r in strategy_rows)),
        "missing_feature_counts": {},
        "teacher_output_dir": teacher_output_dir,
    }
    with open(os.path.join(output_dir, "dataset_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)
    return summary_payload


def load_csv_rows(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


NODE_FEATURES = [
    "side_id", "node_index_norm", "top1_affinity", "top2_affinity", "affinity_margin",
    "degree_in_candidate_graph", "low_margin_flag", "motion_risk_flag", "n_src", "n_tgt",
    "component_count", "singleton_ratio", "rectangular_component_ratio", "max_component_size",
    "mean_graph_margin", "min_graph_margin", "low_margin_count",
]

EDGE_FEATURES = [
    "src_top1_affinity", "src_top2_affinity", "src_margin", "src_degree", "src_low_margin_flag",
    "src_motion_risk_flag", "tgt_top1_affinity", "tgt_top2_affinity", "tgt_margin", "tgt_degree",
    "tgt_low_margin_flag", "tgt_motion_risk_flag", "affinity_proxy", "candidate_rank_proxy",
    "same_component_flag", "n_src", "n_tgt", "component_count", "singleton_ratio",
    "rectangular_component_ratio", "max_component_size", "mean_graph_margin", "min_graph_margin",
    "low_margin_count",
]

STRATEGY_FEATURES = [
    "n_src", "n_tgt", "candidate_before", "component_count", "singleton_ratio",
    "rectangular_component_ratio", "max_component_size", "mean_graph_margin", "min_graph_margin",
    "std_graph_margin", "low_margin_count", "mean_iou", "min_iou", "low_iou_count",
]


def matrix(rows: Sequence[Dict[str, object]], features: Sequence[str]) -> np.ndarray:
    values = []
    for row in rows:
        values.append([float(row.get(key, 0.0) or 0.0) for key in features])
    return np.asarray(values, dtype=np.float64)

