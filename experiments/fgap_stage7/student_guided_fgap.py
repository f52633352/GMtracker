import os
import pickle
from typing import Dict, List, Sequence, Tuple

import numpy as np

from experiments.fgap_stage7.llm_distillation_dataset import EDGE_FEATURES, NODE_FEATURES, STRATEGY_FEATURES, _graph_stats, matrix
from experiments.fgap_stage7.llm_guided_fgap import proxy_node_scores, select_proxy_nodes


def load_student_models(model_dir: str) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for name in ("node", "edge", "strategy"):
        path = os.path.join(model_dir, f"{name}_student.pkl")
        if os.path.exists(path):
            with open(path, "rb") as handle:
                out[name] = pickle.load(handle)
    return out


def _probability(bundle: Dict[str, object], rows: Sequence[Dict[str, object]], positive_class=1) -> np.ndarray:
    if not bundle or not rows:
        return np.zeros((len(rows),), dtype=np.float64)
    model = bundle["model"]
    features = bundle["features"]
    x = matrix(rows, features)
    if not hasattr(model, "predict_proba"):
        return np.zeros((len(rows),), dtype=np.float64)
    proba = model.predict_proba(x)
    if proba.shape[1] == 1:
        return np.ones((len(rows),), dtype=np.float64) if model.classes_[0] == positive_class else np.zeros((len(rows),), dtype=np.float64)
    cls = list(model.classes_)
    if positive_class not in cls:
        return np.zeros((len(rows),), dtype=np.float64)
    return proba[:, cls.index(positive_class)]


def _node_rows_from_base(base, summary: Dict[str, object]) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    graph = _graph_stats(summary)
    src_proxy, tgt_proxy = proxy_node_scores(base.affinity, base.iou_matrix)
    rows = []
    for side, count, proxy in (("src", base.affinity.shape[0], src_proxy), ("tgt", base.affinity.shape[1], tgt_proxy)):
        margins = []
        top1s = []
        top2s = []
        if side == "src":
            for idx in range(count):
                sorted_values = np.sort(base.affinity[idx])
                top1 = sorted_values[-1]
                top2 = sorted_values[-2] if len(sorted_values) > 1 else 0.0
                top1s.append(float(top1))
                top2s.append(float(top2))
                margins.append(float(top1 - top2))
        else:
            for idx in range(count):
                sorted_values = np.sort(base.affinity[:, idx])
                top1 = sorted_values[-1]
                top2 = sorted_values[-2] if len(sorted_values) > 1 else 0.0
                top1s.append(float(top1))
                top2s.append(float(top2))
                margins.append(float(top1 - top2))
        for idx in range(count):
            rows.append(
                {
                    "case_id": base.case_id,
                    "side": side,
                    "side_id": 0 if side == "src" else 1,
                    "node_index": idx,
                    "node_index_norm": idx / max(1, count - 1),
                    "top1_affinity": top1s[idx],
                    "top2_affinity": top2s[idx],
                    "affinity_margin": margins[idx],
                    "degree_in_candidate_graph": float(count),
                    "low_margin_flag": int(margins[idx] < 0.03),
                    "motion_risk_flag": int(float(proxy[idx]) > 0.75) if idx < len(proxy) else 0,
                    **graph,
                }
            )
    return rows, [r for r in rows if r["side"] == "src"], [r for r in rows if r["side"] == "tgt"]


def _edge_rows_from_base(base, summary: Dict[str, object]) -> List[Dict[str, object]]:
    graph = _graph_stats(summary)
    node_rows, src_rows, tgt_rows = _node_rows_from_base(base, summary)
    src_by_idx = {int(r["node_index"]): r for r in src_rows}
    tgt_by_idx = {int(r["node_index"]): r for r in tgt_rows}
    rows = []
    for src_idx in range(base.affinity.shape[0]):
        for tgt_idx in range(base.affinity.shape[1]):
            src = src_by_idx[src_idx]
            tgt = tgt_by_idx[tgt_idx]
            rows.append(
                {
                    "case_id": base.case_id,
                    "src_idx": src_idx,
                    "tgt_idx": tgt_idx,
                    "src_top1_affinity": src["top1_affinity"],
                    "src_top2_affinity": src["top2_affinity"],
                    "src_margin": src["affinity_margin"],
                    "src_degree": src["degree_in_candidate_graph"],
                    "src_low_margin_flag": src["low_margin_flag"],
                    "src_motion_risk_flag": src["motion_risk_flag"],
                    "tgt_top1_affinity": tgt["top1_affinity"],
                    "tgt_top2_affinity": tgt["top2_affinity"],
                    "tgt_margin": tgt["affinity_margin"],
                    "tgt_degree": tgt["degree_in_candidate_graph"],
                    "tgt_low_margin_flag": tgt["low_margin_flag"],
                    "tgt_motion_risk_flag": tgt["motion_risk_flag"],
                    "affinity_proxy": float(base.affinity[src_idx, tgt_idx]),
                    "candidate_rank_proxy": float(np.sum(base.affinity[src_idx] > base.affinity[src_idx, tgt_idx])),
                    "same_component_flag": 0,
                    **graph,
                }
            )
    return rows


def student_prediction_for_case(
    base,
    summary: Dict[str, object],
    models: Dict[str, object],
    probe_budget_nodes: int,
) -> Dict[str, object]:
    node_rows, src_rows, tgt_rows = _node_rows_from_base(base, summary)
    node_probs = _probability(models.get("node", {}), node_rows)
    src_scores = np.asarray([node_probs[node_rows.index(row)] for row in src_rows], dtype=np.float64)
    tgt_scores = np.asarray([node_probs[node_rows.index(row)] for row in tgt_rows], dtype=np.float64)
    if "node" not in models:
        src_scores, tgt_scores = proxy_node_scores(base.affinity, base.iou_matrix)
    src_nodes, tgt_nodes = select_proxy_nodes(src_scores, tgt_scores, probe_budget_nodes)

    edge_rows = _edge_rows_from_base(base, summary)
    edge_probs = _probability(models.get("edge", {}), edge_rows)
    edge_ranked = sorted(
        zip(edge_rows, edge_probs),
        key=lambda item: (-float(item[1]), int(item[0]["src_idx"]), int(item[0]["tgt_idx"])),
    )
    candidate_edges = [[int(row["src_idx"]), int(row["tgt_idx"])] for row, _ in edge_ranked[: max(1, probe_budget_nodes)]]

    strategy = "adaptive_k"
    if "strategy" in models:
        bundle = models["strategy"]
        x = matrix([{**_graph_stats(summary), "case_id": base.case_id}], bundle["features"])
        strategy = str(bundle["model"].predict(x)[0])

    return {
        "case_id": base.case_id,
        "risk_level": "medium",
        "probe_nodes_src": src_nodes,
        "probe_nodes_tgt": tgt_nodes,
        "candidate_priority_edges": candidate_edges,
        "recommended_strategy": strategy,
        "reason_codes": ["student_distilled_prior"],
        "short_rationale": "Local student prediction distilled from LLM teacher labels.",
        "teacher_status": "student_distilled",
        "llm_prediction_available": False,
    }

