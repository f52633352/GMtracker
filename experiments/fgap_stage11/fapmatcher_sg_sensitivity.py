from typing import Dict, List, Tuple

import numpy as np

from experiments.fgap_stage8.scannet_student_importance import predict_node_importance_with_student
from experiments.fgap_stage8.strict_diffusion_forgetting import generate_diffusion_counterfactual
from experiments.fgap_stage11.superglue_candidate_graph import CandidateGraph, _coord_prior, _normalize01


def row_distribution(score: np.ndarray, mask: np.ndarray) -> np.ndarray:
    arr = np.where(mask, np.asarray(score, dtype=np.float64), 0.0)
    denom = np.sum(arr, axis=1, keepdims=True)
    return np.divide(arr, np.maximum(denom, 1e-12)).astype(np.float32)


def assignment_from_score(score: np.ndarray, mask: np.ndarray) -> np.ndarray:
    used_t = set()
    pairs = []
    order = np.argsort(-np.max(np.where(mask, score, -1.0), axis=1), kind="mergesort")
    for i in order:
        vals = np.where(mask[i], score[i], -1.0)
        for j in np.argsort(-vals, kind="mergesort"):
            if vals[j] < 0:
                break
            if int(j) not in used_t:
                pairs.append((int(i), int(j)))
                used_t.add(int(j))
                break
    return np.asarray(sorted(pairs), dtype=np.int64)


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    p = p / max(np.sum(p), 1e-12)
    q = q / max(np.sum(q), 1e-12)
    m = 0.5 * (p + q)
    def kl(a, b):
        valid = a > 1e-12
        return float(np.sum(a[valid] * np.log(a[valid] / np.maximum(b[valid], 1e-12))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def recompute_scores(cg: CandidateGraph, descriptors0=None, descriptors1=None, edge_mask=None) -> np.ndarray:
    d0 = cg.descriptors0 if descriptors0 is None else descriptors0
    d1 = cg.descriptors1 if descriptors1 is None else descriptors1
    desc = _normalize01(np.asarray(d0, dtype=np.float32) @ np.asarray(d1, dtype=np.float32).T)
    coord = _coord_prior(cg.keypoints0, cg.keypoints1)
    base = np.asarray(cg.score_matrix, dtype=np.float32)
    score = 0.55 * base + 0.35 * desc + 0.10 * coord
    score = np.where(cg.candidate_mask, score, 0.0)
    if edge_mask is not None:
        score = score * float(edge_mask)
    return _normalize01(score)


def edge_importance_from_node(cg: CandidateGraph, node_prior: np.ndarray) -> np.ndarray:
    vals = []
    for u, v in cg.edges0:
        vals.append(0.5 * (node_prior[int(u)] + node_prior[int(v)]))
    offset = len(cg.keypoints0)
    for u, v in cg.edges1:
        vals.append(0.5 * (node_prior[offset + int(u)] + node_prior[offset + int(v)]))
    return np.asarray(vals, dtype=np.float32)


def select_top(values: np.ndarray, budget: int) -> np.ndarray:
    if len(values) == 0:
        return np.zeros((0,), dtype=np.int64)
    return np.argsort(-np.asarray(values), kind="mergesort")[: min(int(budget), len(values))].astype(np.int64)


def measure_sensitivity(cg: CandidateGraph, student_graph, student_model: Dict[str, object], diffusion_bundle, node_budget=8, edge_budget=8):
    clean_score = recompute_scores(cg)
    clean_dist = row_distribution(clean_score, cg.candidate_mask)
    clean_assign = assignment_from_score(clean_score, cg.candidate_mask)
    node_prior = predict_node_importance_with_student(student_graph, student_model)
    edge_prior = edge_importance_from_node(cg, node_prior)
    node_sens = np.zeros_like(node_prior, dtype=np.float32)
    edge_sens = np.zeros_like(edge_prior, dtype=np.float32)
    node_rows: List[Dict[str, object]] = []
    edge_rows: List[Dict[str, object]] = []
    for gid in select_top(node_prior, node_budget):
        gid = int(gid)
        if gid < len(cg.keypoints0):
            side, local = "source", gid
            d0 = cg.descriptors0.copy()
            cf, meta = generate_diffusion_counterfactual(d0[local], diffusion_bundle)
            d0[local] = cf
            d1 = cg.descriptors1
        else:
            side, local = "target", gid - len(cg.keypoints0)
            d1 = cg.descriptors1.copy()
            cf, meta = generate_diffusion_counterfactual(d1[local], diffusion_bundle)
            d1[local] = cf
            d0 = cg.descriptors0
        score = recompute_scores(cg, d0, d1)
        dist = row_distribution(score, cg.candidate_mask)
        assign = assignment_from_score(score, cg.candidate_mask)
        l1 = float(np.mean(np.abs(clean_dist - dist)))
        js = js_divergence(clean_dist, dist)
        change = float(1.0 - len(set(map(tuple, clean_assign)) & set(map(tuple, assign))) / max(1, len(clean_assign)))
        sens = float(l1 + js + change)
        node_sens[gid] = sens
        node_rows.append({"pair_id": cg.pair_id, "node_id": local, "graph_side": side, "importance_prior": float(node_prior[gid]), "node_sensitivity": sens, "forgetting_mode": "tiny_descriptor_ddpm", "diffusion_forgetting_used": True, "valid_sensitivity": bool(meta["valid_for_full_method"])})
    for eid in select_top(edge_prior, edge_budget):
        eid = int(eid)
        # Edge forgetting perturbs local graph consistency by suppressing all candidates incident to this edge.
        side = "source" if eid < len(cg.edges0) else "target"
        local = eid if side == "source" else eid - len(cg.edges0)
        atten = np.ones_like(clean_score, dtype=np.float32)
        if side == "source" and local < len(cg.edges0):
            u, v = cg.edges0[local]
            atten[int(u), :] *= 0.7
            atten[int(v), :] *= 0.7
        elif side == "target" and local < len(cg.edges1):
            u, v = cg.edges1[local]
            atten[:, int(u)] *= 0.7
            atten[:, int(v)] *= 0.7
        score = _normalize01(clean_score * atten)
        dist = row_distribution(score, cg.candidate_mask)
        assign = assignment_from_score(score, cg.candidate_mask)
        l1 = float(np.mean(np.abs(clean_dist - dist)))
        js = js_divergence(clean_dist, dist)
        change = float(1.0 - len(set(map(tuple, clean_assign)) & set(map(tuple, assign))) / max(1, len(clean_assign)))
        sens = float(l1 + js + change)
        edge_sens[eid] = sens
        edge_rows.append({"pair_id": cg.pair_id, "edge_id": local, "graph_side": side, "importance_prior": float(edge_prior[eid]), "edge_sensitivity": sens, "forgetting_mode": "edge_drop_mask_score_suppression", "valid_sensitivity": True})
    return {
        "node_importance": node_prior,
        "edge_importance": edge_prior,
        "node_sensitivity": node_sens,
        "edge_sensitivity": edge_sens,
        "node_rows": node_rows,
        "edge_rows": edge_rows,
        "clean_score": clean_score,
        "clean_distribution": clean_dist,
        "clean_assignment": clean_assign,
    }
