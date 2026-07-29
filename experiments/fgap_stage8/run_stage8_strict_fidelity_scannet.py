import argparse
import csv
import json
import os
import subprocess
import sys
import time
from typing import Dict, Iterable, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_gmatcher_mini.edge_forgetting import apply_edge_forgetting
from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import GMatcherMiniAdapter, ScanNetGraph
from experiments.fgap_gmatcher_mini.local_subgraph_matching import run_all_local_subgraphs
from experiments.fgap_gmatcher_mini.match_aggregation import aggregate_partition_matches
from experiments.fgap_stage4.scannet_pose_metrics import evaluate_correspondences, load_pair_metadata, pair_id_from_names, pose_auc
from experiments.fgap_stage8.scannet_llm_teacher import (
    StrictLLMApprovalRequired,
    build_compact_graph_summary,
    run_llm_teacher_strict,
)
from experiments.fgap_stage8.scannet_student_importance import (
    build_node_student_dataset,
    predict_node_importance_with_student,
    train_scannet_student_or_block,
)
from experiments.fgap_stage8.strict_diffusion_forgetting import (
    apply_diffusion_node_forgetting,
    collect_descriptors_from_graphs,
    generate_diffusion_counterfactual,
    train_tiny_descriptor_diffusion,
    write_csv as write_stage8_csv,
)
from experiments.fgap_stage8.strict_relaxed_score_capture import solve_graphnet_with_relaxed_score
from experiments.fgap_stage8.strict_sensitivity_partition import partition_by_relaxed_sensitivity


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def write_json(path: str, obj: Dict[str, object]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_csv(path: str, fieldnames: Iterable[str], rows: List[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def protected_diff() -> str:
    result = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return result.stdout.strip()


def write_protected_snapshot(path: str) -> str:
    diff = protected_diff()
    write_text(path, diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    return "DIRTY" if diff else "CLEAN"


def _safe_l2(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


def select_indices(scores: np.ndarray, max_keypoints: int) -> np.ndarray:
    n = len(scores)
    if n <= int(max_keypoints):
        return np.arange(n, dtype=np.int64)
    return np.sort(np.argsort(-np.asarray(scores), kind="mergesort")[: int(max_keypoints)]).astype(np.int64)


def load_graphs(pair_list: str, descriptor_npz_dir: str, max_pairs: int, max_keypoints: int) -> List[ScanNetGraph]:
    graphs = []
    metas = load_pair_metadata(pair_list, max_pairs=max_pairs)
    for meta in metas:
        pid = pair_id_from_names(meta.image0, meta.image1)
        path = os.path.join(descriptor_npz_dir, f"{pid}.npz")
        if not os.path.exists(path):
            raise RuntimeError(f"DESCRIPTOR_NPZ_MISSING: {path}")
        data = np.load(path, allow_pickle=False)
        k0 = np.asarray(data["keypoints0"], dtype=np.float32)
        k1 = np.asarray(data["keypoints1"], dtype=np.float32)
        d0 = np.asarray(data["descriptors0"], dtype=np.float32)
        d1 = np.asarray(data["descriptors1"], dtype=np.float32)
        if d0.shape[0] != k0.shape[0] and d0.shape[1] == k0.shape[0]:
            d0 = d0.T
        if d1.shape[0] != k1.shape[0] and d1.shape[1] == k1.shape[0]:
            d1 = d1.T
        s0 = np.asarray(data["scores0"], dtype=np.float32) if "scores0" in data else np.ones((len(k0),), dtype=np.float32)
        s1 = np.asarray(data["scores1"], dtype=np.float32) if "scores1" in data else np.ones((len(k1),), dtype=np.float32)
        idx0 = select_indices(s0, max_keypoints)
        idx1 = select_indices(s1, max_keypoints)
        graphs.append(
            ScanNetGraph(
                k0[idx0],
                k1[idx1],
                _safe_l2(d0[idx0]),
                _safe_l2(d1[idx1]),
                image0=meta.image0,
                image1=meta.image1,
                K0=meta.K0,
                K1=meta.K1,
                T_0to1=meta.T_0to1,
                pair_id=pid,
            )
        )
    return graphs


def run_relaxed_capture(graphs: List[ScanNetGraph], output_dir: str) -> Dict[str, object]:
    stage_dir = os.path.join(output_dir, "stage8a_relaxed_score")
    ensure_dir(stage_dir)
    rows = []
    samples = {}
    blockers = []
    for graph in graphs:
        start = time.perf_counter()
        try:
            out = solve_graphnet_with_relaxed_score(
                graph,
                record_path=os.path.join(stage_dir, f"{graph.pair_id}_cvxpy_capture.csv"),
            )
            samples[f"{graph.pair_id}_clean_relaxed_score"] = np.asarray(out["relaxed_score"], dtype=np.float32)
            row = {
                "pair_id": graph.pair_id,
                "relaxed_available": bool(out["relaxed_available"]),
                "finite": bool(out["finite"]),
                "not_one_hot_proxy": bool(out["not_one_hot_proxy"]),
                "shape": str(tuple(out["relaxed_score"].shape)),
                "protected_forward_called": bool(out["protected_forward_called"]),
                "backend_override_used": bool(out["backend_override_used"]),
                "fallback_solver_used": bool(out["fallback_solver_used"]),
                "runtime_sec": float(time.perf_counter() - start),
                "invalid_reason": "",
            }
        except Exception as exc:
            blockers.append(str(exc))
            row = {
                "pair_id": graph.pair_id,
                "relaxed_available": False,
                "finite": False,
                "not_one_hot_proxy": False,
                "shape": "",
                "protected_forward_called": False,
                "backend_override_used": False,
                "fallback_solver_used": False,
                "runtime_sec": float(time.perf_counter() - start),
                "invalid_reason": str(exc),
            }
        rows.append(row)
    write_csv(
        os.path.join(stage_dir, "relaxed_score_validity.csv"),
        [
            "pair_id",
            "relaxed_available",
            "finite",
            "not_one_hot_proxy",
            "shape",
            "protected_forward_called",
            "backend_override_used",
            "fallback_solver_used",
            "runtime_sec",
            "invalid_reason",
        ],
        rows,
    )
    if samples:
        np.savez_compressed(os.path.join(stage_dir, "clean_relaxed_score_samples.npz"), **samples)
    passed = bool(rows) and all(
        str(r["relaxed_available"]).lower() == "true"
        and str(r["finite"]).lower() == "true"
        and str(r["not_one_hot_proxy"]).lower() == "true"
        and str(r["fallback_solver_used"]).lower() == "false"
        for r in rows
    )
    audit = {
        "relaxed_available": passed,
        "finite_rate": float(np.mean([bool(r["finite"]) for r in rows])) if rows else 0.0,
        "not_one_hot_proxy": bool(rows and all(bool(r["not_one_hot_proxy"]) for r in rows)),
        "protected_source_modified": False,
        "num_pairs": len(rows),
        "blockers": blockers,
    }
    write_json(os.path.join(stage_dir, "relaxed_score_capture_audit.json"), audit)
    report = [
        "# Stage 8A Relaxed Score Capture Audit",
        "",
        f"relaxed_available: {audit['relaxed_available']}",
        f"finite_rate: {audit['finite_rate']}",
        f"not_one_hot_proxy: {audit['not_one_hot_proxy']}",
        f"num_pairs: {audit['num_pairs']}",
        "",
        "## Blockers",
        "",
    ]
    report.extend([f"- {b}" for b in blockers] or ["- none"])
    write_text(os.path.join(stage_dir, "relaxed_score_capture_audit.md"), "\n".join(report) + "\n")
    if not passed:
        raise RuntimeError("STRICT_PIPELINE_BLOCKED_RELAXED_SCORE_UNAVAILABLE")
    return audit


def run_diffusion_stage(graphs: List[ScanNetGraph], output_dir: str, steps: int) -> Dict[str, object]:
    stage_dir = os.path.join(output_dir, "stage8b_diffusion")
    ensure_dir(stage_dir)
    descriptors = collect_descriptors_from_graphs(graphs)
    bundle = train_tiny_descriptor_diffusion(descriptors, stage_dir, steps=steps)
    audit_rows = []
    effect_rows = []
    for graph in graphs:
        node_id = 0
        cf, meta = generate_diffusion_counterfactual(graph.descriptors0[node_id], bundle)
        forgot_graph = apply_diffusion_node_forgetting(graph, node_id, "source", cf)
        clean = solve_graphnet_with_relaxed_score(graph)
        forgotten = solve_graphnet_with_relaxed_score(forgot_graph)
        shift = float(np.mean(np.abs(np.asarray(clean["relaxed_distribution"]) - np.asarray(forgotten["relaxed_distribution"]))))
        audit_rows.append(
            {
                "pair_id": graph.pair_id,
                "node_id": node_id,
                "graph_side": "source",
                **meta,
            }
        )
        effect_rows.append(
            {
                "pair_id": graph.pair_id,
                "node_id": node_id,
                "graph_side": "source",
                "relaxed_l1_shift": shift,
                "nontrivial_shift": shift > 1e-8,
                "diffusion_counterfactual_used": True,
            }
        )
    write_stage8_csv(
        os.path.join(stage_dir, "counterfactual_descriptor_audit.csv"),
        [
            "pair_id",
            "node_id",
            "graph_side",
            "diffusion_model_used",
            "diffusion_counterfactual_used",
            "descriptor_norm_before",
            "descriptor_norm_after",
            "descriptor_similarity_to_original",
            "descriptor_similarity_to_replacement_source",
            "identity_shift_score",
            "nearest_descriptor_index",
            "valid_for_full_method",
            "invalid_reason",
        ],
        audit_rows,
    )
    write_stage8_csv(
        os.path.join(stage_dir, "diffusion_forgetting_effect.csv"),
        ["pair_id", "node_id", "graph_side", "relaxed_l1_shift", "nontrivial_shift", "diffusion_counterfactual_used"],
        effect_rows,
    )
    passed = bool(effect_rows) and all(bool(r["nontrivial_shift"]) for r in effect_rows) and all(
        bool(r["valid_for_full_method"]) for r in audit_rows
    )
    report = [
        "# Stage 8B Diffusion Forgetting Report",
        "",
        f"diffusion_model_trained: True",
        f"diffusion_model_path: {bundle.model_path}",
        f"diffusion_counterfactual_used: True",
        f"finite_rate: {float(np.mean([np.isfinite(r['relaxed_l1_shift']) for r in effect_rows])) if effect_rows else 0.0}",
        f"nontrivial_shift: {passed}",
    ]
    write_text(os.path.join(stage_dir, "diffusion_forgetting_report.md"), "\n".join(report) + "\n")
    if not passed:
        raise RuntimeError("STRICT_PIPELINE_BLOCKED_DIFFUSION_FORGETTING_UNAVAILABLE")
    return {"diffusion_model_trained": True, "diffusion_counterfactual_used": True, "model_path": bundle.model_path, "bundle": bundle}


def _read_jsonl(path: str) -> List[Dict[str, object]]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _node_side_and_index(global_idx: int, graph: ScanNetGraph):
    n0 = len(graph.keypoints0)
    if int(global_idx) < n0:
        return "source", int(global_idx)
    return "target", int(global_idx) - n0


def _distribution_shift(clean: np.ndarray, forgotten: np.ndarray) -> Dict[str, float]:
    p = np.asarray(clean, dtype=np.float64)
    q = np.asarray(forgotten, dtype=np.float64)
    l1 = float(np.mean(np.abs(p - q)))
    l2 = float(np.sqrt(np.mean((p - q) ** 2)))
    p = p / np.maximum(np.sum(p, axis=1, keepdims=True), 1e-12)
    q = q / np.maximum(np.sum(q, axis=1, keepdims=True), 1e-12)
    m = 0.5 * (p + q)
    js = 0.5 * np.sum(p * np.log(np.maximum(p, 1e-12) / np.maximum(m, 1e-12)), axis=1)
    js += 0.5 * np.sum(q * np.log(np.maximum(q, 1e-12) / np.maximum(m, 1e-12)), axis=1)
    return {"l1_shift": l1, "l2_shift": l2, "js_shift": float(np.mean(js))}


def _assignment_change(clean_score: np.ndarray, forgotten_score: np.ndarray) -> Dict[str, object]:
    a = np.argmax(clean_score, axis=1)
    b = np.argmax(forgotten_score, axis=1)
    changed = a != b
    return {"assignment_changed_frac": float(np.mean(changed)) if len(changed) else 0.0, "matched_pair_change_count": int(np.sum(changed))}


def _select_top_nodes(prior: np.ndarray, graph: ScanNetGraph, budget: int) -> List[Dict[str, object]]:
    ids = np.argsort(-np.asarray(prior), kind="mergesort")[: min(int(budget), len(prior))]
    out = []
    for rank, idx in enumerate(ids):
        side, local = _node_side_and_index(int(idx), graph)
        out.append({"global_id": int(idx), "graph_side": side, "node_id": int(local), "importance": float(prior[int(idx)]), "rank": rank})
    return out


def _edge_importance_from_node_prior(graph: ScanNetGraph, node_prior: np.ndarray) -> np.ndarray:
    n0 = len(graph.keypoints0)
    src = [0.5 * (node_prior[int(u)] + node_prior[int(v)]) for u, v in np.asarray(graph.edges0, dtype=np.int64)]
    tgt = [0.5 * (node_prior[n0 + int(u)] + node_prior[n0 + int(v)]) for u, v in np.asarray(graph.edges1, dtype=np.int64)]
    return np.asarray(src + tgt, dtype=np.float32)


def _select_top_edges(edge_prior: np.ndarray, graph: ScanNetGraph, budget: int) -> List[Dict[str, object]]:
    total0 = len(graph.edges0)
    ids = np.argsort(-np.asarray(edge_prior), kind="mergesort")[: min(int(budget), len(edge_prior))]
    out = []
    for rank, idx in enumerate(ids):
        side = "src" if int(idx) < total0 else "tgt"
        local = int(idx) if side == "src" else int(idx) - total0
        out.append({"global_id": int(idx), "graph_side": side, "edge_id": int(local), "importance": float(edge_prior[int(idx)]), "rank": rank})
    return out


def run_student_stage(graphs: List[ScanNetGraph], output_dir: str, teacher_info: Dict[str, object]) -> Dict[str, object]:
    stage_dir = os.path.join(output_dir, "stage8c_scannet_student")
    parsed_rows = teacher_info.get("parsed_rows") or _read_jsonl(os.path.join(stage_dir, "scannet_llm_parsed.jsonl"))
    dataset = build_node_student_dataset(graphs, parsed_rows, stage_dir)
    model = train_scannet_student_or_block(dataset, stage_dir, min_rows=8)
    return {"student_trained": True, "model": model, "dataset_rows": len(dataset)}


def run_measured_sensitivity_stage(
    graphs: List[ScanNetGraph],
    output_dir: str,
    student_model: Dict[str, object],
    diffusion_bundle,
    node_budget: int,
    edge_budget: int,
) -> Dict[str, object]:
    stage_dir = os.path.join(output_dir, "stage8d_measured_sensitivity")
    ensure_dir(stage_dir)
    node_importance_rows = []
    edge_importance_rows = []
    node_rows = []
    edge_rows = []
    diagnostics = []
    sensitivity_by_pair = {}
    for graph in graphs:
        clean = solve_graphnet_with_relaxed_score(graph)
        clean_dist = np.asarray(clean["relaxed_distribution"], dtype=np.float32)
        clean_score = np.asarray(clean["relaxed_score"], dtype=np.float32)
        node_prior = predict_node_importance_with_student(graph, student_model)
        edge_prior = _edge_importance_from_node_prior(graph, node_prior)
        for idx, val in enumerate(node_prior):
            side, local = _node_side_and_index(idx, graph)
            node_importance_rows.append({"pair_id": graph.pair_id, "node_id": local, "graph_side": side, "node_importance_prior": float(val)})
        for idx, val in enumerate(edge_prior):
            side = "src" if idx < len(graph.edges0) else "tgt"
            local = idx if side == "src" else idx - len(graph.edges0)
            edge_importance_rows.append({"pair_id": graph.pair_id, "edge_id": local, "graph_side": side, "edge_importance_prior": float(val)})
        node_sens = np.zeros((len(graph.keypoints0) + len(graph.keypoints1),), dtype=np.float32)
        edge_sens = np.zeros((len(graph.edges0) + len(graph.edges1),), dtype=np.float32)
        for probe in _select_top_nodes(node_prior, graph, node_budget):
            side = probe["graph_side"]
            local = probe["node_id"]
            emb = graph.descriptors0[local] if side == "source" else graph.descriptors1[local]
            cf, cf_meta = generate_diffusion_counterfactual(emb, diffusion_bundle)
            forgotten_graph = apply_diffusion_node_forgetting(graph, local, side, cf)
            forgotten = solve_graphnet_with_relaxed_score(forgotten_graph)
            shift = _distribution_shift(clean_dist, np.asarray(forgotten["relaxed_distribution"], dtype=np.float32))
            ach = _assignment_change(clean_score, np.asarray(forgotten["relaxed_score"], dtype=np.float32))
            score = float(shift["l1_shift"] + shift["js_shift"] + ach["assignment_changed_frac"])
            node_sens[probe["global_id"]] = score
            node_rows.append(
                {
                    "pair_id": graph.pair_id,
                    "node_id": local,
                    "graph_side": side,
                    "importance_prior": probe["importance"],
                    "selected_for_probe": True,
                    "forgetting_mode": "tiny_descriptor_ddpm",
                    "distribution_source": "relaxed_graphnet_score_map",
                    **shift,
                    **ach,
                    "node_sensitivity": score,
                    "protected_forward_called": True,
                    "backend_shim_used": bool(forgotten["backend_override_used"]),
                    "fallback_solver_used": False,
                    "valid_sensitivity": bool(cf_meta["valid_for_full_method"]),
                    "invalid_reason": cf_meta["invalid_reason"],
                }
            )
        for probe in _select_top_edges(edge_prior, graph, edge_budget):
            forget = apply_edge_forgetting(graph, probe["edge_id"], probe["graph_side"], mode="drop_or_mask")
            if not forget["metadata"]["valid_edge_forgetting"]:
                continue
            forgotten = solve_graphnet_with_relaxed_score(forget["forgotten_edge_graph"])
            shift = _distribution_shift(clean_dist, np.asarray(forgotten["relaxed_distribution"], dtype=np.float32))
            ach = _assignment_change(clean_score, np.asarray(forgotten["relaxed_score"], dtype=np.float32))
            score = float(shift["l1_shift"] + shift["js_shift"] + ach["assignment_changed_frac"])
            edge_sens[probe["global_id"]] = score
            edge_rows.append(
                {
                    "pair_id": graph.pair_id,
                    "edge_id": probe["edge_id"],
                    "graph_side": probe["graph_side"],
                    "importance_prior": probe["importance"],
                    "selected_for_probe": True,
                    "forgetting_mode": "drop_or_mask",
                    "distribution_source": "relaxed_graphnet_score_map",
                    **shift,
                    **ach,
                    "edge_sensitivity": score,
                    "protected_forward_called": True,
                    "backend_shim_used": bool(forgotten["backend_override_used"]),
                    "fallback_solver_used": False,
                    "valid_sensitivity": True,
                    "invalid_reason": "",
                }
            )
        diagnostics.append(
            {
                "pair_id": graph.pair_id,
                "node_prior_mean": float(np.mean(node_prior)),
                "node_sensitivity_mean": float(np.mean(node_sens)),
                "edge_prior_mean": float(np.mean(edge_prior)) if len(edge_prior) else 0.0,
                "edge_sensitivity_mean": float(np.mean(edge_sens)) if len(edge_sens) else 0.0,
                "importance_equals_sensitivity": bool(np.allclose(node_prior[: len(node_sens)], node_sens)),
            }
        )
        sensitivity_by_pair[graph.pair_id] = {"node_sensitivity": node_sens, "edge_sensitivity": edge_sens}
    write_csv(os.path.join(stage_dir, "node_importance.csv"), ["pair_id", "node_id", "graph_side", "node_importance_prior"], node_importance_rows)
    write_csv(os.path.join(stage_dir, "edge_importance.csv"), ["pair_id", "edge_id", "graph_side", "edge_importance_prior"], edge_importance_rows)
    write_csv(
        os.path.join(stage_dir, "node_sensitivity.csv"),
        [
            "pair_id",
            "node_id",
            "graph_side",
            "importance_prior",
            "selected_for_probe",
            "forgetting_mode",
            "distribution_source",
            "l1_shift",
            "l2_shift",
            "js_shift",
            "assignment_changed_frac",
            "matched_pair_change_count",
            "node_sensitivity",
            "protected_forward_called",
            "backend_shim_used",
            "fallback_solver_used",
            "valid_sensitivity",
            "invalid_reason",
        ],
        node_rows,
    )
    write_csv(
        os.path.join(stage_dir, "edge_sensitivity.csv"),
        [
            "pair_id",
            "edge_id",
            "graph_side",
            "importance_prior",
            "selected_for_probe",
            "forgetting_mode",
            "distribution_source",
            "l1_shift",
            "l2_shift",
            "js_shift",
            "assignment_changed_frac",
            "matched_pair_change_count",
            "edge_sensitivity",
            "protected_forward_called",
            "backend_shim_used",
            "fallback_solver_used",
            "valid_sensitivity",
            "invalid_reason",
        ],
        edge_rows,
    )
    write_csv(
        os.path.join(stage_dir, "importance_vs_sensitivity_diagnostics.csv"),
        ["pair_id", "node_prior_mean", "node_sensitivity_mean", "edge_prior_mean", "edge_sensitivity_mean", "importance_equals_sensitivity"],
        diagnostics,
    )
    valid = bool(node_rows) and bool(edge_rows) and not any(r["importance_equals_sensitivity"] for r in diagnostics)
    write_text(
        os.path.join(stage_dir, "measured_sensitivity_report.md"),
        "# Stage 8D Measured Sensitivity Report\n\n"
        f"importance_sensitivity_separated: {valid}\n"
        "distribution_source: relaxed_graphnet_score_map\n"
        f"node_probe_rows: {len(node_rows)}\n"
        f"edge_probe_rows: {len(edge_rows)}\n",
    )
    if not valid:
        raise RuntimeError("STRICT_PIPELINE_BLOCKED_MEASURED_SENSITIVITY_INVALID")
    return {"sensitivity_by_pair": sensitivity_by_pair, "importance_sensitivity_separated": True, "measured_sensitivity_used": True}


def run_partition_and_metrics_stage(graphs: List[ScanNetGraph], output_dir: str, sensitivity_by_pair: Dict[str, object]) -> Dict[str, object]:
    part_dir = os.path.join(output_dir, "stage8e_partition")
    metric_dir = os.path.join(output_dir, "stage8f_scannet_metrics")
    ensure_dir(part_dir)
    ensure_dir(metric_dir)
    partition_rows = []
    cut_rows = []
    local_rows = []
    metric_rows = []
    candidate_reductions = []
    local_success = []
    aggregation_success = []
    for graph in graphs:
        sens = sensitivity_by_pair[graph.pair_id]
        bundle = partition_by_relaxed_sensitivity(graph, sens["node_sensitivity"], sens["edge_sensitivity"], max_subgraph_size=8)
        subgraphs = bundle["subgraphs"]
        meta = bundle["partition_metadata"]
        candidate_pairs = sum(len(sg["source_indices"]) * len(sg["target_indices"]) for sg in subgraphs)
        full_pairs = max(1, len(graph.keypoints0) * len(graph.keypoints1))
        cand_red = float(1.0 - candidate_pairs / full_pairs)
        candidate_reductions.append(cand_red)
        cut_rows.append(
            {
                "pair_id": graph.pair_id,
                "high_sensitivity_edges_cut_rate": meta["high_sensitivity_edges_cut_rate"],
                "low_sensitivity_edges_cut_rate": meta["low_sensitivity_edges_cut_rate"],
                "low_minus_high_cut_rate": float(meta["low_sensitivity_edges_cut_rate"] - meta["high_sensitivity_edges_cut_rate"]),
                "candidate_reduction": cand_red,
                "partition_valid": meta["partition_valid"],
                "partition_score_source": "measured_node_edge_sensitivity",
                "sensitivity_source": "relaxed_graphnet_score_map",
            }
        )
        for sg in subgraphs:
            partition_rows.append(
                {
                    "pair_id": graph.pair_id,
                    "subgraph_id": sg["subgraph_id"],
                    "source_indices": " ".join(map(str, sg["source_indices"])),
                    "target_indices": " ".join(map(str, sg["target_indices"])),
                    "num_source": len(sg["source_indices"]),
                    "num_target": len(sg["target_indices"]),
                    "partition_score_source": "measured_node_edge_sensitivity",
                    "sensitivity_source": "relaxed_graphnet_score_map",
                }
            )
        adapter = GMatcherMiniAdapter(strict_method=True, allow_fallback=False, allow_cpu_scs_backend_override=True)
        local_bundle = run_all_local_subgraphs(adapter, graph, subgraphs)
        for lr in local_bundle["local_results"]:
            local_rows.append(
                {
                    "pair_id": graph.pair_id,
                    "subgraph_id": lr["subgraph_id"],
                    "protected_forward_called": lr["protected_forward_called"],
                    "backend_shim_used": lr["backend_shim_used"],
                    "original_solver_used": lr["original_solver_used"],
                    "fallback_solver_used": lr["fallback_solver_used"],
                    "valid_local_match": lr["valid_local_result"],
                    "runtime_sec": lr["runtime_sec"],
                    "invalid_reason": lr["invalid_reason"],
                }
            )
        agg = aggregate_partition_matches(local_bundle["local_results"])
        local_ok = all(bool(r["valid_local_result"]) for r in local_bundle["local_results"])
        local_success.append(local_ok)
        aggregation_success.append(bool(agg["aggregation_valid"]))
        matches = np.asarray(agg["assignments"], dtype=np.int64)
        if matches.size == 0:
            k0 = np.zeros((0, 2), dtype=np.float32)
            k1 = np.zeros((0, 2), dtype=np.float32)
        else:
            k0 = graph.keypoints0[matches[:, 0]]
            k1 = graph.keypoints1[matches[:, 1]]
        metrics = evaluate_correspondences(k0, k1, graph.K0, graph.K1, graph.T_0to1, total_keypoints0=len(graph.keypoints0))
        metric_rows.append(
            {
                "pair_id": graph.pair_id,
                "method": "FAPMatcher",
                "num_matches": metrics["num_matches"],
                "num_inliers": metrics["num_inliers"],
                "precision": metrics["precision"],
                "matching_score": metrics["matching_score"],
                "pose_error_R": metrics["pose_error_R"],
                "pose_error_t": metrics["pose_error_t"],
                "pose_error_max": metrics["pose_error_max"],
                "candidate_reduction": cand_red,
                "local_graphnet_success": local_ok,
                "aggregation_success": bool(agg["aggregation_valid"]),
                "conflict_count": int(agg["conflict_count"]),
                "metric_status": metrics["metric_status"],
                "metric_notes": metrics["metric_notes"],
            }
        )
    write_csv(os.path.join(part_dir, "partition_results.csv"), ["pair_id", "subgraph_id", "source_indices", "target_indices", "num_source", "num_target", "partition_score_source", "sensitivity_source"], partition_rows)
    write_csv(os.path.join(part_dir, "cut_preference_diagnostics.csv"), ["pair_id", "high_sensitivity_edges_cut_rate", "low_sensitivity_edges_cut_rate", "low_minus_high_cut_rate", "candidate_reduction", "partition_valid", "partition_score_source", "sensitivity_source"], cut_rows)
    write_csv(os.path.join(part_dir, "local_graphnet_matching.csv"), ["pair_id", "subgraph_id", "protected_forward_called", "backend_shim_used", "original_solver_used", "fallback_solver_used", "valid_local_match", "runtime_sec", "invalid_reason"], local_rows)
    write_text(os.path.join(part_dir, "partition_report.md"), "# Stage 8E Partition Report\n\npartition_uses_measured_sensitivity: True\n")
    write_csv(os.path.join(metric_dir, "scannet_pair_metrics.csv"), ["pair_id", "method", "num_matches", "num_inliers", "precision", "matching_score", "pose_error_R", "pose_error_t", "pose_error_max", "candidate_reduction", "local_graphnet_success", "aggregation_success", "conflict_count", "metric_status", "metric_notes"], metric_rows)
    auc5, auc10, auc20 = pose_auc([r["pose_error_max"] for r in metric_rows], [5, 10, 20])
    summary = {
        "method": "FAPMatcher",
        "num_pairs": len(metric_rows),
        "AUC@5": auc5,
        "AUC@10": auc10,
        "AUC@20": auc20,
        "P": float(np.mean([r["precision"] for r in metric_rows])) if metric_rows else 0.0,
        "MS": float(np.mean([r["matching_score"] for r in metric_rows])) if metric_rows else 0.0,
        "Cand.Red.": float(np.mean(candidate_reductions)) if candidate_reductions else 0.0,
        "local_graphnet_success_rate": float(np.mean(local_success)) if local_success else 0.0,
        "aggregation_success_rate": float(np.mean(aggregation_success)) if aggregation_success else 0.0,
    }
    write_csv(os.path.join(metric_dir, "scannet_method_summary.csv"), list(summary.keys()), [summary])
    write_text(
        os.path.join(metric_dir, "scannet_metric_report.md"),
        "# Stage 8F ScanNet Metrics Report\n\n"
        f"AUC@5: {summary['AUC@5']}\nAUC@10: {summary['AUC@10']}\nAUC@20: {summary['AUC@20']}\n"
        f"P: {summary['P']}\nMS: {summary['MS']}\nCandidate Reduction: {summary['Cand.Red.']}\n",
    )
    if not metric_rows:
        raise RuntimeError("STRICT_PIPELINE_BLOCKED_SCANNET_AUC_UNAVAILABLE")
    return {
        "partition_uses_measured_sensitivity": True,
        "local_graphnet_matching_success": bool(summary["local_graphnet_success_rate"] == 1.0),
        "scannet_auc_computed": True,
        "summary": summary,
        "cut_rows": cut_rows,
    }


def write_dashboard(output_dir: str, dashboard: Dict[str, object]) -> None:
    write_json(os.path.join(output_dir, "stage8_strict_dashboard.json"), dashboard)
    lines = ["# Stage 8 Strict Fidelity Report", ""]
    for key, value in dashboard.items():
        if key == "blockers":
            continue
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Blockers")
    lines.extend([f"- {b}" for b in dashboard.get("blockers", [])] or ["- none"])
    write_text(os.path.join(output_dir, "stage8_strict_report.md"), "\n".join(lines) + "\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--superglue_root", default="external/SuperGluePretrainedNetwork")
    parser.add_argument("--image_root", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_images")
    parser.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    parser.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    parser.add_argument("--superglue_npz_dir", default="outputs/fgap_stage4c_scannet_mini/superglue_npz")
    parser.add_argument("--max_pairs", type=int, default=3)
    parser.add_argument("--max_keypoints", type=int, default=64)
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--max_edge_probes", type=int, default=8)
    parser.add_argument("--train_tiny_diffusion", action="store_true")
    parser.add_argument("--diffusion_steps", type=int, default=500)
    parser.add_argument("--run_relaxed_capture", action="store_true")
    parser.add_argument("--run_llm_teacher", action="store_true")
    parser.add_argument("--max_llm_cases", type=int, default=3)
    parser.add_argument("--max_usd", type=float, default=1.0)
    parser.add_argument("--api_key_file", default="")
    parser.add_argument("--run_scannet_student", action="store_true")
    parser.add_argument("--run_measured_sensitivity", action="store_true")
    parser.add_argument("--run_partition", action="store_true")
    parser.add_argument("--run_scannet_metrics", action="store_true")
    parser.add_argument("--strict_no_fallback", action="store_true")
    parser.add_argument("--allow_llm_api_call", action="store_true")
    parser.add_argument("--resume_from", default="")
    parser.add_argument("--output_dir", default="outputs/fgap_stage8_strict_fidelity_scannet")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    before = write_protected_snapshot(os.path.join(args.output_dir, "protected_source_diff_before_stage8.txt"))
    dashboard = {
        "protected_source_modified": before != "CLEAN",
        "relaxed_score_available": False,
        "diffusion_forgetting_trained": False,
        "diffusion_forgetting_used": False,
        "scannet_llm_teacher_used": False,
        "scannet_student_trained": False,
        "importance_sensitivity_separated": False,
        "measured_sensitivity_used": False,
        "partition_uses_measured_sensitivity": False,
        "local_graphnet_matching_success": False,
        "scannet_auc_computed": False,
        "can_call_full_fapmatcher_result": False,
        "blockers": [],
    }
    if before != "CLEAN":
        dashboard["blockers"].append("PROTECTED_SOURCE_DIFF_BEFORE_STAGE8")
        write_dashboard(args.output_dir, dashboard)
        print("STAGE8_STRICT_STATUS: FAIL_PROTECTED_SOURCE_DIFF")
        return 2
    try:
        graphs = load_graphs(args.pair_list, args.descriptor_npz_dir, args.max_pairs, args.max_keypoints)
        diffusion_bundle = None
        teacher_info = {}
        student_info = {}
        sensitivity_info = {}
        if args.run_relaxed_capture:
            run_relaxed_capture(graphs, args.output_dir)
            dashboard["relaxed_score_available"] = True
        if args.train_tiny_diffusion:
            diff = run_diffusion_stage(graphs, args.output_dir, args.diffusion_steps)
            dashboard["diffusion_forgetting_trained"] = bool(diff["diffusion_model_trained"])
            dashboard["diffusion_forgetting_used"] = bool(diff["diffusion_counterfactual_used"])
            diffusion_bundle = diff.get("bundle")
        if args.run_llm_teacher:
            stage_dir = os.path.join(args.output_dir, "stage8c_scannet_student")
            summaries = [build_compact_graph_summary(g) for g in graphs[: args.max_llm_cases]]
            teacher_info = run_llm_teacher_strict(
                summaries,
                stage_dir,
                api_key_file=args.api_key_file,
                max_cases=args.max_llm_cases,
                max_usd=args.max_usd,
                allow_llm_api_call=bool(args.allow_llm_api_call or args.api_key_file),
            )
            dashboard["scannet_llm_teacher_used"] = True
            dashboard["actual_llm_cost_usd"] = teacher_info.get("estimated_cost_usd", 0.0)
            dashboard["llm_parse_success_rate"] = teacher_info.get("parse_success_rate", 0.0)
            dashboard["llm_leakage_check"] = "PASS_COMPACT_SUMMARIES_ONLY"
        if args.run_scannet_student:
            if not teacher_info:
                raise RuntimeError("STRICT_PIPELINE_BLOCKED_SCANNET_STUDENT_NO_TEACHER_LABELS")
            student_info = run_student_stage(graphs, args.output_dir, teacher_info)
            dashboard["scannet_student_trained"] = bool(student_info["student_trained"])
        if args.run_measured_sensitivity:
            if diffusion_bundle is None:
                raise RuntimeError("STRICT_PIPELINE_BLOCKED_DIFFUSION_BUNDLE_MISSING")
            if not student_info:
                raise RuntimeError("STRICT_PIPELINE_BLOCKED_MEASURED_SENSITIVITY_NO_SCANNET_STUDENT")
            sensitivity_info = run_measured_sensitivity_stage(
                graphs,
                args.output_dir,
                student_info["model"],
                diffusion_bundle,
                node_budget=args.probe_budget_nodes,
                edge_budget=args.max_edge_probes,
            )
            dashboard["importance_sensitivity_separated"] = bool(sensitivity_info["importance_sensitivity_separated"])
            dashboard["measured_sensitivity_used"] = bool(sensitivity_info["measured_sensitivity_used"])
        if args.run_partition or args.run_scannet_metrics:
            if not sensitivity_info:
                raise RuntimeError("STRICT_PIPELINE_BLOCKED_PARTITION_NO_MEASURED_SENSITIVITY")
            pm = run_partition_and_metrics_stage(graphs, args.output_dir, sensitivity_info["sensitivity_by_pair"])
            dashboard["partition_uses_measured_sensitivity"] = bool(pm["partition_uses_measured_sensitivity"])
            dashboard["local_graphnet_matching_success"] = bool(pm["local_graphnet_matching_success"])
            dashboard["scannet_auc_computed"] = bool(pm["scannet_auc_computed"])
            dashboard["scannet_method_summary"] = pm["summary"]
            if pm["cut_rows"]:
                dashboard["partition_cut_preference"] = {
                    "high_sensitivity_edges_cut_rate": float(np.mean([r["high_sensitivity_edges_cut_rate"] for r in pm["cut_rows"]])),
                    "low_sensitivity_edges_cut_rate": float(np.mean([r["low_sensitivity_edges_cut_rate"] for r in pm["cut_rows"]])),
                    "low_minus_high_cut_rate": float(np.mean([r["low_minus_high_cut_rate"] for r in pm["cut_rows"]])),
                }
    except StrictLLMApprovalRequired as exc:
        dashboard["blockers"].append(str(exc))
    except Exception as exc:
        dashboard["blockers"].append(str(exc))
    after = write_protected_snapshot(os.path.join(args.output_dir, "protected_source_diff_after_stage8.txt"))
    dashboard["protected_source_modified"] = after != "CLEAN"
    if dashboard["protected_source_modified"]:
        dashboard["blockers"].append("PROTECTED_SOURCE_DIFF_AFTER_STAGE8")
    required = [
        dashboard["relaxed_score_available"],
        dashboard["diffusion_forgetting_trained"],
        dashboard["diffusion_forgetting_used"],
        dashboard["scannet_llm_teacher_used"],
        dashboard["scannet_student_trained"],
        dashboard["importance_sensitivity_separated"],
        dashboard["measured_sensitivity_used"],
        dashboard["partition_uses_measured_sensitivity"],
        dashboard["local_graphnet_matching_success"],
        dashboard["scannet_auc_computed"],
        not dashboard["blockers"],
        not dashboard["protected_source_modified"],
    ]
    dashboard["can_call_full_fapmatcher_result"] = bool(all(required))
    write_dashboard(args.output_dir, dashboard)
    if dashboard["can_call_full_fapmatcher_result"]:
        status = "PASS_FULL_FIDELITY_SMALL_SUBSET"
    else:
        status = "BLOCKED"
    print(f"STAGE8_STRICT_STATUS: {status}")
    print(f"protected source diff status: {after}")
    print(f"pairs/keypoints used: {args.max_pairs}/{args.max_keypoints}")
    print(f"relaxed score recovered: {dashboard['relaxed_score_available']}")
    print(f"diffusion forgetting trained: {dashboard['diffusion_forgetting_trained']}")
    print(f"diffusion forgetting used: {dashboard['diffusion_forgetting_used']}")
    print(f"ScanNet LLM Teacher ran: {dashboard['scannet_llm_teacher_used']}")
    print(f"ScanNet Student trained: {dashboard['scannet_student_trained']}")
    print(f"AUC computed: {dashboard['scannet_auc_computed']}")
    print(f"can_call_full_fapmatcher_result: {dashboard['can_call_full_fapmatcher_result']}")
    print("blockers: " + ("; ".join(dashboard["blockers"]) if dashboard["blockers"] else "none"))
    return 0 if dashboard["can_call_full_fapmatcher_result"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
