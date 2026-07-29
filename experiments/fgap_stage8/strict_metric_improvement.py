from typing import Dict, Iterable, List, Tuple

import numpy as np


def parse_float_list(values: Iterable[str]) -> List[float]:
    return [float(v) for v in values]


def parse_int_list(values: Iterable[str]) -> List[int]:
    return [int(v) for v in values]


def staged_config_grid(args) -> List[Dict[str, object]]:
    targets = parse_float_list(args.candidate_reduction_targets)
    max_sizes = parse_int_list(args.max_subgraph_sizes)
    min_cands = parse_int_list(args.min_candidates_per_node)
    sens = parse_float_list(args.sensitivity_keep_weights)
    edge = parse_float_list(args.edge_sensitivity_keep_weights)
    patch = parse_float_list(args.patch_protect_weights)
    overlap = parse_float_list(args.overlap_penalty_weights)
    gates = parse_float_list(args.preserve_top_sensitivity_edges)

    configs: List[Dict[str, object]] = []

    # Stage 1: coverage/compression behavior.
    for target in targets:
        for max_size in max_sizes:
            configs.append(
                {
                    "candidate_reduction_target": target,
                    "max_subgraph_size": max_size,
                    "min_candidates_per_node": min_cands[0],
                    "sensitivity_keep_weight": 1.0,
                    "edge_sensitivity_keep_weight": 1.0,
                    "patch_protect_weight": 0.0,
                    "overlap_penalty_weight": 0.0,
                    "preserve_top_sensitivity_edges": gates[0],
                }
            )

    # Stage 2: preserve more candidates per node around useful compression.
    for min_cand in min_cands:
        configs.append(
            {
                "candidate_reduction_target": 0.65,
                "max_subgraph_size": max(max_sizes),
                "min_candidates_per_node": min_cand,
                "sensitivity_keep_weight": 1.0,
                "edge_sensitivity_keep_weight": 1.0,
                "patch_protect_weight": 0.0,
                "overlap_penalty_weight": 0.0,
                "preserve_top_sensitivity_edges": gates[0],
            }
        )

    # Stage 3: sensitivity and gate weights.
    for s in sens:
        for e in edge[:2]:
            configs.append(
                {
                    "candidate_reduction_target": 0.65,
                    "max_subgraph_size": max(max_sizes),
                    "min_candidates_per_node": max(min_cands),
                    "sensitivity_keep_weight": s,
                    "edge_sensitivity_keep_weight": e,
                    "patch_protect_weight": patch[0],
                    "overlap_penalty_weight": overlap[0],
                    "preserve_top_sensitivity_edges": gates[-1],
                }
            )

    # Stage 4: patch weights are recorded and tested without disabling any core
    # full-fidelity component.
    for p in patch:
        for o in overlap[:2]:
            configs.append(
                {
                    "candidate_reduction_target": 0.65,
                    "max_subgraph_size": max(max_sizes),
                    "min_candidates_per_node": max(min_cands),
                    "sensitivity_keep_weight": max(sens),
                    "edge_sensitivity_keep_weight": max(edge),
                    "patch_protect_weight": p,
                    "overlap_penalty_weight": o,
                    "preserve_top_sensitivity_edges": gates[-1],
                }
            )

    dedup = []
    seen: set[Tuple[object, ...]] = set()
    for cfg in configs:
        key = tuple(cfg[k] for k in sorted(cfg))
        if key not in seen:
            seen.add(key)
            dedup.append(cfg)
    return dedup


def select_best_config(rows: List[Dict[str, object]]) -> Dict[str, object]:
    valid = [r for r in rows if bool(r.get("valid_config")) and float(r.get("Cand.Red.", 0.0)) >= 0.50]
    if not valid:
        valid = [r for r in rows if bool(r.get("valid_config"))]
    if not valid:
        return {}

    def key(row):
        auc20 = float(row.get("AUC@20", 0.0))
        p = float(row.get("P", 0.0))
        ms = float(row.get("MS", 0.0))
        cand = float(row.get("Cand.Red.", 0.0))
        cut = float(row.get("low_minus_high_cut_rate", 0.0))
        return (auc20, p, ms, cand >= 0.50, cut, -abs(cand - 0.65))

    return max(valid, key=key)


def mean_or_zero(values):
    vals = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else 0.0
