from typing import Dict, List


def stage8k_config_grid() -> List[Dict[str, object]]:
    configs: List[Dict[str, object]] = []
    # Stage 1: candidate retention / subgraph size.
    for target in [0.25, 0.40, 0.50, 0.65, 0.75, 0.875]:
        for max_size in [16, 32, 64, 128]:
            configs.append(
                {
                    "candidate_reduction_target": target,
                    "max_subgraph_size": max_size,
                    "min_candidates_per_node": 4,
                    "sensitivity_keep_weight": 1.0,
                    "edge_sensitivity_keep_weight": 1.0,
                    "patch_protect_weight": 0.0,
                    "overlap_penalty_weight": 0.0,
                    "preserve_top_sensitivity_edges": 0.20,
                }
            )
    # Stage 2: candidates per node.
    for min_cand in [2, 4, 6, 8, 12]:
        configs.append(
            {
                "candidate_reduction_target": 0.40,
                "max_subgraph_size": 128,
                "min_candidates_per_node": min_cand,
                "sensitivity_keep_weight": 1.0,
                "edge_sensitivity_keep_weight": 1.0,
                "patch_protect_weight": 0.0,
                "overlap_penalty_weight": 0.0,
                "preserve_top_sensitivity_edges": 0.20,
            }
        )
    # Stage 3: sensitivity weights / preservation gates.
    for sw in [0.5, 1.0, 2.0, 4.0, 8.0]:
        for ew in [0.5, 1.0, 2.0, 4.0]:
            for gate in [0.10, 0.20, 0.30, 0.50]:
                configs.append(
                    {
                        "candidate_reduction_target": 0.40,
                        "max_subgraph_size": 128,
                        "min_candidates_per_node": 8,
                        "sensitivity_keep_weight": sw,
                        "edge_sensitivity_keep_weight": ew,
                        "patch_protect_weight": 0.0,
                        "overlap_penalty_weight": 0.0,
                        "preserve_top_sensitivity_edges": gate,
                    }
                )
    # Stage 4: patch weights.
    for pp in [0.0, 0.25, 0.5, 1.0]:
        for op in [0.0, 0.1, 0.25]:
            configs.append(
                {
                    "candidate_reduction_target": 0.40,
                    "max_subgraph_size": 128,
                    "min_candidates_per_node": 8,
                    "sensitivity_keep_weight": 4.0,
                    "edge_sensitivity_keep_weight": 2.0,
                    "patch_protect_weight": pp,
                    "overlap_penalty_weight": op,
                    "preserve_top_sensitivity_edges": 0.30,
                }
            )
    dedup = []
    seen = set()
    for cfg in configs:
        key = tuple(cfg[k] for k in sorted(cfg))
        if key not in seen:
            seen.add(key)
            dedup.append(cfg)
    return dedup


def select_auc_priority(rows):
    valid = [r for r in rows if r.get("valid_config") and float(r.get("Cand.Red.", 0)) >= 0.25]
    return max(valid, key=lambda r: (float(r["AUC@20"]), float(r["AUC@10"]), float(r["AUC@5"]), float(r["P"]), float(r["MS"])))


def select_balanced(rows):
    valid = [r for r in rows if r.get("valid_config") and float(r.get("Cand.Red.", 0)) >= 0.50]
    if not valid:
        valid = [r for r in rows if r.get("valid_config")]
    return max(valid, key=lambda r: (float(r["AUC@20"]), float(r["P"]) + float(r["MS"]), float(r["Cand.Red."])))
