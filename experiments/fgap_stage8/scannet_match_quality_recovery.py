from typing import Dict, List


def joint_partition_configs() -> List[Dict[str, object]]:
    return [
        {
            "candidate_reduction_target": 0.25,
            "max_subgraph_size": 128,
            "min_candidates_per_node": 12,
            "sensitivity_keep_weight": 2.0,
            "edge_sensitivity_keep_weight": 2.0,
            "patch_protect_weight": 0.25,
            "overlap_penalty_weight": 0.1,
            "preserve_top_sensitivity_edges": 0.30,
        },
        {
            "candidate_reduction_target": 0.50,
            "max_subgraph_size": 64,
            "min_candidates_per_node": 8,
            "sensitivity_keep_weight": 2.0,
            "edge_sensitivity_keep_weight": 2.0,
            "patch_protect_weight": 0.25,
            "overlap_penalty_weight": 0.1,
            "preserve_top_sensitivity_edges": 0.30,
        },
        {
            "candidate_reduction_target": 0.40,
            "max_subgraph_size": 128,
            "min_candidates_per_node": 12,
            "sensitivity_keep_weight": 4.0,
            "edge_sensitivity_keep_weight": 2.0,
            "patch_protect_weight": 0.5,
            "overlap_penalty_weight": 0.1,
            "preserve_top_sensitivity_edges": 0.50,
        },
        {
            "candidate_reduction_target": 0.65,
            "max_subgraph_size": 64,
            "min_candidates_per_node": 8,
            "sensitivity_keep_weight": 4.0,
            "edge_sensitivity_keep_weight": 4.0,
            "patch_protect_weight": 0.25,
            "overlap_penalty_weight": 0.25,
            "preserve_top_sensitivity_edges": 0.50,
        },
    ]


def select_auc_priority(rows):
    valid = [r for r in rows if r.get("valid_config") and float(r.get("Cand.Red.", 0.0)) >= 0.25]
    if not valid:
        valid = [r for r in rows if r.get("valid_config")]
    return max(valid, key=lambda r: (float(r["AUC@20"]), float(r["AUC@10"]), float(r["AUC@5"]), float(r["P"]), float(r["MS"])))


def select_balanced(rows):
    valid = [r for r in rows if r.get("valid_config") and float(r.get("Cand.Red.", 0.0)) >= 0.50]
    if not valid:
        valid = [r for r in rows if r.get("valid_config")]
    return max(valid, key=lambda r: (float(r["AUC@20"]), float(r["P"]) + float(r["MS"]), float(r["Cand.Red."])))
