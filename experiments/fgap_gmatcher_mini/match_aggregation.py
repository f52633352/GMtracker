from typing import Dict, Sequence


def aggregate_local_matches(local_results: Sequence[Dict[str, object]]) -> Dict[str, object]:
    return aggregate_local_matches_with_policy(local_results, conflict_policy="score_margin")


def aggregate_partition_matches(local_results: Sequence[Dict[str, object]], conflict_policy: str = "score_margin_or_sensitivity") -> Dict[str, object]:
    return aggregate_local_matches_with_policy(local_results, conflict_policy=conflict_policy)


def aggregate_local_matches_with_policy(local_results: Sequence[Dict[str, object]], conflict_policy: str = "score_margin") -> Dict[str, object]:
    chosen = {}
    used_targets = {}
    conflict_count = 0
    valid_results = [r for r in local_results if r.get("valid_local_result")]
    for sid, result in enumerate(valid_results):
        src_indices = list(map(int, result.get("source_node_indices", [])))
        tgt_indices = list(map(int, result.get("target_node_indices", [])))
        assignment = result.get("local_assignment")
        if assignment is None:
            continue
        for local_src, local_tgt in assignment:
            if int(local_src) >= len(src_indices) or int(local_tgt) >= len(tgt_indices):
                continue
            key = src_indices[int(local_src)]
            val = tgt_indices[int(local_tgt)]
            candidate = {
                "tgt": val,
                "subgraph_id": int(result.get("subgraph_id", sid)),
                "priority": float(result.get("mean_internal_edge_sensitivity", 0.0)) - float(result.get("mean_boundary_edge_sensitivity", 0.0) or 0.0),
            }
            source_conflict = key in chosen and chosen[key]["tgt"] != val
            target_conflict = val in used_targets and used_targets[val] != key
            if source_conflict or target_conflict:
                conflict_count += 1
                incumbent_src = key if source_conflict else used_targets.get(val)
                incumbent = chosen.get(incumbent_src, {"priority": float("-inf")})
                if candidate["priority"] > incumbent.get("priority", float("-inf")):
                    if incumbent_src in chosen:
                        old_tgt = chosen[incumbent_src]["tgt"]
                        used_targets.pop(old_tgt, None)
                        chosen.pop(incumbent_src, None)
                    chosen[key] = candidate
                    used_targets[val] = key
                continue
            chosen[key] = candidate
            used_targets[val] = key
    assignments = [(src, item["tgt"]) for src, item in sorted(chosen.items())]
    def _assignment_len(result):
        value = result.get("local_assignment")
        return 0 if value is None else len(value)

    return {
        "num_local_results": int(len(local_results)),
        "num_valid_local_results": int(len(valid_results)),
        "num_local_matches_total": int(sum(_assignment_len(r) for r in valid_results)),
        "num_global_matches_after_aggregation": int(len(assignments)),
        "assignments": assignments,
        "match_sources": chosen,
        "global_score_map_if_available": None,
        "global_aggregation_method": conflict_policy,
        "conflict_count": int(conflict_count),
        "conflict_resolution_method": conflict_policy,
        "aggregation_valid": bool(valid_results),
    }
