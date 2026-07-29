import time
from typing import Dict, Sequence


def extract_local_subgraph(graph, node_indices0, node_indices1, edge_indices0=None, edge_indices1=None):
    return {
        "subgraph_id": 0,
        "source_indices": [int(x) for x in node_indices0],
        "target_indices": [int(x) for x in node_indices1],
        "edge_indices0": [] if edge_indices0 is None else [int(x) for x in edge_indices0],
        "edge_indices1": [] if edge_indices1 is None else [int(x) for x in edge_indices1],
    }


def run_local_gmatcher(adapter, graph, subgraph: Dict[str, object]) -> Dict[str, object]:
    start = time.perf_counter()
    source_indices = list(map(int, subgraph.get("source_indices", [])))
    target_indices = list(map(int, subgraph.get("target_indices", [])))
    if len(source_indices) < 2 or len(target_indices) < 2:
        return {
            "subgraph_id": int(subgraph.get("subgraph_id", 0)),
            "source_node_indices": source_indices,
            "target_node_indices": target_indices,
            "local_assignment": None,
            "local_score_map": None,
            "local_distribution": None,
            "protected_forward_called": False,
            "backend_shim_used": False,
            "original_solver_used": False,
            "fallback_solver_used": False,
            "runtime_sec": float(time.perf_counter() - start),
            "valid_local_result": False,
            "invalid_reason": "LOCAL_SUBGRAPH_TOO_SMALL",
            "raw_output": {},
        }
    try:
        out = adapter.solve_local_subgraph(graph, subgraph)
        meta = out.get("adapter_metadata", adapter.metadata_dict())
        return {
            "subgraph_id": int(subgraph.get("subgraph_id", 0)),
            "source_node_indices": source_indices,
            "target_node_indices": target_indices,
            "local_assignment": out.get("assignment"),
            "local_score_map": out.get("score_map"),
            "local_distribution": out.get("matching_distribution"),
            "protected_forward_called": bool(meta.get("protected_forward_called")),
            "backend_shim_used": bool(meta.get("backend_override_used")),
            "original_solver_used": bool(out.get("original_solver_used")),
            "fallback_solver_used": bool(out.get("fallback_solver_used")),
            "runtime_sec": float(time.perf_counter() - start),
            "valid_local_result": bool(out.get("original_solver_used")) and not bool(out.get("fallback_solver_used")) and out.get("assignment") is not None,
            "invalid_reason": "",
            "raw_output": out,
        }
    except Exception as exc:
        return {
            "subgraph_id": int(subgraph.get("subgraph_id", 0)),
            "source_node_indices": list(map(int, subgraph.get("source_indices", []))),
            "target_node_indices": list(map(int, subgraph.get("target_indices", []))),
            "local_assignment": None,
            "local_score_map": None,
            "local_distribution": None,
            "protected_forward_called": False,
            "backend_shim_used": False,
            "original_solver_used": False,
            "fallback_solver_used": False,
            "runtime_sec": float(time.perf_counter() - start),
            "valid_local_result": False,
            "invalid_reason": str(exc),
            "raw_output": {},
        }


def run_all_local_subgraphs(adapter, graph, subgraphs: Sequence[Dict[str, object]]) -> Dict[str, object]:
    local_results = [run_local_gmatcher(adapter, graph, subgraph) for subgraph in subgraphs]
    return {
        "local_results": local_results,
        "num_local_subgraphs_matched": len(local_results),
        "local_solver_used": adapter.metadata.solver_name,
        "active_local_subgraph_matching": any(r["valid_local_result"] for r in local_results),
    }


def run_local_subgraph_matching(adapter, graph, subgraphs: Sequence[Dict[str, object]], strict_method: bool = True) -> Dict[str, object]:
    return run_all_local_subgraphs(adapter, graph, subgraphs)
