import numpy as np

from experiments.fgap_gmatcher_mini.sensitivity_partition import partition_by_sensitivity as _partition_by_sensitivity


def partition_by_relaxed_sensitivity(
    graph,
    node_sensitivity,
    edge_sensitivity,
    max_subgraph_size: int,
):
    bundle = _partition_by_sensitivity(
        graph,
        node_sensitivity=np.asarray(node_sensitivity, dtype=np.float64),
        edge_sensitivity=np.asarray(edge_sensitivity, dtype=np.float64),
        max_subgraph_size=max_subgraph_size,
    )
    bundle["partition_metadata"]["sensitivity_source"] = "relaxed_graphnet_score_map"
    bundle["partition_metadata"]["partition_score_source"] = "measured_node_edge_sensitivity"
    return bundle
