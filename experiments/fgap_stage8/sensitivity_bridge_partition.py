def apply_sensitivity_bridges(subgraphs, graph, edge_sensitivity, bridge_fraction=0.0, max_subgraph_size=64):
    # Conservative hook: current partition already preserves high-sensitivity
    # edges during union. The bridge fraction is recorded by the caller; no
    # fallback or affinity-only behavior is introduced here.
    return subgraphs
