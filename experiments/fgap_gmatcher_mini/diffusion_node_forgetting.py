import numpy as np


DIFFUSION_MISSING = "DIFFUSION_NODE_FORGETTING_MISSING"
ABLATION_INVALID = "ABLATION_ONLY_INVALID_FOR_FULL_METHOD"
COUNTERFACTUAL_ACTIVE = "COUNTERFACTUAL_NODE_FORGETTING_ACTIVE"


def _safe_l2(x):
    arr = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(arr)
    if n < 1e-12:
        return arr
    return arr / n


def audit_counterfactual_generator(diffusion_model=None, descriptor_pool=None):
    pool_ok = descriptor_pool is not None and len(descriptor_pool) > 1
    return {
        "diffusion_model_available": diffusion_model is not None,
        "descriptor_manifold_available": bool(pool_ok),
        "status": "DIFFUSION_MODEL_ACTIVE" if diffusion_model is not None else (COUNTERFACTUAL_ACTIVE if pool_ok else DIFFUSION_MISSING),
    }


def generate_counterfactual_node_embedding(
    embedding,
    node_context,
    descriptor_pool,
    mode="auto",
    diffusion_model=None,
    config=None,
):
    emb = _safe_l2(embedding)
    if diffusion_model is not None:
        out = _safe_l2(diffusion_model.generate(emb, node_context=node_context, config=config))
        return {
            "embedding": out,
            "status": "DIFFUSION_MODEL_ACTIVE",
            "diffusion_model_used": True,
            "counterfactual_generator_used": True,
            "replacement_source_index": -1,
            "similarity_to_original": float(np.dot(emb, out)),
            "similarity_to_replacement_source": float(np.dot(emb, out)),
            "identity_shift_score": float(max(0.0, 1.0 - np.dot(emb, out))),
            "valid_for_full_method": True,
            "invalid_reason": "",
        }
    pool = np.asarray(descriptor_pool, dtype=np.float64)
    if pool.ndim != 2 or len(pool) <= 1:
        raise RuntimeError(DIFFUSION_MISSING)
    pool_norm = pool / np.maximum(np.linalg.norm(pool, axis=1, keepdims=True), 1e-12)
    sims = pool_norm @ emb
    # Pick a real descriptor that is close enough to stay on the descriptor manifold
    # but not so close that it is likely the identical node.
    order = np.argsort(-sims, kind="mergesort")
    chosen = None
    for idx in order:
        if sims[int(idx)] < 0.985:
            chosen = int(idx)
            break
    if chosen is None:
        chosen = int(order[-1])
    repl = _safe_l2(pool_norm[chosen])
    sim = float(np.dot(emb, repl))
    return {
        "embedding": repl.astype(np.float32),
        "status": COUNTERFACTUAL_ACTIVE,
        "diffusion_model_used": False,
        "counterfactual_generator_used": True,
        "replacement_source_index": chosen,
        "similarity_to_original": sim,
        "similarity_to_replacement_source": sim,
        "identity_shift_score": float(max(0.0, 1.0 - sim)),
        "valid_for_full_method": True,
        "invalid_reason": "",
    }


def apply_node_forgetting(graph, node_id, graph_side, counterfactual_embedding):
    desc0 = np.asarray(graph.descriptors0, dtype=np.float32).copy()
    desc1 = np.asarray(graph.descriptors1, dtype=np.float32).copy()
    node_id = int(node_id)
    if graph_side == "src":
        desc0[node_id] = _safe_l2(counterfactual_embedding).astype(np.float32)
    elif graph_side == "tgt":
        desc1[node_id] = _safe_l2(counterfactual_embedding).astype(np.float32)
    else:
        raise ValueError(f"unknown graph_side: {graph_side}")
    from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import ScanNetGraph

    return ScanNetGraph(
        graph.keypoints0,
        graph.keypoints1,
        desc0,
        desc1,
        image0=graph.image0,
        image1=graph.image1,
        K0=graph.K0,
        K1=graph.K1,
        T_0to1=graph.T_0to1,
        pair_id=f"{graph.pair_id}_forget_node_{graph_side}_{node_id}",
        edge_k=graph.edge_k,
        edges0=graph.edges0,
        edges1=graph.edges1,
    )


def ablation_node_forgetting(embedding, embeddings=None, mode="zero"):
    arr = np.asarray(embedding, dtype=np.float64)
    if mode == "zero":
        out = np.zeros_like(arr)
    elif mode == "mean":
        if embeddings is None:
            raise ValueError("mean ablation requires embeddings")
        out = np.mean(np.asarray(embeddings, dtype=np.float64), axis=0)
    elif mode == "gaussian_noise":
        out = arr + np.random.RandomState(0).normal(scale=0.01, size=arr.shape)
    else:
        raise ValueError(f"Unknown ablation node forgetting mode: {mode}")
    return {"embedding": out, "status": ABLATION_INVALID, "diffusion_model_used": False}
