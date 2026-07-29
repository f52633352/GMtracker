from typing import Dict, Tuple

import numpy as np


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def make_synthetic_case(
    n: int = 4,
    feature_dim: int = 512,
    seed: int = 0,
    mode: str = "easy",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    if feature_dim != 512:
        raise ValueError("Stage 1A synthetic smoke uses feature_dim=512 to match GraphNet.cross_graph.")
    if mode not in {"easy", "ambiguous"}:
        raise ValueError(f"Unknown synthetic mode: {mode}")

    rng = np.random.RandomState(seed)
    latent = rng.normal(0.0, 1.0, size=(n, feature_dim)).astype(np.float32)

    if mode == "ambiguous" and n >= 2:
        cluster_center = rng.normal(0.0, 1.0, size=(1, feature_dim)).astype(np.float32)
        latent[0:2] = cluster_center + 0.15 * rng.normal(0.0, 1.0, size=(2, feature_dim)).astype(np.float32)

    latent = _l2_normalize(latent).astype(np.float32)
    src_noise = 0.01 if mode == "easy" else 0.04
    tgt_noise = 0.01 if mode == "easy" else 0.04
    src_features = latent + src_noise * rng.normal(0.0, 1.0, size=(n, feature_dim)).astype(np.float32)

    src_to_tgt = rng.permutation(n)
    tgt_features = np.zeros_like(src_features)
    for src_idx, tgt_idx in enumerate(src_to_tgt):
        tgt_features[tgt_idx] = latent[src_idx] + tgt_noise * rng.normal(0.0, 1.0, size=(feature_dim,)).astype(np.float32)

    src_features = _l2_normalize(src_features).astype(np.float32)
    tgt_features = _l2_normalize(tgt_features).astype(np.float32)
    metadata = {
        "seed": seed,
        "mode": mode,
        "n": n,
        "feature_dim": feature_dim,
        "noise_std_src": src_noise,
        "noise_std_tgt": tgt_noise,
        "gt_perm_orientation": "src_index_to_tgt_index",
    }
    return src_features, tgt_features, src_to_tgt.astype(np.int64), metadata

