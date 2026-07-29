from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from experiments.fgap_stage8.pose_aware_partition import spatial_coverage
from experiments.fgap_stage8.scannet_affinity_recalibration import descriptor_cosine_matrix, superglue_prior_matrix


def _as_pair_set(matches: Sequence[Sequence[int]]) -> set:
    return {(int(i), int(j)) for i, j in np.asarray(matches, dtype=np.int64).reshape(-1, 2) if int(i) >= 0 and int(j) >= 0}


def match_overlap_with_superglue(graph, matches, superglue_npz_dir: str) -> Dict[str, object]:
    sg, _ = superglue_prior_matrix(graph, superglue_npz_dir)
    sg_pairs = {(int(i), int(j)) for i, j in np.argwhere(sg > 0.0)}
    match_pairs = _as_pair_set(matches)
    overlap = match_pairs & sg_pairs
    return {
        "pair_id": graph.pair_id,
        "num_graphnet_matches": len(match_pairs),
        "num_superglue_pairs_in_graph": len(sg_pairs),
        "overlap_count": len(overlap),
        "overlap_rate_with_superglue": float(len(overlap) / max(1, len(match_pairs))),
        "superglue_recall_from_graphnet": float(len(overlap) / max(1, len(sg_pairs))),
    }


def selected_match_rank(graph, matches, superglue_npz_dir: str) -> List[Dict[str, object]]:
    desc = descriptor_cosine_matrix(graph)
    sg, _ = superglue_prior_matrix(graph, superglue_npz_dir)
    rows = []
    for i, j in np.asarray(matches, dtype=np.int64).reshape(-1, 2):
        i, j = int(i), int(j)
        if i < 0 or j < 0 or i >= desc.shape[0] or j >= desc.shape[1]:
            continue
        row_rank = int(np.where(np.argsort(-desc[i], kind="mergesort") == j)[0][0]) + 1
        col_rank = int(np.where(np.argsort(-desc[:, j], kind="mergesort") == i)[0][0]) + 1
        rows.append(
            {
                "pair_id": graph.pair_id,
                "src_idx": i,
                "tgt_idx": j,
                "descriptor_cosine": float(desc[i, j]),
                "descriptor_row_rank": row_rank,
                "descriptor_col_rank": col_rank,
                "superglue_confidence": float(sg[i, j]),
                "is_superglue_pair": bool(sg[i, j] > 0.0),
            }
        )
    return rows


def graphnet_failure_diagnostics(graph, matches, metric: Dict[str, object], superglue_npz_dir: str) -> Dict[str, object]:
    overlap = match_overlap_with_superglue(graph, matches, superglue_npz_dir)
    ranks = selected_match_rank(graph, matches, superglue_npz_dir)
    cov = spatial_coverage(matches, graph.keypoints0, graph.keypoints1)
    return {
        **overlap,
        "num_inliers": int(metric.get("num_inliers", 0)),
        "precision": float(metric.get("precision", 0.0)),
        "matching_score": float(metric.get("matching_score", 0.0)),
        "pose_error_max": float(metric.get("pose_error_max", float("inf"))),
        "mean_descriptor_cosine": float(np.mean([r["descriptor_cosine"] for r in ranks])) if ranks else 0.0,
        "mean_superglue_confidence": float(np.mean([r["superglue_confidence"] for r in ranks])) if ranks else 0.0,
        "quadrants0": cov["quadrants0"],
        "quadrants1": cov["quadrants1"],
        "hull_area_proxy0": cov["hull_area_proxy0"],
        "hull_area_proxy1": cov["hull_area_proxy1"],
    }


def summarize_diagnostics(rows: Iterable[Dict[str, object]]) -> Dict[str, object]:
    rows = list(rows)
    return {
        "num_pairs": len(rows),
        "mean_overlap_rate_with_superglue": float(np.mean([float(r["overlap_rate_with_superglue"]) for r in rows])) if rows else 0.0,
        "mean_superglue_recall_from_graphnet": float(np.mean([float(r["superglue_recall_from_graphnet"]) for r in rows])) if rows else 0.0,
        "mean_descriptor_cosine": float(np.mean([float(r["mean_descriptor_cosine"]) for r in rows])) if rows else 0.0,
        "mean_superglue_confidence": float(np.mean([float(r["mean_superglue_confidence"]) for r in rows])) if rows else 0.0,
        "mean_precision": float(np.mean([float(r["precision"]) for r in rows])) if rows else 0.0,
        "mean_matching_score": float(np.mean([float(r["matching_score"]) for r in rows])) if rows else 0.0,
    }
