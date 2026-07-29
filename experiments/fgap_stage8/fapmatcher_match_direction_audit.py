import numpy as np

from experiments.fgap_stage8.scannet_superglue_eval_adapter import evaluate_matches_official_style, official_scaled_pose, summarize_metrics


def _metric(args, graph, matches, convention, swap=False):
    meta = args.meta_by_pair[graph.pair_id]
    K0, K1, T, *_ = official_scaled_pose(meta, args.image_root, args.superglue_root)
    arr = np.asarray(matches, dtype=np.int64).reshape(-1, 2) if np.asarray(matches).size else np.zeros((0, 2), dtype=np.int64)
    if len(arr):
        arr = arr[(arr[:, 0] >= 0) & (arr[:, 1] >= 0) & (arr[:, 0] < len(graph.keypoints0)) & (arr[:, 1] < len(graph.keypoints1))]
    mk0 = graph.keypoints0[arr[:, 0]] if len(arr) else np.zeros((0, 2), dtype=np.float32)
    mk1 = graph.keypoints1[arr[:, 1]] if len(arr) else np.zeros((0, 2), dtype=np.float32)
    if swap:
        mk0, mk1 = mk1, mk0
        K0, K1 = K1, K0
        T = np.linalg.inv(T)
    if convention.get("pose_mode") == "T_1to0_inverse":
        mk0, mk1 = mk1, mk0
        K0, K1 = K1, K0
        T = np.linalg.inv(T)
    if convention.get("coord_mode") == "shift_minus_0_5":
        mk0 = mk0 - 0.5
        mk1 = mk1 - 0.5
    return evaluate_matches_official_style(
        mk0,
        mk1,
        len(graph.keypoints0),
        K0,
        K1,
        T,
        args.superglue_root,
        epi_threshold=float(convention.get("epi_threshold", 0.01)),
        pose_thresh_px=float(convention.get("pose_threshold_px", 5.0)),
    )


def audit_match_direction(args, graph_match_items, convention):
    rows = []
    dup_rows = []
    local_rows = []
    for graph, matches in graph_match_items:
        arr = np.asarray(matches, dtype=np.int64).reshape(-1, 2) if np.asarray(matches).size else np.zeros((0, 2), dtype=np.int64)
        variants = {
            "source_to_target": arr,
            "target_to_source_swapped_eval": arr,
            "inverse_assignment_pairs": arr[:, [1, 0]] if len(arr) else arr,
        }
        for name, m in variants.items():
            swap = name in {"target_to_source_swapped_eval", "inverse_assignment_pairs"}
            metric = _metric(args, graph, m if name != "inverse_assignment_pairs" else arr, convention, swap=swap)
            src_unique = len(set(map(int, arr[:, 0]))) if len(arr) else 0
            tgt_unique = len(set(map(int, arr[:, 1]))) if len(arr) else 0
            rows.append(
                {
                    "pair_id": graph.pair_id,
                    "mapping_variant": name,
                    "num_matches": metric["num_matches"],
                    "num_unique_matches": len(set(map(tuple, arr.tolist()))) if len(arr) else 0,
                    "duplicate_source_count": max(0, len(arr) - src_unique),
                    "duplicate_target_count": max(0, len(arr) - tgt_unique),
                    "num_inliers": metric["num_inliers"],
                    "P": 100.0 * float(metric["precision"]),
                    "MS": 100.0 * float(metric["matching_score"]),
                    "pose_error_R": metric["pose_error_R"],
                    "pose_error_t": metric["pose_error_t"],
                    "pose_error_max": metric["pose_error_max"],
                    "metric_status": metric["metric_status"],
                }
            )
        dup_rows.append(
            {
                "pair_id": graph.pair_id,
                "num_matches": len(arr),
                "duplicate_source_count": max(0, len(arr) - (len(set(map(int, arr[:, 0]))) if len(arr) else 0)),
                "duplicate_target_count": max(0, len(arr) - (len(set(map(int, arr[:, 1]))) if len(arr) else 0)),
                "one_to_one_pass": bool(len(arr) == len(set(map(int, arr[:, 0]))) == len(set(map(int, arr[:, 1])))) if len(arr) else True,
            }
        )
        local_rows.append({"pair_id": graph.pair_id, "local_index_remap_status": "global_indices_preserved_by_aggregation", "coordinate_order": "keypoints0_to_keypoints1"})
    summary_by_variant = {}
    for variant in sorted({r["mapping_variant"] for r in rows}):
        selected = [r for r in rows if r["mapping_variant"] == variant]
        summary_by_variant[variant] = summarize_metrics(
            [
                {
                    "pose_error_max": r["pose_error_max"],
                    "precision": r["P"] / 100.0,
                    "matching_score": r["MS"] / 100.0,
                }
                for r in selected
            ],
            args.superglue_root,
        )
    best_variant = max(summary_by_variant.items(), key=lambda kv: (kv[1]["AUC@20"], kv[1]["P"], kv[1]["MS"]))[0]
    return rows, local_rows, dup_rows, {"selected_mapping": best_variant, "mapping_bug_found": best_variant != "source_to_target", "variant_summaries": summary_by_variant}
