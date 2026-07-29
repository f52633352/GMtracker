from typing import Dict, List


def select_valid_pairs(best_pair_rows: List[Dict[str, object]], min_matches: int = 15, min_inliers: int = 8):
    candidates = []
    for row in best_pair_rows:
        num_matches = int(row.get("num_matches", 0))
        num_inliers = int(row.get("num_inliers", 0))
        pose_ok = row.get("metric_status") == "ok"
        valid = bool(num_matches >= min_matches and (num_inliers >= min_inliers or pose_ok))
        candidates.append(
            {
                "pair_id": row["pair_id"],
                "num_matches": num_matches,
                "num_inliers": num_inliers,
                "pose_estimation_succeeds": pose_ok,
                "valid_pair": valid,
                "invalid_reason": "" if valid else "INSUFFICIENT_MATCHES_INLIERS_OR_POSE_FAILURE",
            }
        )
    selected = [r["pair_id"] for r in candidates if r["valid_pair"]]
    return candidates, selected[:3], selected[:5]
