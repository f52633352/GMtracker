from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import numpy as np


def create_stable_ids(raw_dir: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_validation: List[Dict[str, object]] = []
    for npz_path in sorted(raw_dir.glob("*.npz")):
        data = np.load(npz_path, allow_pickle=False)
        pair_id = str(data["pair_id"])
        src_idx = data["raw_correspondence_src_indices"].astype(np.int64)
        ref_idx = data["raw_correspondence_ref_indices"].astype(np.int64)
        scores = data["raw_correspondence_scores"].astype(float)
        ranks = data["raw_correspondence_rank"].astype(np.int64)
        rows = []
        seen = {}
        dup_rows = []
        for i, (s, r, score, rank) in enumerate(zip(src_idx, ref_idx, scores, ranks)):
            base_id = f"{pair_id}|{int(s)}|{int(r)}"
            count = seen.get(base_id, 0)
            seen[base_id] = count + 1
            stable_id = base_id if count == 0 else f"{base_id}|dup{count}"
            if count:
                dup_rows.append({"pair_id": pair_id, "base_id": base_id, "duplicate_index": count, "stable_id": stable_id})
            rows.append(
                {
                    "pair_id": pair_id,
                    "corr_position": i,
                    "src_index": int(s),
                    "ref_index": int(r),
                    "stable_id": stable_id,
                    "base_id": base_id,
                    "score": float(score),
                    "rank": int(rank),
                }
            )
        pair_dir = output_dir / safe_name(pair_id)
        write_csv(pair_dir / "candidate_correspondences.csv", rows)
        write_csv(pair_dir / "stable_id_mapping.csv", rows)
        write_csv(pair_dir / "duplicate_id_check.csv", dup_rows or [{"pair_id": pair_id, "duplicates": 0}])
        write_csv(pair_dir / "score_distribution.csv", score_summary(pair_id, scores))
        valid = bool((src_idx >= 0).all() and (ref_idx >= 0).all() and np.isfinite(scores).all())
        all_validation.append(
            {
                "pair_id": pair_id,
                "candidate_count": len(rows),
                "stable_ids_created": len(rows),
                "duplicates": len(dup_rows),
                "valid_indices_and_scores": valid,
            }
        )
    write_csv(output_dir / "stable_id_validation.csv", all_validation)
    report = [
        "# Stage 27 Stable Correspondence IDs",
        "",
        f"- Pair count: `{len(all_validation)}`",
        f"- All valid: `{all(row['valid_indices_and_scores'] for row in all_validation) if all_validation else False}`",
        "- Stable ID format: `pair_id|src_index|ref_index`, with deterministic duplicate suffixes if needed.",
    ]
    (output_dir / "stable_correspondence_id_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"real_stable_ids_created": bool(all_validation) and all(row["valid_indices_and_scores"] for row in all_validation)}


def score_summary(pair_id: str, scores: np.ndarray) -> List[Dict[str, object]]:
    return [
        {
            "pair_id": pair_id,
            "count": int(scores.shape[0]),
            "min": float(np.min(scores)) if scores.size else 0.0,
            "max": float(np.max(scores)) if scores.size else 0.0,
            "mean": float(np.mean(scores)) if scores.size else 0.0,
            "std": float(np.std(scores)) if scores.size else 0.0,
        }
    ]


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in text)


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or ["status"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

