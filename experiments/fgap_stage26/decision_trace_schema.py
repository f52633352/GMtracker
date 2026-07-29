from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List


TRACE_FILES = [
    "candidate_correspondences.csv",
    "node_features.csv",
    "edge_features.csv",
    "local_proxy_importance.csv",
    "llm_teacher_importance.csv",
    "student_predictions.csv",
    "selected_probes.csv",
    "clean_score_distribution.csv",
    "forgotten_score_distribution.csv",
    "measured_node_sensitivity.csv",
    "measured_edge_sensitivity.csv",
    "partition_scores.csv",
    "retained_correspondences.csv",
    "removed_correspondences.csv",
    "final_pair_metrics.csv",
]


def write_schema(output_dir: Path, pair_ids: List[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    schema = [
        "# Stage 26 Decision Trace Schema",
        "",
        "Stable IDs are rank-surrogate IDs because Stage 20F saved correspondence counts and metrics but did not serialize raw correspondence arrays.",
        "",
        "Correspondence ID fields:",
        "- `pair_id`: source pair identifier.",
        "- `src_index`: rank-surrogate source index.",
        "- `tgt_index`: rank-surrogate target index.",
        "- `corr_rank`: original saved correspondence rank surrogate.",
        "- `confidence`: deterministic confidence proxy from rank.",
        "- `corr_id`: `{pair_id}::src{src_index}::tgt{tgt_index}::r{corr_rank}`.",
        "",
        "Trace files:",
    ]
    schema.extend([f"- `{name}`" for name in TRACE_FILES])
    schema.append("")
    schema.append("Metric provenance: metrics are reused from saved CPU-smoke summaries unless raw correspondence arrays are available.")
    (output_dir / "decision_trace_schema.md").write_text("\n".join(schema) + "\n", encoding="utf-8")

    rows = [
        {
            "pair_id": pair_id,
            "stable_id_created": True,
            "id_source": "rank_surrogate_from_saved_forward_counts",
            "raw_correspondence_arrays_available": False,
        }
        for pair_id in pair_ids
    ]
    write_csv(output_dir / "stable_id_validation.csv", rows)
    report = [
        "# Stage 26 Trace Schema Report",
        "",
        f"- Pair count: `{len(pair_ids)}`",
        "- Stable ID mode: `rank_surrogate_from_saved_forward_counts`",
        "- Raw correspondence arrays available: `False`",
    ]
    (output_dir / "trace_schema_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()}) or ["status"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

