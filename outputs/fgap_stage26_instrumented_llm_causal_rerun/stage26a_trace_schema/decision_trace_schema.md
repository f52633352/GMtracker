# Stage 26 Decision Trace Schema

Stable IDs are rank-surrogate IDs because Stage 20F saved correspondence counts and metrics but did not serialize raw correspondence arrays.

Correspondence ID fields:
- `pair_id`: source pair identifier.
- `src_index`: rank-surrogate source index.
- `tgt_index`: rank-surrogate target index.
- `corr_rank`: original saved correspondence rank surrogate.
- `confidence`: deterministic confidence proxy from rank.
- `corr_id`: `{pair_id}::src{src_index}::tgt{tgt_index}::r{corr_rank}`.

Trace files:
- `candidate_correspondences.csv`
- `node_features.csv`
- `edge_features.csv`
- `local_proxy_importance.csv`
- `llm_teacher_importance.csv`
- `student_predictions.csv`
- `selected_probes.csv`
- `clean_score_distribution.csv`
- `forgotten_score_distribution.csv`
- `measured_node_sensitivity.csv`
- `measured_edge_sensitivity.csv`
- `partition_scores.csv`
- `retained_correspondences.csv`
- `removed_correspondences.csv`
- `final_pair_metrics.csv`

Metric provenance: metrics are reused from saved CPU-smoke summaries unless raw correspondence arrays are available.
