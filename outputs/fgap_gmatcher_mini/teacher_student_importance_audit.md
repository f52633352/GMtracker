# Teacher / Student Importance Audit

- teacher labels found: True
- teacher label count: 20
- node student found: True
- edge student found: True
- strategy student found: True
- student status: STUDENT_SCHEMA_MISMATCH
- safe ScanNet feature adapter exists: False
- Student predictions valid on ScanNet graph features: False

## Expected Node Feature Schema

case_id, side, side_id, node_index, node_index_norm, top1_affinity, top2_affinity, affinity_margin, degree_in_candidate_graph, low_margin_flag, motion_risk_flag, n_src, n_tgt, candidate_before, component_count, singleton_ratio, rectangular_component_ratio, max_component_size, mean_graph_margin, min_graph_margin, std_graph_margin, low_margin_count, mean_iou, min_iou, low_iou_count, y_proxy_risk, y_llm_probe, y_node_soft

## ScanNet Graph Feature Schema

node_index_norm, top1_affinity, top2_affinity, affinity_margin, degree_in_candidate_graph, n_src, n_tgt

## Status

Student checkpoint exists, but Stage7B schema is MOT-specific and is not safely applied to ScanNet graph features in strict mode.
