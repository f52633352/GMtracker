# Final Stage 6 3DMatch-mini Report

This is a controlled 3DMatch-mini experiment, not a full 3DMatch benchmark.

Command: `python experiments\fgap_stage6\run_stage6_3dmatch_all.py --search_roots D:\coding\C . data datasets external --max_pairs 10 --max_points 256 --methods full_matching random_topk affinity_topk sensitivity_topk --k_values 1 2 3 --probe_budget_values 4 8 --use_budgeted_sensitivity --probe_budget_nodes 8 --output_dir outputs\fgap_stage6_3dmatch_all`

## Detected Data

- Actual 3DMatch data used: true
- Scenes detected: 8
- Pairs evaluated: 10
- Feature mode: descriptor_official_3dmatch
- GT transforms/correspondences available: true

## Methods

- full_matching, random_topk, affinity_topk, sensitivity_topk

## Main Results

- Candidate reduction range: [0.9861953735351563, 0.9892471313476563]
- Sensitivity vs random retention delta: 0.06000144496015494
- Sensitivity vs random accuracy delta: 0.015044909827720023
- No NaN/Inf: true

## Ablation

- Ran: true
- Best sensitivity by retention: {'max_points': 128, 'k': 3, 'probe_budget_nodes': 4, 'method': 'sensitivity_topk', 'num_pairs': 10, 'candidate_reduction': 0.96082763671875, 'correspondence_retention': 0.12232370095440086, 'match_accuracy': 0.026785714285714284, 'candidate_gt_retention': 0.11969111969111969, 'agreement_with_full': 0.172437369106443, 'inlier_ratio': 0.07560961929816187, 'runtime_ms': 3.8781200302764773, 'has_nan': False, 'has_inf': False}
- Best sensitivity by accuracy: {'max_points': 128, 'k': 3, 'probe_budget_nodes': 4, 'method': 'sensitivity_topk', 'num_pairs': 10, 'candidate_reduction': 0.96082763671875, 'correspondence_retention': 0.12232370095440086, 'match_accuracy': 0.026785714285714284, 'candidate_gt_retention': 0.11969111969111969, 'agreement_with_full': 0.172437369106443, 'inlier_ratio': 0.07560961929816187, 'runtime_ms': 3.8781200302764773, 'has_nan': False, 'has_inf': False}

## Registration Metric

- Ran: true
- Summary: {'affinity_topk': {'pairs': 10, 'mean_rotation_error_deg': 16.025451395437116, 'mean_translation_error_m': 0.36240962186307135, 'mean_inlier_ratio': 0.09548970720577886, 'registration_recall': 0.4}, 'full_matching': {'pairs': 10, 'mean_rotation_error_deg': 30.587347999145173, 'mean_translation_error_m': 0.6913935064819187, 'mean_inlier_ratio': 0.0828125, 'registration_recall': 0.2}, 'sensitivity_topk': {'pairs': 10, 'mean_rotation_error_deg': 14.332890220966883, 'mean_translation_error_m': 0.3701568503522013, 'mean_inlier_ratio': 0.09329134585218471, 'registration_recall': 0.4}}

## Runtime

- Total runtime seconds: 6.8157

## Limitations

- This uses a local mini subset and prepared smoke pairs.
- It does not train or reproduce GeoTransformer.
- It does not run the full 3DMatch benchmark.
- Registration-style metrics are diagnostic only and not official benchmark metrics.

## Usability

- Usable as 3DMatch-mini evidence: true

## Caveat

- controlled 3DMatch-mini, not full benchmark.