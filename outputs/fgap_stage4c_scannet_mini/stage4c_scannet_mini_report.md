# Stage 4C ScanNet-mini FGAP Image Matching

This is a small controlled ScanNet-mini image-pair experiment, not a full ScanNet benchmark.

Command: `python experiments\fgap_stage4\run_stage4c_scannet_mini.py --superglue_root external\SuperGluePretrainedNetwork --search_roots D:\coding\C . data datasets --max_pairs 20 --max_keypoints 128 --methods full_matching random_topk affinity_topk sensitivity_topk --k_values 2 --probe_budget_nodes 8 --require_actual_scannet --output_dir outputs\fgap_stage4c_scannet_mini`

Original GMTracker source files modified: no.

## Data

- Actual ScanNet source: SuperGlue ScanNet sample assets
- Image directory: `D:\coding\C\GMTracker\external\SuperGluePretrainedNetwork\assets\scannet_sample_images`
- Pair list: `D:\coding\C\GMTracker\external\SuperGluePretrainedNetwork\assets\scannet_sample_pairs_with_gt.txt`
- Valid ScanNet pairs selected: 15
- Pair list includes ground-truth geometry metadata: true

## SuperGlue

- Return code: 0
- Runtime seconds: 31.8431

## Result

- Pairs evaluated: 15
- Descriptors used: false
- Feature modes: coordinate_feature_fallback
- SuperGlue matches available as evaluation labels: true

| method | k | feature | sensitivity | pairs | candidate reduction | match retention | match accuracy | agreement with full |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| affinity_topk | 2 | coordinate_feature_fallback | affinity_topk | 15 | 0.9714 | 0.1835 | 0.0141 | 0.0500 |
| full_matching | 0 | coordinate_feature_fallback | exact_full | 15 | 0.0000 | 1.0000 | 0.0150 | 1.0000 |
| random_topk | 2 | coordinate_feature_fallback | random_topk | 15 | 0.9783 | 0.0122 | 0.0041 | 0.0081 |
| sensitivity_topk | 2 | coordinate_feature_fallback | approx_budgeted_sensitivity | 15 | 0.9706 | 0.2009 | 0.0204 | 0.0446 |

## Limitations

- The evaluation labels are SuperGlue matches, not full ScanNet benchmark ground truth.
- If `coordinate_feature_fallback` appears above, the SuperGlue output did not include descriptors, so the FGAP graph uses normalized keypoint-coordinate features.
- This does not train SuperPoint, SuperGlue, GMatcher, or FGAP.
- This result can only support a small supplementary ScanNet-mini sanity check.