# Stage 4B-mini SuperGlue Image-Pair FGAP

This is a small controlled image-pair experiment, not a ScanNet benchmark.

Command: `python experiments\fgap_stage4\run_stage4b_superglue_mini.py --superglue_root external\SuperGluePretrainedNetwork --search_roots D:\coding\C\MOT17\train . data datasets --max_pairs 20 --max_keypoints 128 --methods full_matching random_topk affinity_topk sensitivity_topk --k_values 2 --probe_budget_nodes 8 --output_dir outputs\fgap_stage4b_mini`

Original GMTracker source files modified: no.

## Setup

- SuperGlue cloned/present: true
- Weights present: {'superpoint': True, 'indoor': True, 'outdoor': True}
- SuperGlue CLI usable: true
- Image source: local_or_MOT_images_non_ScanNet
- Pairs generated: 20
- `.npz` files generated: 20

## Result

- Pairs evaluated: 20
- GT/SuperGlue matches available: true
- Feature modes: coordinate_feature_fallback

| method | k | feature | mode | pairs | cand red | GT retention | accuracy | agreement full |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| affinity_topk | 2 | coordinate_feature_fallback | affinity_topk | 20 | 0.9772 | 0.9985 | 0.5950 | 0.0852 |
| full_matching | 0 | coordinate_feature_fallback | exact_full | 20 | 0.0000 | 1.0000 | 0.1365 | 1.0000 |
| random_topk | 2 | coordinate_feature_fallback | random_topk | 20 | 0.9785 | 0.0184 | 0.0132 | 0.0043 |
| sensitivity_topk | 2 | coordinate_feature_fallback | approx_budgeted_sensitivity | 20 | 0.9727 | 0.8172 | 0.4842 | 0.0742 |

## Caveat

If `coordinate_feature_fallback` appears above, descriptors were not saved by SuperGlue and this is not descriptor-based matching. Treat it as a small graph-pruning smoke test only.