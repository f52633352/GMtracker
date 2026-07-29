# Stage 4D Descriptor-Based ScanNet-mini FGAP

This is a descriptor-based controlled ScanNet-mini image-pair experiment, not a full ScanNet benchmark.

Command: `python experiments\fgap_stage4\run_stage4d_scannet_descriptor_mini.py --superglue_root external\SuperGluePretrainedNetwork --image_root external\SuperGluePretrainedNetwork\assets\scannet_sample_images --pair_list external\SuperGluePretrainedNetwork\assets\scannet_sample_pairs_with_gt.txt --previous_npz_dir outputs\fgap_stage4c_scannet_mini\superglue_npz --max_pairs 15 --max_keypoints 128 --methods full_matching random_topk affinity_topk sensitivity_topk --k_values 2 --probe_budget_nodes 8 --output_dir outputs\fgap_stage4d_scannet_descriptor_mini`

Runtime note: the first run hit a local Windows OpenMP `libiomp5md.dll already initialized` conflict. The successful run used process-local `KMP_DUPLICATE_LIB_OK=TRUE`; this did not change the matching code or model weights.

Original GMTracker source files modified: no.

## Descriptor Extraction

- Device: cpu
- Pairs requested: 15
- Descriptor pairs written: 15
- Max keypoints: 128
- Resize: [640, 480]
- Runtime seconds: 37.9778
- Model load seconds: 0.3287
- Any NaN: false
- Any Inf: false

- Descriptor shapes image0: 103x256, 117x256, 128x256
- Descriptor shapes image1: 128x256
- SuperGlue matches preserved/available: true

## FGAP Mini Results

- Feature modes: descriptor

| method | k | feature | sensitivity | pairs | candidate reduction | match retention | match accuracy | agreement with full |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| affinity_topk | 2 | descriptor | affinity_topk | 15 | 0.9754 | 0.2754 | 0.0823 | 0.3629 |
| full_matching | 0 | descriptor | exact_full | 15 | 0.0000 | 1.0000 | 0.1214 | 1.0000 |
| random_topk | 2 | descriptor | random_topk | 15 | 0.9783 | 0.0122 | 0.0041 | 0.0070 |
| sensitivity_topk | 2 | descriptor | approx_budgeted_sensitivity | 15 | 0.9743 | 0.2472 | 0.1092 | 0.3704 |

## Stage 4C Coordinate Fallback vs Stage 4D Descriptors

| method | k | d candidate reduction | d retention | d accuracy | d agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| affinity_topk | 2 | 0.0040 | 0.0920 | 0.0682 | 0.3128 |
| full_matching | 0 | 0.0000 | 0.0000 | 0.1064 | 0.0000 |
| random_topk | 2 | 0.0000 | 0.0000 | 0.0000 | -0.0011 |
| sensitivity_topk | 2 | 0.0038 | 0.0463 | 0.0888 | 0.3258 |

## Caveat

- The labels are SuperGlue matches on the sample ScanNet pairs, not official ScanNet benchmark ground truth.
- No SuperPoint, SuperGlue, GMatcher, or FGAP model was trained.
- This is suitable only as a small supplementary descriptor-based ScanNet-mini sanity check.
