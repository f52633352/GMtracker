# Stage 4E Descriptor-Based ScanNet-mini Ablation

This is a descriptor-based controlled ScanNet-mini ablation, not a full ScanNet benchmark.

Command: `python experiments\fgap_stage4\run_stage4e_scannet_descriptor_ablation.py --descriptor_npz_dir outputs\fgap_stage4d_scannet_descriptor_mini\descriptor_npz --max_keypoints_values 64 128 --k_values 1 2 3 --probe_budget_values 4 8 --methods full_matching random_topk affinity_topk sensitivity_topk --output_dir outputs\fgap_stage4e_scannet_descriptor_ablation`

Original GMTracker source files modified: no.

Number of descriptor pairs: 15
Descriptor source: `outputs\fgap_stage4d_scannet_descriptor_mini\descriptor_npz`

## Best Sensitivity Settings

- Best by sensitivity_topk match retention: max_keypoints=64, k=3, probe_budget_nodes=4, retention=0.4473, accuracy=0.1336.
- Best by sensitivity_topk match accuracy: max_keypoints=64, k=1, probe_budget_nodes=4, accuracy=0.2224, retention=0.2931.

## Stability Checks

- Sensitivity_topk consistently beats random_topk in retention: true.
- Sensitivity_topk consistently beats random_topk in match accuracy: true.
- Sensitivity_topk is competitive with affinity_topk: true (2/12 retention wins, 10/12 accuracy wins).
- Sensitivity minus affinity retention range: -0.0282 to 0.0072.
- Sensitivity minus affinity accuracy range: -0.0821 to 0.1064.
- Candidate reduction range for pruned methods: 0.9278 to 0.9882.
- Mean per-setting runtime range: 0.2396 ms to 4.6903 ms.
- End-to-end ablation runtime: 2.3917 seconds.

## Results

| max keypoints | k | probe budget | method | pairs | reduction | retention | accuracy | agreement | candidate GT retention | runtime ms |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | 4 | affinity_topk | 15 | 0.9745 | 0.3206 | 0.1160 | 0.3579 | 0.3220 | 1.2189 |
| 64 | 1 | 4 | full_matching | 15 | 0.0000 | 1.0000 | 0.2214 | 1.0000 | 1.0000 | 0.2527 |
| 64 | 1 | 4 | random_topk | 15 | 0.9767 | 0.0102 | 0.0000 | 0.0100 | 0.0085 | 1.5313 |
| 64 | 1 | 4 | sensitivity_topk | 15 | 0.9732 | 0.2931 | 0.2224 | 0.3522 | 0.2966 | 1.3697 |
| 64 | 1 | 8 | affinity_topk | 15 | 0.9745 | 0.3206 | 0.1160 | 0.3579 | 0.3220 | 1.0165 |
| 64 | 1 | 8 | full_matching | 15 | 0.0000 | 1.0000 | 0.2214 | 1.0000 | 1.0000 | 0.2396 |
| 64 | 1 | 8 | random_topk | 15 | 0.9768 | 0.0243 | 0.0243 | 0.0100 | 0.0339 | 1.4320 |
| 64 | 1 | 8 | sensitivity_topk | 15 | 0.9732 | 0.2931 | 0.2224 | 0.3523 | 0.2966 | 1.2422 |
| 64 | 2 | 4 | affinity_topk | 15 | 0.9525 | 0.3916 | 0.1403 | 0.3577 | 0.4068 | 1.2471 |
| 64 | 2 | 4 | full_matching | 15 | 0.0000 | 1.0000 | 0.2214 | 1.0000 | 1.0000 | 0.2550 |
| 64 | 2 | 4 | random_topk | 15 | 0.9575 | 0.0315 | 0.0134 | 0.0064 | 0.0424 | 1.4420 |
| 64 | 2 | 4 | sensitivity_topk | 15 | 0.9503 | 0.3860 | 0.1584 | 0.3878 | 0.3983 | 1.4269 |
| 64 | 2 | 8 | affinity_topk | 15 | 0.9525 | 0.3916 | 0.1403 | 0.3577 | 0.4068 | 1.0766 |
| 64 | 2 | 8 | full_matching | 15 | 0.0000 | 1.0000 | 0.2214 | 1.0000 | 1.0000 | 0.2449 |
| 64 | 2 | 8 | random_topk | 15 | 0.9574 | 0.0595 | 0.0317 | 0.0133 | 0.0593 | 1.4164 |
| 64 | 2 | 8 | sensitivity_topk | 15 | 0.9503 | 0.3860 | 0.1584 | 0.3847 | 0.3983 | 1.2901 |
| 64 | 3 | 4 | affinity_topk | 15 | 0.9311 | 0.4402 | 0.2157 | 0.3326 | 0.4576 | 1.3730 |
| 64 | 3 | 4 | full_matching | 15 | 0.0000 | 1.0000 | 0.2214 | 1.0000 | 1.0000 | 0.2678 |
| 64 | 3 | 4 | random_topk | 15 | 0.9388 | 0.0249 | 0.0000 | 0.0203 | 0.0254 | 1.6971 |
| 64 | 3 | 4 | sensitivity_topk | 15 | 0.9278 | 0.4473 | 0.1336 | 0.3604 | 0.4661 | 1.5467 |
| 64 | 3 | 8 | affinity_topk | 15 | 0.9311 | 0.4402 | 0.2157 | 0.3326 | 0.4576 | 1.0735 |
| 64 | 3 | 8 | full_matching | 15 | 0.0000 | 1.0000 | 0.2214 | 1.0000 | 1.0000 | 0.2581 |
| 64 | 3 | 8 | random_topk | 15 | 0.9386 | 0.0124 | 0.0084 | 0.0192 | 0.0254 | 1.3713 |
| 64 | 3 | 8 | sensitivity_topk | 15 | 0.9278 | 0.4473 | 0.1336 | 0.3637 | 0.4661 | 1.3855 |
| 128 | 1 | 4 | affinity_topk | 15 | 0.9870 | 0.1838 | 0.0826 | 0.3333 | 0.2023 | 3.5253 |
| 128 | 1 | 4 | full_matching | 15 | 0.0000 | 1.0000 | 0.1214 | 1.0000 | 1.0000 | 0.8739 |
| 128 | 1 | 4 | random_topk | 15 | 0.9882 | 0.0071 | 0.0057 | 0.0050 | 0.0116 | 4.1909 |
| 128 | 1 | 4 | sensitivity_topk | 15 | 0.9862 | 0.1832 | 0.1085 | 0.3528 | 0.2023 | 4.1739 |
| 128 | 1 | 8 | affinity_topk | 15 | 0.9870 | 0.1838 | 0.0826 | 0.3333 | 0.2023 | 3.0812 |
| 128 | 1 | 8 | full_matching | 15 | 0.0000 | 1.0000 | 0.1214 | 1.0000 | 1.0000 | 0.8755 |
| 128 | 1 | 8 | random_topk | 15 | 0.9882 | 0.0192 | 0.0136 | 0.0033 | 0.0202 | 3.5361 |
| 128 | 1 | 8 | sensitivity_topk | 15 | 0.9862 | 0.1832 | 0.1085 | 0.3537 | 0.2023 | 3.5468 |
| 128 | 2 | 4 | affinity_topk | 15 | 0.9754 | 0.2754 | 0.0823 | 0.3629 | 0.3064 | 2.8793 |
| 128 | 2 | 4 | full_matching | 15 | 0.0000 | 1.0000 | 0.1214 | 1.0000 | 1.0000 | 0.8333 |
| 128 | 2 | 4 | random_topk | 15 | 0.9784 | 0.0234 | 0.0105 | 0.0088 | 0.0289 | 3.3184 |
| 128 | 2 | 4 | sensitivity_topk | 15 | 0.9743 | 0.2472 | 0.1092 | 0.3703 | 0.2948 | 3.8209 |
| 128 | 2 | 8 | affinity_topk | 15 | 0.9754 | 0.2754 | 0.0823 | 0.3629 | 0.3064 | 3.3140 |
| 128 | 2 | 8 | full_matching | 15 | 0.0000 | 1.0000 | 0.1214 | 1.0000 | 1.0000 | 0.8175 |
| 128 | 2 | 8 | random_topk | 15 | 0.9783 | 0.0239 | 0.0162 | 0.0069 | 0.0260 | 3.6290 |
| 128 | 2 | 8 | sensitivity_topk | 15 | 0.9743 | 0.2472 | 0.1092 | 0.3704 | 0.2948 | 3.9326 |
| 128 | 3 | 4 | affinity_topk | 15 | 0.9645 | 0.3148 | 0.1029 | 0.3675 | 0.3642 | 3.6824 |
| 128 | 3 | 4 | full_matching | 15 | 0.0000 | 1.0000 | 0.1214 | 1.0000 | 1.0000 | 0.9017 |
| 128 | 3 | 4 | random_topk | 15 | 0.9691 | 0.0223 | 0.0065 | 0.0120 | 0.0260 | 4.3561 |
| 128 | 3 | 4 | sensitivity_topk | 15 | 0.9629 | 0.3043 | 0.1144 | 0.3467 | 0.3671 | 4.6903 |
| 128 | 3 | 8 | affinity_topk | 15 | 0.9645 | 0.3148 | 0.1029 | 0.3675 | 0.3642 | 3.2137 |
| 128 | 3 | 8 | full_matching | 15 | 0.0000 | 1.0000 | 0.1214 | 1.0000 | 1.0000 | 0.8295 |
| 128 | 3 | 8 | random_topk | 15 | 0.9691 | 0.0173 | 0.0096 | 0.0095 | 0.0231 | 3.7084 |
| 128 | 3 | 8 | sensitivity_topk | 15 | 0.9629 | 0.3043 | 0.1144 | 0.3441 | 0.3671 | 3.8066 |

## Caveat

- descriptor-based controlled ScanNet-mini ablation, not full ScanNet benchmark.
- The existing 15 descriptor pairs were reused; no full ScanNet data was downloaded.
- No SuperPoint, SuperGlue, GMatcher, or FGAP model was trained.