# Stage 2B Pairwise Report

Command: `python experiments\fgap_stage2\run_stage2a_pairwise.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --max_cases 50 --min_nodes 3 --max_nodes 10 --history_window 30 --operators mean_mask gaussian_noise --k_values 1 2 3 --methods full_gm random_topk affinity_topk sensitivity_topk --evaluation_modes partition_only strict_masked_pruning --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --output_dir outputs\fgap_stage2b_pairwise`
Runtime reduction: none.
Original GMTracker source files modified: no.

## Data Source

- MOT root: `D:\coding\C\MOT17\train`
- NPY root: `npytrain_gt`
- Labeled npy files: 7

## Checkpoints

- Policy: `sequence_aware`
- Static checkpoint: `experiments\static\params\0001\fold2`
- Moving checkpoint: `experiments\moving\params\0001\fold2`

## Overall

- Pairwise cases: 50
- Average full_gm accuracy: 1.0000
- Invariant pass rate: 1.0000
- Strict assignment subset rate: 1.0000
- NaN/Inf count: 0/0
- Repair usage count: 336
- Non-random-method repair usage count: 0

## Solver Status Counts

- `cpu_scs_fallback`: 2908
- `direct_1x1`: 1870
- `final_masked_hungarian_repair`: 54
- `hungarian_repair`: 114
- `masked_hungarian_repair`: 114

## Strict Masked Pruning Summary

| method | k | operator | cases | accuracy | drop | GT retention | candidate reduction | component cost reduction | repairs |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affinity_topk | 1 | mean_mask+gaussian_noise | 28 | 1.0000 | 0.0000 | 1.0000 | 0.8776 | 0.9999 | 0 |
| affinity_topk | 2 | mean_mask+gaussian_noise | 28 | 0.9929 | 0.0071 | 1.0000 | 0.6992 | 0.3442 | 0 |
| affinity_topk | 3 | mean_mask+gaussian_noise | 28 | 1.0000 | 0.0000 | 1.0000 | 0.5469 | 0.0000 | 0 |
| full_gm | 1 | mean_mask+gaussian_noise | 28 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| full_gm | 2 | mean_mask+gaussian_noise | 28 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| full_gm | 3 | mean_mask+gaussian_noise | 28 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| random_topk | 1 | mean_mask+gaussian_noise | 28 | 0.1494 | 0.8506 | 0.1839 | 0.8193 | 0.9876 | 117 |
| random_topk | 2 | mean_mask+gaussian_noise | 28 | 0.2670 | 0.7330 | 0.3503 | 0.6777 | 0.0000 | 6 |
| random_topk | 3 | mean_mask+gaussian_noise | 28 | 0.3980 | 0.6020 | 0.4599 | 0.5533 | 0.0000 | 0 |
| sensitivity_topk | 1 | mean_mask+gaussian_noise | 28 | 1.0000 | 0.0000 | 1.0000 | 0.8766 | 0.9999 | 0 |
| sensitivity_topk | 2 | mean_mask+gaussian_noise | 28 | 1.0000 | 0.0000 | 1.0000 | 0.6983 | 0.3996 | 0 |
| sensitivity_topk | 3 | mean_mask+gaussian_noise | 28 | 1.0000 | 0.0000 | 1.0000 | 0.5439 | 0.0000 | 0 |
| affinity_topk | 1 | mean_mask+gaussian_noise | 22 | 1.0000 | 0.0000 | 1.0000 | 0.8788 | 1.0000 | 0 |
| affinity_topk | 2 | mean_mask+gaussian_noise | 22 | 1.0000 | 0.0000 | 1.0000 | 0.7115 | 0.6628 | 0 |
| affinity_topk | 3 | mean_mask+gaussian_noise | 22 | 1.0000 | 0.0000 | 1.0000 | 0.5431 | 0.0000 | 0 |
| full_gm | 1 | mean_mask+gaussian_noise | 22 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| full_gm | 2 | mean_mask+gaussian_noise | 22 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| full_gm | 3 | mean_mask+gaussian_noise | 22 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| random_topk | 1 | mean_mask+gaussian_noise | 22 | 0.1591 | 0.8409 | 0.1894 | 0.8205 | 0.9899 | 95 |
| random_topk | 2 | mean_mask+gaussian_noise | 22 | 0.2076 | 0.7924 | 0.3045 | 0.6784 | 0.0000 | 4 |
| random_topk | 3 | mean_mask+gaussian_noise | 22 | 0.3848 | 0.6152 | 0.4348 | 0.5545 | 0.0000 | 0 |
| sensitivity_topk | 1 | mean_mask+gaussian_noise | 22 | 1.0000 | 0.0000 | 1.0000 | 0.8788 | 1.0000 | 0 |
| sensitivity_topk | 2 | mean_mask+gaussian_noise | 22 | 0.9818 | 0.0182 | 1.0000 | 0.6904 | 0.2544 | 0 |
| sensitivity_topk | 3 | mean_mask+gaussian_noise | 22 | 1.0000 | 0.0000 | 1.0000 | 0.5317 | 0.0000 | 0 |

## Partition Only Summary

| method | k | operator | cases | accuracy | GT same-component retention | candidate reduction | component cost reduction | repairs |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| affinity_topk | 1 | mean_mask+gaussian_noise | 28 | 1.0000 | 1.0000 | 0.8776 | 0.9999 | 0 |
| affinity_topk | 2 | mean_mask+gaussian_noise | 28 | 0.9929 | 1.0000 | 0.6992 | 0.3442 | 0 |
| affinity_topk | 3 | mean_mask+gaussian_noise | 28 | 1.0000 | 1.0000 | 0.5469 | 0.0000 | 0 |
| full_gm | 1 | mean_mask+gaussian_noise | 28 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| full_gm | 2 | mean_mask+gaussian_noise | 28 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| full_gm | 3 | mean_mask+gaussian_noise | 28 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| random_topk | 1 | mean_mask+gaussian_noise | 28 | 0.2804 | 0.2804 | 0.8193 | 0.9876 | 63 |
| random_topk | 2 | mean_mask+gaussian_noise | 28 | 1.0000 | 1.0000 | 0.6777 | 0.0000 | 0 |
| random_topk | 3 | mean_mask+gaussian_noise | 28 | 1.0000 | 1.0000 | 0.5533 | 0.0000 | 0 |
| sensitivity_topk | 1 | mean_mask+gaussian_noise | 28 | 0.9929 | 1.0000 | 0.8766 | 0.9999 | 0 |
| sensitivity_topk | 2 | mean_mask+gaussian_noise | 28 | 1.0000 | 1.0000 | 0.6983 | 0.3996 | 0 |
| sensitivity_topk | 3 | mean_mask+gaussian_noise | 28 | 1.0000 | 1.0000 | 0.5439 | 0.0000 | 0 |
| affinity_topk | 1 | mean_mask+gaussian_noise | 22 | 1.0000 | 1.0000 | 0.8788 | 1.0000 | 0 |
| affinity_topk | 2 | mean_mask+gaussian_noise | 22 | 0.9909 | 1.0000 | 0.7115 | 0.6628 | 0 |
| affinity_topk | 3 | mean_mask+gaussian_noise | 22 | 1.0000 | 1.0000 | 0.5431 | 0.0000 | 0 |
| full_gm | 1 | mean_mask+gaussian_noise | 22 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| full_gm | 2 | mean_mask+gaussian_noise | 22 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| full_gm | 3 | mean_mask+gaussian_noise | 22 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| random_topk | 1 | mean_mask+gaussian_noise | 22 | 0.2894 | 0.2939 | 0.8205 | 0.9899 | 51 |
| random_topk | 2 | mean_mask+gaussian_noise | 22 | 1.0000 | 1.0000 | 0.6784 | 0.0000 | 0 |
| random_topk | 3 | mean_mask+gaussian_noise | 22 | 1.0000 | 1.0000 | 0.5545 | 0.0000 | 0 |
| sensitivity_topk | 1 | mean_mask+gaussian_noise | 22 | 1.0000 | 1.0000 | 0.8788 | 1.0000 | 0 |
| sensitivity_topk | 2 | mean_mask+gaussian_noise | 22 | 0.9818 | 1.0000 | 0.6904 | 0.2544 | 0 |
| sensitivity_topk | 3 | mean_mask+gaussian_noise | 22 | 1.0000 | 1.0000 | 0.5317 | 0.0000 | 0 |

## Method Comparisons

| mode | k | operator | sens-random acc | sens-random GT retention | sens-affinity acc | sens-affinity GT retention |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| partition_only | 1 | mean_mask+gaussian_noise | 0.7106 | 0.8106 | 0.0000 | 0.0000 |
| partition_only | 2 | mean_mask+gaussian_noise | -0.0182 | 0.6955 | -0.0091 | 0.0000 |
| partition_only | 3 | mean_mask+gaussian_noise | 0.0000 | 0.5652 | 0.0000 | 0.0000 |
| strict_masked_pruning | 1 | mean_mask+gaussian_noise | 0.8409 | 0.8106 | 0.0000 | 0.0000 |
| strict_masked_pruning | 2 | mean_mask+gaussian_noise | 0.7742 | 0.6955 | -0.0182 | 0.0000 |
| strict_masked_pruning | 3 | mean_mask+gaussian_noise | 0.6152 | 0.5652 | 0.0000 | 0.0000 |

## Hard Cases

| bucket | mode | method | k | operator | cases | accuracy | drop | GT retention |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| easy | partition_only | affinity_topk | 1 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | partition_only | affinity_topk | 2 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | partition_only | affinity_topk | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | partition_only | full_gm | 1 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | partition_only | full_gm | 2 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | partition_only | full_gm | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | partition_only | random_topk | 1 | mean_mask+gaussian_noise | 25 | 0.2947 | 0.7053 | 0.1973 |
| easy | partition_only | random_topk | 2 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 0.3240 |
| easy | partition_only | random_topk | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 0.4560 |
| easy | partition_only | sensitivity_topk | 1 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | partition_only | sensitivity_topk | 2 | mean_mask+gaussian_noise | 25 | 0.9920 | 0.0080 | 1.0000 |
| easy | partition_only | sensitivity_topk | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | strict_masked_pruning | affinity_topk | 1 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | strict_masked_pruning | affinity_topk | 2 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | strict_masked_pruning | affinity_topk | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | strict_masked_pruning | full_gm | 1 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | strict_masked_pruning | full_gm | 2 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | strict_masked_pruning | full_gm | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | strict_masked_pruning | random_topk | 1 | mean_mask+gaussian_noise | 25 | 0.1733 | 0.8267 | 0.1973 |
| easy | strict_masked_pruning | random_topk | 2 | mean_mask+gaussian_noise | 25 | 0.2480 | 0.7520 | 0.3240 |
| easy | strict_masked_pruning | random_topk | 3 | mean_mask+gaussian_noise | 25 | 0.4093 | 0.5907 | 0.4560 |
| easy | strict_masked_pruning | sensitivity_topk | 1 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| easy | strict_masked_pruning | sensitivity_topk | 2 | mean_mask+gaussian_noise | 25 | 0.9920 | 0.0080 | 1.0000 |
| easy | strict_masked_pruning | sensitivity_topk | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | partition_only | affinity_topk | 1 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | partition_only | affinity_topk | 2 | mean_mask+gaussian_noise | 25 | 0.9840 | 0.0160 | 1.0000 |
| hard | partition_only | affinity_topk | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | partition_only | full_gm | 1 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | partition_only | full_gm | 2 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | partition_only | full_gm | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | partition_only | random_topk | 1 | mean_mask+gaussian_noise | 25 | 0.2740 | 0.7260 | 0.1753 |
| hard | partition_only | random_topk | 2 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 0.3364 |
| hard | partition_only | random_topk | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 0.4417 |
| hard | partition_only | sensitivity_topk | 1 | mean_mask+gaussian_noise | 25 | 0.9920 | 0.0080 | 1.0000 |
| hard | partition_only | sensitivity_topk | 2 | mean_mask+gaussian_noise | 25 | 0.9920 | 0.0080 | 1.0000 |
| hard | partition_only | sensitivity_topk | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | strict_masked_pruning | affinity_topk | 1 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | strict_masked_pruning | affinity_topk | 2 | mean_mask+gaussian_noise | 25 | 0.9920 | 0.0080 | 1.0000 |
| hard | strict_masked_pruning | affinity_topk | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | strict_masked_pruning | full_gm | 1 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | strict_masked_pruning | full_gm | 2 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | strict_masked_pruning | full_gm | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | strict_masked_pruning | random_topk | 1 | mean_mask+gaussian_noise | 25 | 0.1340 | 0.8660 | 0.1753 |
| hard | strict_masked_pruning | random_topk | 2 | mean_mask+gaussian_noise | 25 | 0.2337 | 0.7663 | 0.3364 |
| hard | strict_masked_pruning | random_topk | 3 | mean_mask+gaussian_noise | 25 | 0.3750 | 0.6250 | 0.4417 |
| hard | strict_masked_pruning | sensitivity_topk | 1 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |
| hard | strict_masked_pruning | sensitivity_topk | 2 | mean_mask+gaussian_noise | 25 | 0.9920 | 0.0080 | 1.0000 |
| hard | strict_masked_pruning | sensitivity_topk | 3 | mean_mask+gaussian_noise | 25 | 1.0000 | 0.0000 | 1.0000 |

## Conclusion

ready_for_stage2C_or_full_tracking: true
This is checkpoint-backed pairwise association only. It does not evaluate IDF1, MOTA, HOTA, or full tracking performance.