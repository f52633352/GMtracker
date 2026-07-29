# Stage 2A Pairwise Report

Command: `python experiments\fgap_stage2\run_stage2a_pairwise.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --max_cases 50 --min_nodes 3 --max_nodes 10 --history_window 30 --operators mean_mask gaussian_noise --k_values 1 2 3 --methods full_gm random_topk affinity_topk sensitivity_topk --evaluation_modes partition_only strict_masked_pruning --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --output_dir outputs\fgap_stage2b_pairwise`

Usable labeled data found: True.
Pairwise cases: 50.
Original GMTracker source files modified: no.
Checkpoint mode: sequence_aware.
Average full_gm accuracy: 1.0000.
Invariant pass rate: 1.0000.
Strict assignment subset rate: 1.0000.
NaN/Inf count: 0/0.
Repair usage count: 336.

## Solver Status Counts

- `cpu_scs_fallback`: 2908
- `direct_1x1`: 1870
- `final_masked_hungarian_repair`: 54
- `hungarian_repair`: 114
- `masked_hungarian_repair`: 114

## Grouped Metrics

| group | accuracy | drop | GT retention | candidate reduction | component cost reduction | repairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| partition_only_affinity_topk | 0.9973 | 0.0027 | 1.0000 | 0.7093 | 0.4948 | 0 |
| partition_only_full_gm | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| partition_only_random_topk | 0.7614 | 0.2386 | 0.3218 | 0.6839 | 0.3295 | 114 |
| partition_only_sensitivity_topk | 0.9960 | 0.0040 | 1.0000 | 0.7036 | 0.4452 | 0 |
| strict_masked_pruning_affinity_topk | 0.9987 | 0.0013 | 1.0000 | 0.7093 | 0.4948 | 0 |
| strict_masked_pruning_full_gm | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| strict_masked_pruning_random_topk | 0.2622 | 0.7378 | 0.3218 | 0.6839 | 0.3295 | 222 |
| strict_masked_pruning_sensitivity_topk | 0.9973 | 0.0027 | 1.0000 | 0.7036 | 0.4452 | 0 |

## Data Requirements


## Conclusion

ready_for_stage2b: true
Stage 2A is pairwise-only. It does not evaluate full MOT tracking metrics.
