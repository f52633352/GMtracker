# Stage 2A Pairwise Report

Command: `python experiments\fgap_stage2\run_stage2a_pairwise.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --max_cases 10 --min_nodes 3 --max_nodes 8 --history_window 30 --operators mean_mask --k_values 2 --geometry_mode ones --reid_thr -1.1 --output_dir outputs\fgap_stage2a_pairwise`

Usable labeled data found: True.
Pairwise cases: 10.
Original GMTracker source files modified: no.
Checkpoint mode: identity_cross_graph_no_checkpoint.
Average full_gm accuracy: 0.9750.
Invariant pass rate: 1.0000.
Strict assignment subset rate: 1.0000.
NaN/Inf count: 0/0.
Repair usage count: 0.

## Solver Status Counts

- `cpu_scs_fallback`: 260

## Grouped Metrics

| group | accuracy | drop | GT retention | candidate reduction | component cost reduction | repairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| partition_only_affinity_topk | 0.9250 | 0.0500 | 1.0000 | 0.6766 | 0.3635 | 0 |
| partition_only_full_gm | 0.9750 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| partition_only_random_topk | 0.9750 | 0.0000 | 0.3250 | 0.6672 | 0.0000 | 0 |
| partition_only_sensitivity_topk | 0.9500 | 0.0250 | 1.0000 | 0.6656 | 0.0822 | 0 |
| strict_masked_pruning_affinity_topk | 0.9500 | 0.0250 | 1.0000 | 0.6766 | 0.3635 | 0 |
| strict_masked_pruning_full_gm | 0.9750 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| strict_masked_pruning_random_topk | 0.2125 | 0.7625 | 0.3250 | 0.6672 | 0.0000 | 0 |
| strict_masked_pruning_sensitivity_topk | 0.9500 | 0.0250 | 1.0000 | 0.6656 | 0.0822 | 0 |

## Data Requirements


## Conclusion

ready_for_stage2b: true
Stage 2A is pairwise-only. It does not evaluate full MOT tracking metrics.
