# Stage 2C Sequence Dry-Run Report

Command: `python experiments\fgap_stage2\run_stage2c_dryrun.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-05 MOT17-09 --max_frames_per_sequence 40 --frame_stride 5 --min_nodes 3 --max_nodes 10 --history_window 30 --operators mean_mask --k_values 1 2 --methods full_gm random_topk affinity_topk sensitivity_topk --evaluation_modes strict_masked_pruning partition_only --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --output_dir outputs\fgap_stage2c_dryrun`
Runtime reduction: none.
Original GMTracker source files modified: no.

## Data Source

- MOT root: `D:\coding\C\MOT17\train`
- NPY root: `npytrain_gt`
- Sequences: `MOT17-05, MOT17-09`

## Checkpoints

- Policy: `sequence_aware`
- Static checkpoint: `experiments\static\params\0001\fold2`
- Moving checkpoint: `experiments\moving\params\0001\fold2`

## Overall

- Sequence dry-run cases: 80
- Average full_gm accuracy: 0.9917
- Invariant pass rate: 1.0000
- Strict assignment subset rate: 1.0000
- NaN/Inf count: 0/0
- Non-random repair usage: 0
- Failure rows for sensitivity_topk: 5

## Solver Status Counts

- `cpu_scs_fallback`: 2016
- `direct_1x1`: 1936
- `final_masked_hungarian_repair`: 54
- `hungarian_repair`: 102
- `masked_hungarian_repair`: 102

## Strict Masked Pruning Summary

| method | k | num_cases | mean_method_accuracy | mean_accuracy_drop_vs_full | mean_assignment_agreement_with_full | mean_candidate_reduction_ratio | mean_component_cost_reduction_ratio | total_repair_usage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| affinity_topk | 1 | 80 | 1.0000 | -0.0083 | 0.9917 | 0.8045 | 0.9993 | 0 |
| affinity_topk | 2 | 80 | 0.9917 | 0.0000 | 1.0000 | 0.5411 | 0.4151 | 0 |
| full_gm | 1 | 80 | 0.9917 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| full_gm | 2 | 80 | 0.9917 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 |
| random_topk | 1 | 80 | 0.2610 | 0.7307 | 0.2568 | 0.7151 | 0.8784 | 206 |
| random_topk | 2 | 80 | 0.4036 | 0.5881 | 0.3953 | 0.5028 | 0.0000 | 4 |
| sensitivity_topk | 1 | 80 | 1.0000 | -0.0083 | 0.9917 | 0.8044 | 0.9993 | 0 |
| sensitivity_topk | 2 | 80 | 0.9875 | 0.0042 | 0.9958 | 0.5378 | 0.3278 | 0 |

## Partition Only Summary

| method | k | num_cases | mean_method_accuracy | mean_gt_same_component_retention | mean_candidate_reduction_ratio | mean_component_cost_reduction_ratio | total_repair_usage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| affinity_topk | 1 | 80 | 1.0000 | 1.0000 | 0.8045 | 0.9993 | 0 |
| affinity_topk | 2 | 80 | 0.9917 | 1.0000 | 0.5411 | 0.4151 | 0 |
| full_gm | 1 | 80 | 0.9917 | 1.0000 | 0.0000 | 0.0000 | 0 |
| full_gm | 2 | 80 | 0.9917 | 1.0000 | 0.0000 | 0.0000 | 0 |
| random_topk | 1 | 80 | 0.4527 | 0.4527 | 0.7151 | 0.8784 | 102 |
| random_topk | 2 | 80 | 0.9917 | 1.0000 | 0.5028 | 0.0000 | 0 |
| sensitivity_topk | 1 | 80 | 0.9972 | 1.0000 | 0.8044 | 0.9993 | 0 |
| sensitivity_topk | 2 | 80 | 0.9875 | 1.0000 | 0.5378 | 0.3278 | 0 |

## Method Comparisons

| evaluation_mode | k | num_cases | sens_minus_random_accuracy | sens_minus_random_gt_retention | sens_minus_affinity_accuracy | sens_minus_affinity_gt_retention |
| --- | --- | --- | --- | --- | --- | --- |
| partition_only | 1 | 80 | 0.5446 | 0.6908 | -0.0028 | 0.0000 |
| partition_only | 2 | 80 | -0.0042 | 0.4850 | -0.0042 | 0.0000 |
| strict_masked_pruning | 1 | 80 | 0.7390 | 0.6908 | 0.0000 | 0.0000 |
| strict_masked_pruning | 2 | 80 | 0.5839 | 0.4850 | -0.0042 | 0.0000 |

## Failure Examples

| case_id | method | mode | k | accuracy_drop | agreement | reasons |
| --- | --- | --- | ---: | ---: | ---: | --- |
| MOT17-05_frame36_n6_dry5 | sensitivity_topk | strict_masked_pruning | 2 | 0.3333 | 0.6667 | accuracy_drop;assignment_changed |
| MOT17-05_frame36_n6_dry5 | sensitivity_topk | partition_only | 2 | 0.3333 | 0.6667 | accuracy_drop;assignment_changed |
| MOT17-05_frame91_n3_dry12 | sensitivity_topk | strict_masked_pruning | 1 | -0.6667 | 0.3333 | assignment_changed |
| MOT17-05_frame91_n3_dry12 | sensitivity_topk | partition_only | 1 | -0.6667 | 0.3333 | assignment_changed |
| MOT17-05_frame191_n9_dry32 | sensitivity_topk | partition_only | 1 | 0.2222 | 0.7778 | accuracy_drop;assignment_changed |

## Conclusion

ready_for_stage2D_tracking_integration: true
This is an oracle-state sequence dry-run. It does not run a drifting tracker and does not evaluate IDF1, MOTA, or HOTA.