# Stage 1C Full Diagnostic

## Command

`python experiments\fgap_stage1\run_stage1c_pruning.py --modes easy ambiguous --n_values 4 6 --seeds 0 1 2 --operators mean_mask gaussian_noise zero_mask --k_values 1 2 3 --methods full_gm random_topk affinity_topk sensitivity_topk --evaluation_modes partition_only strict_masked_pruning --output_dir outputs\fgap_stage1c_full`

Runtime reduction: none

Original GMTracker source files modified: no.

## Solver And Invariants

Solver status counts: `{'cpu_scs_fallback': 556, 'direct_1x1': 228, 'final_masked_hungarian_repair': 8, 'hungarian_repair': 16, 'masked_hungarian_repair': 16}`.
Invariant pass rate: 1.0000.
NaN count: 0.
Inf count: 0.
Repair usage: {'hungarian_repair_component_count': 40, 'final_repair_used_count': 8}.

## Strict Masked Pruning

| method | n | k | mode | operator | mean_method_accuracy | mean_accuracy_drop_vs_full | mean_candidate_gt_pair_retention | mean_candidate_reduction_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| affinity_topk | 4 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.4167 |
| full_gm | 4 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| random_topk | 4 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.4167 | 0.5833 | 0.5833 | 0.3750 |
| sensitivity_topk | 4 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.4167 |
| affinity_topk | 4 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.1250 |
| full_gm | 4 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| random_topk | 4 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8333 | 0.1667 | 0.9167 | 0.1250 |
| sensitivity_topk | 4 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.1250 |
| affinity_topk | 6 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 0.0000 | 1.0000 | 0.6019 |
| full_gm | 6 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 0.0000 | 1.0000 | 0.0000 |
| random_topk | 6 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.4444 | 0.4444 | 0.5556 | 0.5648 |
| sensitivity_topk | 6 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 0.0000 | 1.0000 | 0.5741 |
| affinity_topk | 6 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 0.0000 | 1.0000 | 0.4074 |
| full_gm | 6 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 0.0000 | 1.0000 | 0.0000 |
| random_topk | 6 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.7222 | 0.1667 | 0.8333 | 0.3796 |
| sensitivity_topk | 6 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 0.0000 | 1.0000 | 0.3519 |
| affinity_topk | 4 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.4167 |
| full_gm | 4 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| random_topk | 4 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 0.4167 | 0.5833 | 0.5000 | 0.3750 |
| sensitivity_topk | 4 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.3750 |
| affinity_topk | 4 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.1250 |
| full_gm | 4 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| random_topk | 4 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 0.8333 | 0.1667 | 0.9167 | 0.1250 |
| sensitivity_topk | 4 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.1250 |
| affinity_topk | 6 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.5833 |
| full_gm | 6 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| random_topk | 6 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 0.2222 | 0.7778 | 0.3889 | 0.5648 |
| sensitivity_topk | 6 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.5556 |
| affinity_topk | 6 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.3889 |
| full_gm | 6 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| random_topk | 6 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 0.4444 | 0.5556 | 0.5556 | 0.3796 |
| sensitivity_topk | 6 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 0.0000 | 1.0000 | 0.3241 |

## Partition Only

| method | n | k | mode | operator | mean_method_accuracy | mean_gt_same_component_retention | mean_component_cost_reduction_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| affinity_topk | 4 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.3229 |
| full_gm | 4 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| random_topk | 4 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| sensitivity_topk | 4 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.3229 |
| affinity_topk | 4 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| full_gm | 4 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| random_topk | 4 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| sensitivity_topk | 4 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| affinity_topk | 6 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 1.0000 | 0.3229 |
| full_gm | 6 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 1.0000 | 0.0000 |
| random_topk | 6 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 1.0000 | 0.0000 |
| sensitivity_topk | 6 | 2 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 1.0000 | 0.3036 |
| affinity_topk | 6 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 1.0000 | 0.0000 |
| full_gm | 6 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 1.0000 | 0.0000 |
| random_topk | 6 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 1.0000 | 0.0000 |
| sensitivity_topk | 6 | 3 | ambiguous | mean_mask+gaussian_noise+zero_mask | 0.8889 | 1.0000 | 0.0000 |
| affinity_topk | 4 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.3229 |
| full_gm | 4 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| random_topk | 4 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| sensitivity_topk | 4 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| affinity_topk | 4 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| full_gm | 4 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| random_topk | 4 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| sensitivity_topk | 4 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| affinity_topk | 6 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.3036 |
| full_gm | 6 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| random_topk | 6 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| sensitivity_topk | 6 | 2 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| affinity_topk | 6 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| full_gm | 6 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| random_topk | 6 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |
| sensitivity_topk | 6 | 3 | easy | mean_mask+gaussian_noise+zero_mask | 1.0000 | 1.0000 | 0.0000 |

## Ambiguous n=6 Comparisons

| method | k | mean_method_accuracy | mean_accuracy_drop_vs_full | mean_candidate_gt_pair_retention | sens_minus_random_accuracy | sens_minus_random_candidate_gt_retention | sens_minus_affinity_accuracy | sens_minus_affinity_candidate_gt_retention |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sensitivity_topk | 2 | 0.8889 | 0.0000 | 1.0000 | 0.4444 | 0.4444 | 0.0000 | 0.0000 |
| random_topk | 2 | 0.4444 | 0.4444 | 0.5556 | 0.4444 | 0.4444 | 0.0000 | 0.0000 |
| affinity_topk | 2 | 0.8889 | 0.0000 | 1.0000 | 0.4444 | 0.4444 | 0.0000 | 0.0000 |
| sensitivity_topk | 3 | 0.8889 | 0.0000 | 1.0000 | 0.1667 | 0.1667 | 0.0000 | 0.0000 |
| random_topk | 3 | 0.7222 | 0.1667 | 0.8333 | 0.1667 | 0.1667 | 0.0000 | 0.0000 |
| affinity_topk | 3 | 0.8889 | 0.0000 | 1.0000 | 0.1667 | 0.1667 | 0.0000 | 0.0000 |

## Conclusion

ready_for_stage2_pairwise: true
reason: All pass criteria for Stage 2 pairwise integration were met on the completed controlled diagnostic.

This diagnostic validates controlled synthetic pruning/partition behavior only. It does not claim MOT improvement or compare against full GMTracker tracking performance.

## Warnings

- repair_dominates_seed0_ambiguous_n4_rerank0_random_topk_partition_only_k1
- repair_dominates_seed0_ambiguous_n4_rerank0_random_topk_strict_masked_pruning_k1
- repair_dominates_seed0_easy_n4_rerank0_random_topk_partition_only_k1
- repair_dominates_seed0_easy_n4_rerank0_random_topk_strict_masked_pruning_k1
- repair_dominates_seed1_ambiguous_n4_rerank0_random_topk_partition_only_k1
- repair_dominates_seed1_ambiguous_n4_rerank0_random_topk_strict_masked_pruning_k1
- repair_dominates_seed1_easy_n4_rerank0_random_topk_partition_only_k1
- repair_dominates_seed1_easy_n4_rerank0_random_topk_strict_masked_pruning_k1
- repair_dominates_seed2_ambiguous_n4_rerank0_random_topk_partition_only_k1
- repair_dominates_seed2_ambiguous_n4_rerank0_random_topk_strict_masked_pruning_k1
- repair_dominates_seed2_ambiguous_n6_rerank0_random_topk_partition_only_k1
- repair_dominates_seed2_ambiguous_n6_rerank0_random_topk_strict_masked_pruning_k1
- repair_dominates_seed2_easy_n4_rerank0_random_topk_partition_only_k1
- repair_dominates_seed2_easy_n4_rerank0_random_topk_strict_masked_pruning_k1
- repair_dominates_seed2_easy_n6_rerank0_random_topk_partition_only_k1
- repair_dominates_seed2_easy_n6_rerank0_random_topk_strict_masked_pruning_k1
- sensitivity_worse_than_affinity_seed0_ambiguous_n4_rerank0_strict_masked_pruning_k1
- sensitivity_worse_than_affinity_seed1_ambiguous_n4_rerank0_partition_only_k1
- sensitivity_worse_than_affinity_seed1_ambiguous_n4_rerank0_strict_masked_pruning_k1
- sensitivity_worse_than_affinity_seed1_ambiguous_n6_rerank0_strict_masked_pruning_k1
- sensitivity_worse_than_affinity_seed2_ambiguous_n4_rerank0_strict_masked_pruning_k1
- sensitivity_worse_than_random_seed0_ambiguous_n6_rerank0_strict_masked_pruning_k3
