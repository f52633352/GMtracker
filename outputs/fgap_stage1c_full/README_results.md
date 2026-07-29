# Stage 1C-Fix Candidate Pruning Results

Stage 1C-Fix was needed because the original Stage 1C quick run used retained candidate edges mainly to build connected components. Local GraphNet then matched complete source-target pairs inside a component, so accuracy could exceed candidate-level GT retention.

`partition_only` uses candidate edges only to form components. Its relevant retention metric is `gt_same_component_retention`.
`strict_masked_pruning` treats candidate edges as hard constraints. Final assignments must be a subset of retained candidates, and accuracy cannot exceed `candidate_gt_pair_retention`.

Original GMTracker source files were not modified. Full graph matching and equal-size local components still use the Stage 1A debug adapter.
Sensitivity operators: mean_mask+gaussian_noise+zero_mask.
Sensitivity aggregation: mean.
Reranking enabled: False.

## Solver Status Counts

| status | count |
| --- | ---: |
| cpu_scs_fallback | 556 |
| direct_1x1 | 228 |
| final_masked_hungarian_repair | 8 |
| hungarian_repair | 16 |
| masked_hungarian_repair | 16 |

## Grouped Metrics

| group | accuracy | drop | candidate retention | same-component retention | candidate reduction | component cost reduction | invariant pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ambiguous_affinity_topk_partition_only_k1 | 0.9444 | 0.0000 | 0.9167 | 0.9444 | 0.7766 | 0.9967 | 1.0000 |
| ambiguous_affinity_topk_partition_only_k2 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.5093 | 0.3229 | 1.0000 |
| ambiguous_affinity_topk_partition_only_k3 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.2662 | 0.0000 | 1.0000 |
| ambiguous_affinity_topk_strict_masked_pruning_k1 | 0.8889 | 0.0556 | 0.9167 | 0.9444 | 0.7766 | 0.9967 | 1.0000 |
| ambiguous_affinity_topk_strict_masked_pruning_k2 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.5093 | 0.3229 | 1.0000 |
| ambiguous_affinity_topk_strict_masked_pruning_k3 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.2662 | 0.0000 | 1.0000 |
| ambiguous_full_gm_partition_only_k1 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| ambiguous_full_gm_partition_only_k2 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| ambiguous_full_gm_partition_only_k3 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| ambiguous_full_gm_strict_masked_pruning_k1 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| ambiguous_full_gm_strict_masked_pruning_k2 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| ambiguous_full_gm_strict_masked_pruning_k3 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| ambiguous_random_topk_partition_only_k1 | 0.5972 | 0.3472 | 0.3889 | 0.5972 | 0.7037 | 0.8162 | 1.0000 |
| ambiguous_random_topk_partition_only_k2 | 0.9444 | 0.0000 | 0.5694 | 1.0000 | 0.4699 | 0.0000 | 1.0000 |
| ambiguous_random_topk_partition_only_k3 | 0.9444 | 0.0000 | 0.8750 | 1.0000 | 0.2523 | 0.0000 | 1.0000 |
| ambiguous_random_topk_strict_masked_pruning_k1 | 0.3333 | 0.6111 | 0.3889 | 0.5972 | 0.7037 | 0.8162 | 1.0000 |
| ambiguous_random_topk_strict_masked_pruning_k2 | 0.4306 | 0.5139 | 0.5694 | 1.0000 | 0.4699 | 0.0000 | 1.0000 |
| ambiguous_random_topk_strict_masked_pruning_k3 | 0.7778 | 0.1667 | 0.8750 | 1.0000 | 0.2523 | 0.0000 | 1.0000 |
| ambiguous_sensitivity_topk_partition_only_k1 | 0.9167 | 0.0278 | 0.8194 | 1.0000 | 0.7465 | 0.9912 | 1.0000 |
| ambiguous_sensitivity_topk_partition_only_k2 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.4954 | 0.3133 | 1.0000 |
| ambiguous_sensitivity_topk_partition_only_k3 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.2384 | 0.0000 | 1.0000 |
| ambiguous_sensitivity_topk_strict_masked_pruning_k1 | 0.6389 | 0.3056 | 0.8194 | 1.0000 | 0.7465 | 0.9912 | 1.0000 |
| ambiguous_sensitivity_topk_strict_masked_pruning_k2 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.4954 | 0.3133 | 1.0000 |
| ambiguous_sensitivity_topk_strict_masked_pruning_k3 | 0.9444 | 0.0000 | 1.0000 | 1.0000 | 0.2384 | 0.0000 | 1.0000 |
| easy_affinity_topk_partition_only_k1 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.7917 | 0.9994 | 1.0000 |
| easy_affinity_topk_partition_only_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.5000 | 0.3133 | 1.0000 |
| easy_affinity_topk_partition_only_k3 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.2569 | 0.0000 | 1.0000 |
| easy_affinity_topk_strict_masked_pruning_k1 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.7917 | 0.9994 | 1.0000 |
| easy_affinity_topk_strict_masked_pruning_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.5000 | 0.3133 | 1.0000 |
| easy_affinity_topk_strict_masked_pruning_k3 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.2569 | 0.0000 | 1.0000 |
| easy_full_gm_partition_only_k1 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| easy_full_gm_partition_only_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| easy_full_gm_partition_only_k3 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| easy_full_gm_strict_masked_pruning_k1 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| easy_full_gm_strict_masked_pruning_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| easy_full_gm_strict_masked_pruning_k3 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| easy_random_topk_partition_only_k1 | 0.3750 | 0.6250 | 0.1944 | 0.3750 | 0.7037 | 0.8162 | 1.0000 |
| easy_random_topk_partition_only_k2 | 1.0000 | 0.0000 | 0.4444 | 1.0000 | 0.4699 | 0.0000 | 1.0000 |
| easy_random_topk_partition_only_k3 | 1.0000 | 0.0000 | 0.7361 | 1.0000 | 0.2523 | 0.0000 | 1.0000 |
| easy_random_topk_strict_masked_pruning_k1 | 0.1667 | 0.8333 | 0.1944 | 0.3750 | 0.7037 | 0.8162 | 1.0000 |
| easy_random_topk_strict_masked_pruning_k2 | 0.3194 | 0.6806 | 0.4444 | 1.0000 | 0.4699 | 0.0000 | 1.0000 |
| easy_random_topk_strict_masked_pruning_k3 | 0.6389 | 0.3611 | 0.7361 | 1.0000 | 0.2523 | 0.0000 | 1.0000 |
| easy_sensitivity_topk_partition_only_k1 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.7917 | 0.9994 | 1.0000 |
| easy_sensitivity_topk_partition_only_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.4653 | 0.0000 | 1.0000 |
| easy_sensitivity_topk_partition_only_k3 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.2245 | 0.0000 | 1.0000 |
| easy_sensitivity_topk_strict_masked_pruning_k1 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.7917 | 0.9994 | 1.0000 |
| easy_sensitivity_topk_strict_masked_pruning_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.4653 | 0.0000 | 1.0000 |
| easy_sensitivity_topk_strict_masked_pruning_k3 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.2245 | 0.0000 | 1.0000 |

## Interpretation

Previous random_topk contradiction fixed under strict mode: True.
In partition-only mode, candidate GT-pair retention and final accuracy can differ when GT endpoints remain in the same component.
In strict masked pruning mode, assignments are hard-constrained to retained candidate edges.

## Warnings And Limitations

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
- CPU SCS fallback was used and recorded explicitly.
- Hungarian repair components: 40.
- Final repair passes: 8.
- NaN count: 0.
- Inf count: 0.
- Ground truth was used only for evaluation metrics and invariant checks.

## Stage 2 Readiness

Stage 2 MOT pairwise integration is now safe to start as a pairwise adapter step, with both partition-only and strict-masked metrics kept separate. Full MOT sequence partitioning and tracking remain out of scope here.
