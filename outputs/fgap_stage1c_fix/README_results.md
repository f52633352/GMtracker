# Stage 1C-Fix Candidate Pruning Results

Stage 1C-Fix was needed because the original Stage 1C quick run used retained candidate edges mainly to build connected components. Local GraphNet then matched complete source-target pairs inside a component, so accuracy could exceed candidate-level GT retention.

`partition_only` uses candidate edges only to form components. Its relevant retention metric is `gt_same_component_retention`.
`strict_masked_pruning` treats candidate edges as hard constraints. Final assignments must be a subset of retained candidates, and accuracy cannot exceed `candidate_gt_pair_retention`.

Original GMTracker source files were not modified. Full graph matching and equal-size local components still use the Stage 1A debug adapter.
Sensitivity operators: mean_mask.
Sensitivity aggregation: mean.
Reranking enabled: False.

## Solver Status Counts

| status | count |
| --- | ---: |
| cpu_scs_fallback | 34 |

## Grouped Metrics

| group | accuracy | drop | candidate retention | same-component retention | candidate reduction | component cost reduction | invariant pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ambiguous_affinity_topk_partition_only_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.5000 | 0.9688 | 1.0000 |
| ambiguous_affinity_topk_strict_masked_pruning_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.5000 | 0.9688 | 1.0000 |
| ambiguous_full_gm_partition_only_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| ambiguous_full_gm_strict_masked_pruning_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| ambiguous_random_topk_partition_only_k2 | 1.0000 | 0.0000 | 0.5000 | 1.0000 | 0.3125 | 0.0000 | 1.0000 |
| ambiguous_random_topk_strict_masked_pruning_k2 | 0.2500 | 0.7500 | 0.5000 | 1.0000 | 0.3125 | 0.0000 | 1.0000 |
| ambiguous_sensitivity_topk_partition_only_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.5000 | 0.9688 | 1.0000 |
| ambiguous_sensitivity_topk_strict_masked_pruning_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.5000 | 0.9688 | 1.0000 |
| easy_affinity_topk_partition_only_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.3750 | 0.0000 | 1.0000 |
| easy_affinity_topk_strict_masked_pruning_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.3750 | 0.0000 | 1.0000 |
| easy_full_gm_partition_only_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| easy_full_gm_strict_masked_pruning_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| easy_random_topk_partition_only_k2 | 1.0000 | 0.0000 | 0.2500 | 1.0000 | 0.3125 | 0.0000 | 1.0000 |
| easy_random_topk_strict_masked_pruning_k2 | 0.2500 | 0.7500 | 0.2500 | 1.0000 | 0.3125 | 0.0000 | 1.0000 |
| easy_sensitivity_topk_partition_only_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.3750 | 0.0000 | 1.0000 |
| easy_sensitivity_topk_strict_masked_pruning_k2 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.3750 | 0.0000 | 1.0000 |

## Interpretation

Previous random_topk contradiction fixed under strict mode: True.
In partition-only mode, candidate GT-pair retention and final accuracy can differ when GT endpoints remain in the same component.
In strict masked pruning mode, assignments are hard-constrained to retained candidate edges.

## Warnings And Limitations

No warnings.
- CPU SCS fallback was used and recorded explicitly.
- Hungarian repair components: 0.
- Final repair passes: 0.
- NaN count: 0.
- Inf count: 0.
- Ground truth was used only for evaluation metrics and invariant checks.

## Stage 2 Readiness

Stage 2 MOT pairwise integration is now safe to start as a pairwise adapter step, with both partition-only and strict-masked metrics kept separate. Full MOT sequence partitioning and tracking remain out of scope here.
