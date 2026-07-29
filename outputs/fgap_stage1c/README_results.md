# Stage 1C Candidate Pruning Results

Stage 1C used Stage 1B node sensitivity scores to prune source-target candidate pairs before local graph matching on deterministic equal-size synthetic cases.

Original GMTracker source files were not modified. Full graph matching and equal-size local components use the Stage 1A debug adapter.
Sensitivity operators: mean_mask.
Sensitivity aggregation: mean.
Reranking enabled: False.

## Solver Status Counts

| status | count |
| --- | ---: |
| cpu_scs_fallback | 26 |

## Candidate Reduction And Accuracy

| group | accuracy | accuracy drop | candidate reduction | GT pair retention | cost reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| ambiguous_affinity_topk_k2 | 1.0000 | 0.0000 | 0.5000 | 1.0000 | 0.9688 |
| ambiguous_full_gm_k2 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| ambiguous_random_topk_k2 | 1.0000 | 0.0000 | 0.3125 | 0.5000 | 0.0000 |
| ambiguous_sensitivity_topk_k2 | 1.0000 | 0.0000 | 0.5000 | 1.0000 | 0.9688 |
| easy_affinity_topk_k2 | 1.0000 | 0.0000 | 0.3750 | 1.0000 | 0.0000 |
| easy_full_gm_k2 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| easy_random_topk_k2 | 1.0000 | 0.0000 | 0.3125 | 0.2500 | 0.0000 |
| easy_sensitivity_topk_k2 | 1.0000 | 0.0000 | 0.3750 | 1.0000 | 0.0000 |

## Warnings And Limitations

No warnings.
- CPU SCS fallback was used and recorded explicitly.
- Hungarian repair components: 0.
- Final repair passes: 0.
- NaN count: 0.
- Inf count: 0.
- Ground truth was used only for evaluation metrics such as accuracy and GT pair retention.

## Stage 2 Readiness

Stage 2 MOT pairwise integration is ready only as a pairwise synthetic-to-MOT adapter step. Full sequence partitioning and tracking remain out of scope for Stage 1C.
