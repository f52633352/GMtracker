# Stage 1A GraphPack Debug Results

Tested deterministic equal-size synthetic graph matching cases for n in the requested set.
Checkpoint mode: identity_cross_graph_no_checkpoint.
Checkpoint directory: none.
Reranking enabled: False.
CPU SCS fallback used: True.
Cholesky jitter used: False.

## Average Accuracy

| mode/n | accuracy |
| --- | ---: |
| ambiguous_n4 | 1.0000 |
| ambiguous_n6 | 0.8889 |
| easy_n4 | 1.0000 |
| easy_n6 | 1.0000 |

## Solver Status Counts

| status | count |
| --- | ---: |
| cpu_scs_fallback | 12 |

## Failures And Warnings

NaN/Inf failures: none.
Easy-mode accuracy warning: none.

## Stage 1B Readiness

Stage 1A is ready for the Stage 1B forgetting probe if all graphpacks were saved, no NaN/Inf values appeared, and easy-mode accuracy is acceptable.
