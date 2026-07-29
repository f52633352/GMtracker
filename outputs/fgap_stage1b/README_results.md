# Stage 1B Node Forgetting Probe Results

Stage 1B perturbed one source or target node feature at a time on deterministic synthetic cases, reran the Stage 1A `run_graphnet_debug` adapter, and measured output sensitivity from score-map and assignment changes.

Original GMTracker source files were not modified. The probe uses `experiments/fgap_stage1/gmtracker_debug_adapter.py`.
Checkpoint directory: none.
Cross-graph mode: identity_cross_graph_no_checkpoint.
Reranking enabled: False.

## Solver Status Counts

| status | count |
| --- | ---: |
| cpu_scs_fallback | 34 |

## Baseline Accuracy

| mode | accuracy |
| --- | ---: |
| ambiguous | 1.0000 |
| easy | 1.0000 |

## Sensitivity Diagnostics

| mode/operator/side | sensitivity std | score L1 top-bottom gap | accuracy-delta top-bottom gap |
| --- | ---: | ---: | ---: |
| ambiguous_gaussian_noise_src | 0.276487 | 0.021913 | 0.000000 |
| ambiguous_gaussian_noise_tgt | 0.327427 | 0.046284 | 0.000000 |
| ambiguous_mean_mask_src | 0.294961 | 0.027906 | 0.000000 |
| ambiguous_mean_mask_tgt | 0.364964 | 0.030935 | 0.500000 |
| easy_gaussian_noise_src | 0.287916 | 0.007553 | 0.000000 |
| easy_gaussian_noise_tgt | 0.293042 | 0.004233 | 0.000000 |
| easy_mean_mask_src | 0.323343 | 0.014693 | 0.000000 |
| easy_mean_mask_tgt | 0.298458 | 0.014251 | 0.000000 |

## Warnings And Limitations

- spearman_constant_vector
- CPU SCS fallback was used and recorded explicitly.
- NaN count: 0.
- Inf count: 0.
- These probes do not use ground truth to choose perturbations; accuracy deltas are diagnostics only.

## Stage 1C Readiness

Stage 1C candidate pruning is ready to start if baseline accuracy is acceptable, perturbation runs did not produce NaN/Inf, and at least some case/operator/side groups have non-constant sensitivity.
