# Stage42B Fixed Metric Parser Report

## Official eval_lgr aggregate

- status: `MISSING_EVAL_LGR_LOG`
- source: `D:\coding\C\GMTracker\outputs\fgap_stage42b_linux_geotransformer_runtime_restore\official_geotransformer_baseline\raw_logs\geotransformer_eval_lgr.log`
- missing metrics: `['PIR', 'FMR', 'IR', 'RR', 'mean_RRE', 'mean_RTE', 'median_RRE', 'median_RTE']`


## Preserved test.py summary

- status: `MISSING_TEST_PY_LOG`
- source kind: `test_py_pair_generation_summary`
- source: `D:\coding\C\GMTracker\outputs\fgap_stage42b_linux_geotransformer_runtime_restore\official_geotransformer_baseline\raw_logs\geotransformer_test.log`


## Guardrails

- Pair-level `test.py` lines are not accepted as official aggregate metrics.
- `test.py` final CRIT summary is preserved separately as pair generation summary.
- Missing aggregate lines are reported as blockers instead of backfilled.
