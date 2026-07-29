# MOT Paper-Metric Alignment

This is a controlled internal MOT-style evaluation, not an official MOTChallenge result.

- Result setting used: `stage2h_motion_switch_control`
- Metric source: `outputs\fgap_stage2h_motion_switch_control\strategy_metric_results.csv`
- Pruning source: `outputs\fgap_stage2h_motion_switch_control\pruning_safety_summary.csv`
- Computed/collected: MOTA, IDF1, FP, FN/misses, IDs, fragments, precision, recall, candidate reduction, component cost reduction, repair rate, invariant pass rate.
- NA: HOTA, MT, ML.
- HOTA reason: HOTA unavailable in current controlled evaluator; motmetrics-style result only.
- MT/ML reason: controlled evaluator did not emit mostly-tracked/lost trajectory counts.

## Baseline vs FGAP Deltas

- MOT17-02: delta MOTA -0.0026, delta IDF1 -0.0010, delta IDs 3.0000
- MOT17-05: delta MOTA 0.0000, delta IDF1 0.0000, delta IDs 0.0000
- MOT17-09: delta MOTA 0.0000, delta IDF1 0.0000, delta IDs 0.0000
- MOT17-10: delta MOTA 0.0040, delta IDF1 -0.0032, delta IDs -4.0000
- OVERALL: delta MOTA 0.0003, delta IDF1 -0.0010, delta IDs -1.0000

## Caveat

- controlled internal MOT-style evaluation, not official MOTChallenge result.