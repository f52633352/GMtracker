# Sensitivity Partition Verification Report

Current status before this step: `SENSITIVITY_PIPELINE_STATUS: PARTIAL`.

PARTITION_PIPELINE_STATUS: PASS_PROXY_SENSITIVITY

## Inputs

- Loaded `node_sensitivity.csv`, `edge_sensitivity.csv`, and `sensitivity_summary.csv`.
- Sensitivity is measured from clean-vs-forgotten GraphNet output shift, not copied from importance.
- Sensitivity source: hard_assignment_one_hot_proxy
- Partition score source: measured_node_edge_sensitivity

## Partition

- Algorithm: sensitivity_seed_grow_high_edge_preserve
- High-sensitivity edges cut rate mean: 0.89453125
- Low-sensitivity edges cut rate mean: 0.8980101062734805
- High-sensitivity edges preserved preferentially: True
- Total subgraphs: 24

## Local GraphNet Matching

- Local GraphNet matching succeeds: True
- Protected GraphNet.forward used rate mean: 1.0
- Backend shim used rate mean: 1.0
- Fallback solver used: False

## Aggregation

- Aggregation succeeds: True
- Conflict count total: 0

## Validity

- Valid for full method: False
- Valid for proxy partition verification: True
- Remaining blockers before Full FAPMatcher: Student ScanNet feature adapter not resolved; relaxed GraphNet score map / distribution not available; full ScanNet metrics not tuned or reported.
- Metric tuning can start: True
