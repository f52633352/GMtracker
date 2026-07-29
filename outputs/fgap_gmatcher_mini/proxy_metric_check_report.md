# Proxy Partition Metric Check Report

Current status before this run: `PARTITION_PIPELINE_STATUS: PASS_PROXY_SENSITIVITY`.

PROXY_METRIC_STATUS: PASS_WITH_PARTITION_WEAKNESS

- Requested pairs: 3
- Evaluated pairs: 3
- Pair split: first pairs with existing measured sensitivity in `outputs/fgap_gmatcher_mini`.
- Protected source diff: NO_PROTECTED_SOURCE_DIFF
- Fallback solver used: False
- AUC/P/MS are computed from actual predicted matches using ScanNet pair intrinsics and relative pose.

## Method Summary

| method | AUC@5 | AUC@10 | AUC@20 | P | MS | Cand.Red. |
|---|---:|---:|---:|---:|---:|---:|
| AffinityPartition-Ablation | 0.0000 | 0.0000 | 0.0000 | 0.0156 | 0.0156 | 0.8750 |
| RandomPartition-Ablation | 0.0000 | 0.0000 | 0.0000 | 0.0312 | 0.0312 | 0.8750 |
| SensitivityPartition-Proxy | 0.0000 | 0.0000 | 0.0000 | 0.0260 | 0.0260 | 0.8750 |
| UnpartitionedGraphNet | 0.0000 | 0.0000 | 0.0000 | 0.0156 | 0.0156 | 0.0000 |

## Partition Quality

| method | high cut | low cut | low-high | strength |
|---|---:|---:|---:|---|
| AffinityPartition-Ablation | 0.8620 | 0.8615 | -0.0005 | NONE_OR_REVERSED |
| RandomPartition-Ablation | 0.8874 | 0.8876 | 0.0003 | WEAK |
| SensitivityPartition-Proxy | 0.8945 | 0.8980 | 0.0035 | WEAK |

## Conclusions

- SensitivityPartition-Proxy vs RandomPartition-Ablation on AUC@20: tie
- SensitivityPartition-Proxy vs AffinityPartition-Ablation on AUC@20: tie
- SensitivityPartition-Proxy maintains reasonable performance vs UnpartitionedGraphNet: True
- Candidate/search space reduced: True
- Cut preference strength: WEAK
- Current low-minus-high cut-rate: 0.0035
- Current partition algorithm needs adjustment: True
- Metric tuning can proceed: True

## Remaining Blockers Before Final Full FAPMatcher

- Student ScanNet feature adapter
- relaxed GraphNet score map / distribution
- hard-assignment proxy limitation
