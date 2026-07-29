# Stage 10C ScanNet Baseline vs Stage 8 FAPMatcher Gap

## Available Baseline

- baseline: SuperGlue-Sanity-RecoveredConvention
- result_type: external_baseline_sanity
- AUC@5/10/20: 11.66140174635457/22.520842399521353/27.927087866427343
- P/MS: 68.72021809766294/18.055555555555554

## Stage 8L FAPMatcher

- method: Stage8L-Balanced
- AUC@5/10/20: 0.0/0.0/0.0
- P/MS: 21.875/21.875
- Candidate Reduction: 0.5

## Explanation

The available SuperGlue sanity baseline is much stronger than Stage 8L FAPMatcher on the same recovered metric protocol. This does not prove FAPMatcher is weak in the original paper setting; it shows that Stage 8 FAPMatcher was integrated into a frozen MOT-style GraphNet adapter rather than into a reproduced ScanNet image-matching backbone.
