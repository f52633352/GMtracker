# Stage 2F-Fix Switch Regression Diagnostic

Command: `python experiments\fgap_stage2\run_stage2f_switch_fix.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-10 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies sensitivity_topk_fixed_k2 affinity_topk_fixed_k2 sensitivity_topk_adaptive_k sensitivity_affinity_union_k2 sensitivity_safe_fullgm_fallback --base_k 2 --max_k 4 --low_margin_threshold 0.05 --low_score_margin_threshold 0.05 --output_dir outputs\fgap_stage2f_switch_fix`
Original GMTracker source files modified: no.
Caveat: controlled internal metric evaluation, not official MOTChallenge benchmark.

## Checkpoints

- `MOT17-10`: `experiments\moving\params\0001\fold2`

## Strategy Metric Table

| strategy | sequence | MOTA | IDF1 | switches | misses | FP | precision | recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_full_gm_adapter | MOT17-10 | 0.8649 | 0.8723 | 9 | 127 | 0 | 1.0000 | 0.8739 |
| sensitivity_topk_fixed_k2 | MOT17-10 | 0.8491 | 0.8193 | 25 | 127 | 0 | 1.0000 | 0.8739 |
| affinity_topk_fixed_k2 | MOT17-10 | 0.8491 | 0.8235 | 25 | 127 | 0 | 1.0000 | 0.8739 |
| sensitivity_topk_adaptive_k | MOT17-10 | 0.8610 | 0.8638 | 13 | 127 | 0 | 1.0000 | 0.8739 |
| sensitivity_affinity_union_k2 | MOT17-10 | 0.8560 | 0.8331 | 18 | 127 | 0 | 1.0000 | 0.8739 |
| sensitivity_safe_fullgm_fallback | MOT17-10 | 0.8649 | 0.8723 | 9 | 127 | 0 | 1.0000 | 0.8739 |

## Strategy Comparison

| strategy | sequence | dMOTA | dIDF1 | dSwitches | dMisses | interpretation |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| affinity_topk_fixed_k2 | MOT17-10 | -0.0159 | -0.0488 | +16 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |
| sensitivity_affinity_union_k2 | MOT17-10 | -0.0089 | -0.0392 | +9 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |
| sensitivity_safe_fullgm_fallback | MOT17-10 | +0.0000 | +0.0000 | +0 | +0 | MOTA_tie;IDF1_tie;switches_tie |
| sensitivity_topk_adaptive_k | MOT17-10 | -0.0040 | -0.0085 | +4 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |
| sensitivity_topk_fixed_k2 | MOT17-10 | -0.0159 | -0.0530 | +16 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |

## Pruning Summary

| strategy | sequence | cand red | cost red | invariant | subset | repair | fallback | final k | agreement | NaN/Inf |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline_full_gm_adapter | MOT17-10 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 1.0000 | 0/0 |
| sensitivity_topk_fixed_k2 | MOT17-10 | 0.8386 | 0.1814 | 1.0000 | 1.0000 | 0.0200 | 0.0000 | 2.00 | 0.9129 | 0/0 |
| affinity_topk_fixed_k2 | MOT17-10 | 0.8415 | 0.2759 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 0.9171 | 0/0 |
| sensitivity_topk_adaptive_k | MOT17-10 | 0.7014 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 3.96 | 0.9387 | 0/0 |
| sensitivity_affinity_union_k2 | MOT17-10 | 0.8093 | 0.0265 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 0.9261 | 0/0 |
| sensitivity_safe_fullgm_fallback | MOT17-10 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.9800 | 2.00 | 1.0000 | 0/0 |

## MOT17-10 Diagnosis

Frame diagnostics written for 245 risk/difference frames; 28 rows have positive approximate switch delta.

| frame | strategy | switch_delta | agreement | final_k | fallback | note |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| 10 | sensitivity_topk_fixed_k2 | 5 | 0.5200 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 11 | sensitivity_topk_fixed_k2 | 5 | 0.8000 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 13 | sensitivity_topk_fixed_k2 | 4 | 0.7143 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 14 | sensitivity_topk_fixed_k2 | 2 | 0.8000 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 41 | sensitivity_topk_fixed_k2 | 3 | 0.5652 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 50 | sensitivity_topk_fixed_k2 | 4 | 0.5833 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 10 | affinity_topk_fixed_k2 | 3 | 0.6522 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 11 | affinity_topk_fixed_k2 | 2 | 1.0000 | 2 | False | switch_delta_positive;low_margin;baseline_output_diff |
| 13 | affinity_topk_fixed_k2 | 2 | 0.8000 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 41 | affinity_topk_fixed_k2 | 2 | 0.7143 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |

## Strategy Selection

| strategy | fixes switch regression | dIDF1 | dMOTA | dSwitches | cand red | fallback | recommended | reason |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| affinity_topk_fixed_k2 | False | -0.0488 | -0.0159 | +16 | 0.8415 | 0.0000 | False | switch_delta_not_better_than_fixed;IDF1_drop_too_large |
| sensitivity_affinity_union_k2 | False | -0.0392 | -0.0089 | +9 | 0.8093 | 0.0000 | False | IDF1_drop_too_large |
| sensitivity_safe_fullgm_fallback | True | +0.0000 | +0.0000 | +0 | 0.0000 | 0.9800 | False | candidate_reduction_too_low;fallback_rate_too_high |
| sensitivity_topk_adaptive_k | True | -0.0085 | -0.0040 | +4 | 0.7014 | 0.0000 | True | passes_MOT17_10_screen |
| sensitivity_topk_fixed_k2 | False | -0.0530 | -0.0159 | +16 | 0.8386 | 0.0000 | False | switch_delta_not_better_than_fixed;IDF1_drop_too_large |

## Conclusion

recommended_strategy: `sensitivity_topk_adaptive_k`
stage3_paper_table_preparation_safe: false

## Four-Sequence Validation

Validation command:

`python experiments\fgap_stage2\run_stage2f_switch_fix.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-02 MOT17-05 MOT17-09 MOT17-10 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies sensitivity_topk_fixed_k2 sensitivity_topk_adaptive_k sensitivity_affinity_union_k2 --base_k 2 --max_k 4 --low_margin_threshold 0.05 --low_score_margin_threshold 0.05 --output_dir outputs\fgap_stage2f_switch_fix_validation`

| strategy | overall dMOTA | overall dIDF1 | overall dSwitches | candidate reduction | repair rate | invariant | NaN/Inf |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| sensitivity_topk_fixed_k2 | -0.0053 | -0.0133 | +22 | 0.6750 | 0.0050 | 1.0000 | 0/0 |
| sensitivity_topk_adaptive_k | -0.0016 | -0.0024 | +7 | 0.4261 | 0.0000 | 1.0000 | 0/0 |
| sensitivity_affinity_union_k2 | -0.0029 | -0.0101 | +12 | 0.6202 | 0.0000 | 1.0000 | 0/0 |

Adaptive-k is the best mitigation: it reduces the fixed-k overall switch increase from +22 to +7 and shrinks the overall IDF1 drop from -0.0133 to -0.0024 while preserving 42.61% candidate reduction. It still increases switches relative to baseline, so Stage 3 paper table preparation is not safe as a metric-preservation claim yet. The current safe claim remains narrower: adaptive FGAP reduces candidate space with clean invariants, but full tracking metric preservation needs more switch-risk control.
