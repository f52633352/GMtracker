# Stage 2F-Fix Switch Regression Diagnostic

Command: `python experiments\fgap_stage2\run_stage2f_switch_fix.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-02 MOT17-05 MOT17-09 MOT17-10 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies sensitivity_topk_fixed_k2 sensitivity_topk_adaptive_k sensitivity_affinity_union_k2 --base_k 2 --max_k 4 --low_margin_threshold 0.05 --low_score_margin_threshold 0.05 --output_dir outputs\fgap_stage2f_switch_fix_validation`
Original GMTracker source files modified: no.
Caveat: controlled internal metric evaluation, not official MOTChallenge benchmark.

## Checkpoints

- `MOT17-02`: `experiments\static\params\0001\fold2`
- `MOT17-05`: `experiments\moving\params\0001\fold2`
- `MOT17-09`: `experiments\static\params\0001\fold2`
- `MOT17-10`: `experiments\moving\params\0001\fold2`

## Strategy Metric Table

| strategy | sequence | MOTA | IDF1 | switches | misses | FP | precision | recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_full_gm_adapter | MOT17-02 | 0.7231 | 0.8131 | 0 | 319 | 0 | 1.0000 | 0.7231 |
| sensitivity_topk_fixed_k2 | MOT17-02 | 0.7179 | 0.8101 | 6 | 319 | 0 | 1.0000 | 0.7231 |
| sensitivity_topk_adaptive_k | MOT17-02 | 0.7205 | 0.8121 | 3 | 319 | 0 | 1.0000 | 0.7231 |
| sensitivity_affinity_union_k2 | MOT17-02 | 0.7205 | 0.8121 | 3 | 319 | 0 | 1.0000 | 0.7231 |
| baseline_full_gm_adapter | MOT17-05 | 0.5315 | 0.5430 | 6 | 195 | 0 | 1.0000 | 0.5455 |
| sensitivity_topk_fixed_k2 | MOT17-05 | 0.5315 | 0.5460 | 6 | 195 | 0 | 1.0000 | 0.5455 |
| sensitivity_topk_adaptive_k | MOT17-05 | 0.5315 | 0.5430 | 6 | 195 | 0 | 1.0000 | 0.5455 |
| sensitivity_affinity_union_k2 | MOT17-05 | 0.5315 | 0.5430 | 6 | 195 | 0 | 1.0000 | 0.5455 |
| baseline_full_gm_adapter | MOT17-09 | 0.8125 | 0.8903 | 0 | 66 | 0 | 1.0000 | 0.8125 |
| sensitivity_topk_fixed_k2 | MOT17-09 | 0.8125 | 0.8903 | 0 | 66 | 0 | 1.0000 | 0.8125 |
| sensitivity_topk_adaptive_k | MOT17-09 | 0.8125 | 0.8903 | 0 | 66 | 0 | 1.0000 | 0.8125 |
| sensitivity_affinity_union_k2 | MOT17-09 | 0.8125 | 0.8903 | 0 | 66 | 0 | 1.0000 | 0.8125 |
| baseline_full_gm_adapter | MOT17-10 | 0.8649 | 0.8723 | 9 | 127 | 0 | 1.0000 | 0.8739 |
| sensitivity_topk_fixed_k2 | MOT17-10 | 0.8491 | 0.8193 | 25 | 127 | 0 | 1.0000 | 0.8739 |
| sensitivity_topk_adaptive_k | MOT17-10 | 0.8610 | 0.8638 | 13 | 127 | 0 | 1.0000 | 0.8739 |
| sensitivity_affinity_union_k2 | MOT17-10 | 0.8560 | 0.8331 | 18 | 127 | 0 | 1.0000 | 0.8739 |
| baseline_full_gm_adapter | OVERALL | 0.7330 | 0.7797 | 15 | 707 | 0 | 1.0000 | 0.7387 |
| sensitivity_topk_fixed_k2 | OVERALL | 0.7277 | 0.7664 | 37 | 707 | 0 | 1.0000 | 0.7387 |
| sensitivity_topk_adaptive_k | OVERALL | 0.7314 | 0.7773 | 22 | 707 | 0 | 1.0000 | 0.7387 |
| sensitivity_affinity_union_k2 | OVERALL | 0.7301 | 0.7696 | 27 | 707 | 0 | 1.0000 | 0.7387 |

## Strategy Comparison

| strategy | sequence | dMOTA | dIDF1 | dSwitches | dMisses | interpretation |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| sensitivity_affinity_union_k2 | MOT17-02 | -0.0026 | -0.0010 | +3 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |
| sensitivity_topk_adaptive_k | MOT17-02 | -0.0026 | -0.0010 | +3 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |
| sensitivity_topk_fixed_k2 | MOT17-02 | -0.0052 | -0.0030 | +6 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |
| sensitivity_affinity_union_k2 | MOT17-05 | +0.0000 | +0.0000 | +0 | +0 | MOTA_tie;IDF1_tie;switches_tie |
| sensitivity_topk_adaptive_k | MOT17-05 | +0.0000 | +0.0000 | +0 | +0 | MOTA_tie;IDF1_tie;switches_tie |
| sensitivity_topk_fixed_k2 | MOT17-05 | +0.0000 | +0.0030 | +0 | +0 | MOTA_tie;IDF1_improved;switches_tie |
| sensitivity_affinity_union_k2 | MOT17-09 | +0.0000 | +0.0000 | +0 | +0 | MOTA_tie;IDF1_tie;switches_tie |
| sensitivity_topk_adaptive_k | MOT17-09 | +0.0000 | +0.0000 | +0 | +0 | MOTA_tie;IDF1_tie;switches_tie |
| sensitivity_topk_fixed_k2 | MOT17-09 | +0.0000 | +0.0000 | +0 | +0 | MOTA_tie;IDF1_tie;switches_tie |
| sensitivity_affinity_union_k2 | MOT17-10 | -0.0089 | -0.0392 | +9 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |
| sensitivity_topk_adaptive_k | MOT17-10 | -0.0040 | -0.0085 | +4 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |
| sensitivity_topk_fixed_k2 | MOT17-10 | -0.0159 | -0.0530 | +16 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |
| sensitivity_affinity_union_k2 | OVERALL | -0.0029 | -0.0101 | +12 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |
| sensitivity_topk_adaptive_k | OVERALL | -0.0016 | -0.0024 | +7 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |
| sensitivity_topk_fixed_k2 | OVERALL | -0.0053 | -0.0133 | +22 | +0 | MOTA_worsened;IDF1_worsened;switches_increased |

## Pruning Summary

| strategy | sequence | cand red | cost red | invariant | subset | repair | fallback | final k | agreement | NaN/Inf |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline_full_gm_adapter | MOT17-02 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 1.0000 | 0/0 |
| sensitivity_topk_fixed_k2 | MOT17-02 | 0.8299 | 0.2323 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 0.9918 | 0/0 |
| sensitivity_topk_adaptive_k | MOT17-02 | 0.6699 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 3.96 | 0.9960 | 0/0 |
| sensitivity_affinity_union_k2 | MOT17-02 | 0.7863 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 0.9960 | 0/0 |
| baseline_full_gm_adapter | MOT17-05 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 1.0000 | 0/0 |
| sensitivity_topk_fixed_k2 | MOT17-05 | 0.4442 | 0.2884 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 0.9900 | 0/0 |
| sensitivity_topk_adaptive_k | MOT17-05 | 0.1366 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 3.96 | 1.0000 | 0/0 |
| sensitivity_affinity_union_k2 | MOT17-05 | 0.3672 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 1.0000 | 0/0 |
| baseline_full_gm_adapter | MOT17-09 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 1.0000 | 0/0 |
| sensitivity_topk_fixed_k2 | MOT17-09 | 0.5872 | 0.3045 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 1.0000 | 0/0 |
| sensitivity_topk_adaptive_k | MOT17-09 | 0.1964 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 3.96 | 1.0000 | 0/0 |
| sensitivity_affinity_union_k2 | MOT17-09 | 0.5182 | 0.0729 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 1.0000 | 0/0 |
| baseline_full_gm_adapter | MOT17-10 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 1.0000 | 0/0 |
| sensitivity_topk_fixed_k2 | MOT17-10 | 0.8386 | 0.1814 | 1.0000 | 1.0000 | 0.0200 | 0.0000 | 2.00 | 0.9129 | 0/0 |
| sensitivity_topk_adaptive_k | MOT17-10 | 0.7014 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 3.96 | 0.9387 | 0/0 |
| sensitivity_affinity_union_k2 | MOT17-10 | 0.8093 | 0.0265 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.00 | 0.9261 | 0/0 |

## MOT17-10 Diagnosis

Frame diagnostics written for 147 risk/difference frames; 19 rows have positive approximate switch delta.

| frame | strategy | switch_delta | agreement | final_k | fallback | note |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| 10 | sensitivity_topk_fixed_k2 | 5 | 0.5200 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 11 | sensitivity_topk_fixed_k2 | 5 | 0.8000 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 13 | sensitivity_topk_fixed_k2 | 4 | 0.7143 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 14 | sensitivity_topk_fixed_k2 | 2 | 0.8000 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 41 | sensitivity_topk_fixed_k2 | 3 | 0.5652 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 50 | sensitivity_topk_fixed_k2 | 4 | 0.5833 | 2 | False | switch_delta_positive;agreement_below_one;low_margin;baseline_output_diff |
| 10 | sensitivity_topk_adaptive_k | 1 | 0.8095 | 4 | False | switch_delta_positive;agreement_below_one;adaptive_k_changed;low_margin;baseline_output_diff |
| 41 | sensitivity_topk_adaptive_k | 1 | 0.8000 | 4 | False | switch_delta_positive;agreement_below_one;adaptive_k_changed;low_margin;baseline_output_diff |
| 42 | sensitivity_topk_adaptive_k | 2 | 1.0000 | 4 | False | switch_delta_positive;adaptive_k_changed;low_margin;baseline_output_diff |
| 44 | sensitivity_topk_adaptive_k | 3 | 0.7273 | 4 | False | switch_delta_positive;agreement_below_one;adaptive_k_changed;low_margin;baseline_output_diff |

## Strategy Selection

| strategy | fixes switch regression | dIDF1 | dMOTA | dSwitches | cand red | fallback | recommended | reason |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| sensitivity_affinity_union_k2 | False | -0.0392 | -0.0089 | +9 | 0.8093 | 0.0000 | False | IDF1_drop_too_large |
| sensitivity_topk_adaptive_k | True | -0.0085 | -0.0040 | +4 | 0.7014 | 0.0000 | True | passes_MOT17_10_screen |
| sensitivity_topk_fixed_k2 | False | -0.0530 | -0.0159 | +16 | 0.8386 | 0.0000 | False | switch_delta_not_better_than_fixed;IDF1_drop_too_large |

## Conclusion

recommended_strategy: `sensitivity_topk_adaptive_k`
stage3_paper_table_preparation_safe: true