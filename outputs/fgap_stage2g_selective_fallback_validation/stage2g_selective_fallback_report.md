# Stage 2G Selective Fallback Risk Tuning

Command: `python experiments\fgap_stage2\run_stage2g_selective_fallback.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-02 MOT17-05 MOT17-09 MOT17-10 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies sensitivity_topk_adaptive_k adaptive_k_expand_on_risk --base_k 2 --max_k 4 --risk_threshold_conservative 2 --risk_threshold_moderate 1 --low_affinity_margin 0.03 --low_mean_affinity_margin 0.06 --low_score_margin 0.03 --low_mean_score_margin 0.06 --max_allowed_fallback_rate 0.30 --output_dir outputs\fgap_stage2g_selective_fallback_validation`
Original GMTracker source files modified: no.
Caveat: controlled internal MOT-style evaluation, not official MOTChallenge benchmark.

## Metric Results

| strategy | sequence | MOTA | IDF1 | switches | misses | FP | precision | recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_full_gm_adapter | MOT17-02 | 0.7231 | 0.8131 | 0 | 319 | 0 | 1.0000 | 0.7231 |
| sensitivity_topk_adaptive_k | MOT17-02 | 0.7205 | 0.8121 | 3 | 319 | 0 | 1.0000 | 0.7231 |
| adaptive_k_expand_on_risk | MOT17-02 | 0.7205 | 0.8121 | 3 | 319 | 0 | 1.0000 | 0.7231 |
| baseline_full_gm_adapter | MOT17-05 | 0.5315 | 0.5430 | 6 | 195 | 0 | 1.0000 | 0.5455 |
| sensitivity_topk_adaptive_k | MOT17-05 | 0.5315 | 0.5430 | 6 | 195 | 0 | 1.0000 | 0.5455 |
| adaptive_k_expand_on_risk | MOT17-05 | 0.5315 | 0.5430 | 6 | 195 | 0 | 1.0000 | 0.5455 |
| baseline_full_gm_adapter | MOT17-09 | 0.8125 | 0.8903 | 0 | 66 | 0 | 1.0000 | 0.8125 |
| sensitivity_topk_adaptive_k | MOT17-09 | 0.8125 | 0.8903 | 0 | 66 | 0 | 1.0000 | 0.8125 |
| adaptive_k_expand_on_risk | MOT17-09 | 0.8125 | 0.8903 | 0 | 66 | 0 | 1.0000 | 0.8125 |
| baseline_full_gm_adapter | MOT17-10 | 0.8649 | 0.8723 | 9 | 127 | 0 | 1.0000 | 0.8739 |
| sensitivity_topk_adaptive_k | MOT17-10 | 0.8610 | 0.8638 | 13 | 127 | 0 | 1.0000 | 0.8739 |
| adaptive_k_expand_on_risk | MOT17-10 | 0.8600 | 0.8702 | 14 | 127 | 0 | 1.0000 | 0.8739 |
| baseline_full_gm_adapter | OVERALL | 0.7330 | 0.7797 | 15 | 707 | 0 | 1.0000 | 0.7387 |
| sensitivity_topk_adaptive_k | OVERALL | 0.7314 | 0.7773 | 22 | 707 | 0 | 1.0000 | 0.7387 |
| adaptive_k_expand_on_risk | OVERALL | 0.7311 | 0.7789 | 23 | 707 | 0 | 1.0000 | 0.7387 |

## Deltas vs Baseline

| strategy | sequence | dMOTA | dIDF1 | dSwitches | dMisses |
| --- | --- | ---: | ---: | ---: | ---: |
| adaptive_k_expand_on_risk | MOT17-02 | -0.0026 | -0.0010 | +3 | +0 |
| sensitivity_topk_adaptive_k | MOT17-02 | -0.0026 | -0.0010 | +3 | +0 |
| adaptive_k_expand_on_risk | MOT17-05 | +0.0000 | +0.0000 | +0 | +0 |
| sensitivity_topk_adaptive_k | MOT17-05 | +0.0000 | +0.0000 | +0 | +0 |
| adaptive_k_expand_on_risk | MOT17-09 | +0.0000 | +0.0000 | +0 | +0 |
| sensitivity_topk_adaptive_k | MOT17-09 | +0.0000 | +0.0000 | +0 | +0 |
| adaptive_k_expand_on_risk | MOT17-10 | -0.0050 | -0.0021 | +5 | +0 |
| sensitivity_topk_adaptive_k | MOT17-10 | -0.0040 | -0.0085 | +4 | +0 |
| adaptive_k_expand_on_risk | OVERALL | -0.0019 | -0.0008 | +8 | +0 |
| sensitivity_topk_adaptive_k | OVERALL | -0.0016 | -0.0024 | +7 | +0 |

## Pruning Safety

| strategy | sequence | cand red | cost red | invariant | subset | repair | fallback | risk | final k | agreement | NaN/Inf |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline_full_gm_adapter | MOT17-02 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.00 | 2.00 | 1.0000 | 0/0 |
| sensitivity_topk_adaptive_k | MOT17-02 | 0.6699 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.62 | 3.96 | 0.9960 | 0/0 |
| adaptive_k_expand_on_risk | MOT17-02 | 0.5969 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.62 | 4.94 | 0.9960 | 0/0 |
| baseline_full_gm_adapter | MOT17-05 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.00 | 2.00 | 1.0000 | 0/0 |
| sensitivity_topk_adaptive_k | MOT17-05 | 0.1366 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 3.02 | 3.96 | 1.0000 | 0/0 |
| adaptive_k_expand_on_risk | MOT17-05 | 0.0655 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 3.02 | 4.94 | 1.0000 | 0/0 |
| baseline_full_gm_adapter | MOT17-09 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.00 | 2.00 | 1.0000 | 0/0 |
| sensitivity_topk_adaptive_k | MOT17-09 | 0.1964 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.92 | 3.96 | 1.0000 | 0/0 |
| adaptive_k_expand_on_risk | MOT17-09 | 0.0550 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.92 | 4.94 | 1.0000 | 0/0 |
| baseline_full_gm_adapter | MOT17-10 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.00 | 2.00 | 1.0000 | 0/0 |
| sensitivity_topk_adaptive_k | MOT17-10 | 0.7014 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 3.16 | 3.96 | 0.9387 | 0/0 |
| adaptive_k_expand_on_risk | MOT17-10 | 0.6361 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 3.12 | 4.94 | 0.9460 | 0/0 |

## Strategy Selection

| strategy | dMOTA | dIDF1 | dSwitches | cand red | fallback | selected | reason |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| adaptive_k_expand_on_risk | -0.0050 | -0.0021 | +5 | 0.6361 | 0.0000 | False | switch_delta_above_target;IDF1_drop_above_target;MOTA_drop_above_target |
| sensitivity_topk_adaptive_k | -0.0040 | -0.0085 | +4 | 0.7014 | 0.0000 | False | switch_delta_above_target;IDF1_drop_above_target;MOTA_drop_above_target |

## Conclusion

stage3_paper_table_preparation_safe: false