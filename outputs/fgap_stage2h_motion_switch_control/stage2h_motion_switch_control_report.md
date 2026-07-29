# Stage 2H Motion Switch Control

Command: `python experiments\fgap_stage2\run_stage2h_motion_switch_control.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-02 MOT17-05 MOT17-09 MOT17-10 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies adaptive_k_expand_on_risk adaptive_k_expand_on_risk_bbox_iou adaptive_k_motion_guarded adaptive_k_affinity_motion_union --base_k 2 --max_k 4 --gamma_iou 0.25 --low_iou_threshold 0.01 --low_raw_cosine_threshold 0.30 --low_affinity_margin 0.03 --low_score_margin 0.03 --output_dir outputs\fgap_stage2h_motion_switch_control`
Original GMTracker source files modified: no.
Caveat: controlled internal evaluation, not official MOTChallenge benchmark.

## Overall Deltas

| strategy | dMOTA | dIDF1 | dSwitches |
| --- | ---: | ---: | ---: |
| adaptive_k_affinity_motion_union | +0.0003 | -0.0010 | -1 |
| adaptive_k_expand_on_risk | -0.0019 | -0.0008 | +8 |
| adaptive_k_expand_on_risk_bbox_iou | +0.0003 | -0.0034 | -1 |
| adaptive_k_motion_guarded | -0.0019 | -0.0008 | +8 |

## Safety

| strategy | sequence | cand red | fallback | invariant | repair | NaN/Inf |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| baseline_full_gm_adapter | MOT17-02 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_expand_on_risk | MOT17-02 | 0.5969 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_expand_on_risk_bbox_iou | MOT17-02 | 0.5988 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_motion_guarded | MOT17-02 | 0.5969 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_affinity_motion_union | MOT17-02 | 0.5497 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| baseline_full_gm_adapter | MOT17-05 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_expand_on_risk | MOT17-05 | 0.0655 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_expand_on_risk_bbox_iou | MOT17-05 | 0.0639 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_motion_guarded | MOT17-05 | 0.0655 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_affinity_motion_union | MOT17-05 | 0.0493 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| baseline_full_gm_adapter | MOT17-09 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_expand_on_risk | MOT17-09 | 0.1776 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_expand_on_risk_bbox_iou | MOT17-09 | 0.1790 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_motion_guarded | MOT17-09 | 0.1776 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_affinity_motion_union | MOT17-09 | 0.1244 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| baseline_full_gm_adapter | MOT17-10 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_expand_on_risk | MOT17-10 | 0.6361 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_expand_on_risk_bbox_iou | MOT17-10 | 0.6380 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_motion_guarded | MOT17-10 | 0.6361 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_affinity_motion_union | MOT17-10 | 0.5969 | 0.0000 | 1.0000 | 0.0000 | 0/0 |

## Conclusion

Recommended strategy: `adaptive_k_affinity_motion_union`.

This strategy meets the Stage 2H pass criteria on the four-sequence controlled validation: overall dSwitches = -1, dIDF1 = -0.0010, dMOTA = +0.0003, no fallback, invariant pass rate = 1.0000, NaN/Inf = 0/0, and mean candidate reduction across sequences is approximately 0.3301. The result is still a controlled internal MOT-style evaluation, not an official MOTChallenge benchmark.

stage3_paper_table_preparation_safe: true
