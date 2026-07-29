# Stage 2H Motion Switch Control

Command: `python experiments\fgap_stage2\run_stage2h_motion_switch_control.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-04 MOT17-11 MOT17-13 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies adaptive_k_affinity_motion_union --base_k 2 --max_k 4 --gamma_iou 0.25 --low_iou_threshold 0.01 --low_raw_cosine_threshold 0.30 --low_affinity_margin 0.03 --low_score_margin 0.03 --output_dir outputs\fgap_stage3b_remaining_sequences`
Original GMTracker source files modified: no.
Caveat: controlled internal evaluation, not official MOTChallenge benchmark.

## Overall Deltas

| strategy | dMOTA | dIDF1 | dSwitches |
| --- | ---: | ---: | ---: |
| adaptive_k_affinity_motion_union | -0.0054 | +0.0058 | +17 |

## Safety

| strategy | sequence | cand red | fallback | invariant | repair | NaN/Inf |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| baseline_full_gm_adapter | MOT17-04 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_affinity_motion_union | MOT17-04 | 0.7757 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| baseline_full_gm_adapter | MOT17-11 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_affinity_motion_union | MOT17-11 | 0.4664 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| baseline_full_gm_adapter | MOT17-13 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_affinity_motion_union | MOT17-13 | 0.6330 | 0.0000 | 1.0000 | 0.0000 | 0/0 |

## Conclusion

stage3_paper_table_preparation_safe: false