# Stage 2H Motion Switch Control

Command: `python experiments\fgap_stage2\run_stage2h_motion_switch_control.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-04 --max_frames 10 --max_age 100 --n_init 1 --operator mean_mask --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies adaptive_k_affinity_motion_union --base_k 2 --max_k 4 --gamma_iou 0.25 --low_iou_threshold 0.01 --low_raw_cosine_threshold 0.30 --low_affinity_margin 0.03 --low_score_margin 0.03 --output_dir outputs\fgap_stage3b_remaining_sequences_MOT17-04_10f`
Original GMTracker source files modified: no.
Caveat: controlled internal evaluation, not official MOTChallenge benchmark.

## Overall Deltas

| strategy | dMOTA | dIDF1 | dSwitches |
| --- | ---: | ---: | ---: |

## Safety

| strategy | sequence | cand red | fallback | invariant | repair | NaN/Inf |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| baseline_full_gm_adapter | MOT17-04 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_affinity_motion_union | MOT17-04 | 0.7204 | 0.0000 | 1.0000 | 0.0000 | 0/0 |

## Conclusion

stage3_paper_table_preparation_safe: false