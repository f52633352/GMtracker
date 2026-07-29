# Stage 2H Motion Switch Control

Command: `python experiments/fgap_stage2/run_stage2h_motion_switch_control.py --mot_root D:\coding\C\MOT17\train --npy_root D:\coding\C\GMTracker\npytrain_gt --sequences MOT17-02 MOT17-05 MOT17-09 MOT17-10 --max_frames 20 --strategies adaptive_k_affinity_motion_union --output_dir D:\coding\C\GMTracker\outputs\fgap_stage38c_lightweight_mot17_smoke\stage38c_c_baseline_stage33a_sanity\stage2h_lightweight_runner`
Original GMTracker source files modified: no.
Caveat: controlled internal evaluation, not official MOTChallenge benchmark.

## Overall Deltas

| strategy | dMOTA | dIDF1 | dSwitches |
| --- | ---: | ---: | ---: |
| adaptive_k_affinity_motion_union | +0.0000 | +0.0000 | +0 |

## Safety

| strategy | sequence | cand red | fallback | invariant | repair | NaN/Inf |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| baseline_full_gm_adapter | MOT17-02 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_affinity_motion_union | MOT17-02 | 0.5316 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| baseline_full_gm_adapter | MOT17-05 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_affinity_motion_union | MOT17-05 | 0.0962 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| baseline_full_gm_adapter | MOT17-09 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_affinity_motion_union | MOT17-09 | 0.2705 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| baseline_full_gm_adapter | MOT17-10 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| adaptive_k_affinity_motion_union | MOT17-10 | 0.5855 | 0.0000 | 1.0000 | 0.0000 | 0/0 |

## Conclusion

stage3_paper_table_preparation_safe: true