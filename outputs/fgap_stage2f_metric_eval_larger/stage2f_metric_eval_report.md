# Stage 2F Larger Controlled MOT-Style Metric Evaluation

Command: `python experiments\fgap_stage2\run_stage2e_metric_eval.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-02 MOT17-05 MOT17-09 MOT17-10 --max_frames 50 --max_age 100 --n_init 1 --fgap_k 2 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --strategy sensitivity_topk_fixed --methods baseline_full_gm_adapter fgap_strict_sensitivity_topk_fixed --output_dir outputs\fgap_stage2f_metric_eval_larger`
Runtime reduction: full 7-sequence run exceeded the 15-minute command limit; reduced to MOT17-02 MOT17-05 MOT17-09 MOT17-10 at 50 frames.
Original GMTracker source files modified: no.
Tracker backend: `minimal_experimental_track_manager` with `baseline_full_gm_adapter` and feasibility-aware FGAP strict assignment.

## Data

- MOT root: `D:\coding\C\MOT17\train`
- NPY root: `npytrain_gt`
- Sequences: `MOT17-02, MOT17-05, MOT17-09, MOT17-10`
- `MOT17-02` GT: `D:\coding\C\MOT17\train\MOT17-02-DPM\gt\gt.txt`; filter: frames in evaluated set; mark==1; class in [1]; kept rows: 1152
- `MOT17-05` GT: `D:\coding\C\MOT17\train\MOT17-05-DPM\gt\gt.txt`; filter: frames in evaluated set; mark==1; class in [1]; kept rows: 429
- `MOT17-09` GT: `D:\coding\C\MOT17\train\MOT17-09-DPM\gt\gt.txt`; filter: frames in evaluated set; mark==1; class in [1]; kept rows: 352
- `MOT17-10` GT: `D:\coding\C\MOT17\train\MOT17-10-DPM\gt\gt.txt`; filter: frames in evaluated set; mark==1; class in [1]; kept rows: 1007

## Checkpoints

- `MOT17-02`: `experiments\static\params\0001\fold2`
- `MOT17-05`: `experiments\moving\params\0001\fold2`
- `MOT17-09`: `experiments\static\params\0001\fold2`
- `MOT17-10`: `experiments\moving\params\0001\fold2`

## Metric Results

| method | sequence | frames | MOTA | MOTP | IDF1 | IDP | IDR | FP | misses | switches | precision | recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_full_gm_adapter | MOT17-02 | 50 | 0.7231 | 0.0000 | 0.8131 | 0.9688 | 0.7005 | 0 | 319 | 0 | 1.0000 | 0.7231 |
| fgap_strict_sensitivity_topk_fixed | MOT17-02 | 50 | 0.7179 | 0.0000 | 0.8101 | 0.9652 | 0.6979 | 0 | 319 | 6 | 1.0000 | 0.7231 |
| baseline_full_gm_adapter | MOT17-05 | 50 | 0.5315 | 0.0020 | 0.5430 | 0.7692 | 0.4196 | 0 | 195 | 6 | 1.0000 | 0.5455 |
| fgap_strict_sensitivity_topk_fixed | MOT17-05 | 50 | 0.5315 | 0.0000 | 0.5460 | 0.7735 | 0.4219 | 0 | 195 | 6 | 1.0000 | 0.5455 |
| baseline_full_gm_adapter | MOT17-09 | 50 | 0.8125 | 0.0000 | 0.8903 | 0.9930 | 0.8068 | 0 | 66 | 0 | 1.0000 | 0.8125 |
| fgap_strict_sensitivity_topk_fixed | MOT17-09 | 50 | 0.8125 | 0.0000 | 0.8903 | 0.9930 | 0.8068 | 0 | 66 | 0 | 1.0000 | 0.8125 |
| baseline_full_gm_adapter | MOT17-10 | 50 | 0.8649 | 0.0052 | 0.8723 | 0.9352 | 0.8173 | 0 | 127 | 9 | 1.0000 | 0.8739 |
| fgap_strict_sensitivity_topk_fixed | MOT17-10 | 50 | 0.8491 | 0.0111 | 0.8193 | 0.8784 | 0.7676 | 0 | 127 | 25 | 1.0000 | 0.8739 |
| baseline_full_gm_adapter | OVERALL | 200 | 0.7330 | 0.0018 | 0.7797 | 0.9166 | 0.6860 | 0 | 707 | 15 | 1.0000 | 0.7387 |
| fgap_strict_sensitivity_topk_fixed | OVERALL | 200 | 0.7277 | 0.0028 | 0.7664 | 0.9025 | 0.6736 | 0 | 707 | 37 | 1.0000 | 0.7387 |

## FGAP Minus Baseline

| sequence | metric | baseline | fgap | delta | interpretation |
| --- | --- | ---: | ---: | ---: | --- |
| MOT17-02 | frames_evaluated | 50.0000 | 50.0000 | 0.0000 | higher_is_better |
| MOT17-02 | MOTA | 0.7231 | 0.7179 | -0.0052 | higher_is_better |
| MOT17-02 | MOTP | 0.0000 | 0.0000 | 0.0000 | lower_is_better |
| MOT17-02 | IDF1 | 0.8131 | 0.8101 | -0.0030 | higher_is_better |
| MOT17-02 | IDP | 0.9688 | 0.9652 | -0.0036 | higher_is_better |
| MOT17-02 | IDR | 0.7005 | 0.6979 | -0.0026 | higher_is_better |
| MOT17-02 | mostly_tracked | 15.0000 | 15.0000 | 0.0000 | higher_is_better |
| MOT17-02 | mostly_lost | 5.0000 | 5.0000 | 0.0000 | lower_is_better |
| MOT17-02 | false_positives | 0.0000 | 0.0000 | 0.0000 | lower_is_better |
| MOT17-02 | misses | 319.0000 | 319.0000 | 0.0000 | lower_is_better |
| MOT17-02 | id_switches | 0.0000 | 6.0000 | 6.0000 | lower_is_better |
| MOT17-02 | fragmentations | 0.0000 | 0.0000 | 0.0000 | lower_is_better |
| MOT17-02 | precision | 1.0000 | 1.0000 | 0.0000 | higher_is_better |
| MOT17-02 | recall | 0.7231 | 0.7231 | 0.0000 | higher_is_better |
| MOT17-05 | frames_evaluated | 50.0000 | 50.0000 | 0.0000 | higher_is_better |
| MOT17-05 | MOTA | 0.5315 | 0.5315 | 0.0000 | higher_is_better |
| MOT17-05 | MOTP | 0.0020 | 0.0000 | -0.0020 | lower_is_better |
| MOT17-05 | IDF1 | 0.5430 | 0.5460 | 0.0030 | higher_is_better |
| MOT17-05 | IDP | 0.7692 | 0.7735 | 0.0043 | higher_is_better |
| MOT17-05 | IDR | 0.4196 | 0.4219 | 0.0023 | higher_is_better |
| MOT17-05 | mostly_tracked | 4.0000 | 4.0000 | 0.0000 | higher_is_better |
| MOT17-05 | mostly_lost | 1.0000 | 2.0000 | 1.0000 | lower_is_better |
| MOT17-05 | false_positives | 0.0000 | 0.0000 | 0.0000 | lower_is_better |
| MOT17-05 | misses | 195.0000 | 195.0000 | 0.0000 | lower_is_better |
| MOT17-05 | id_switches | 6.0000 | 6.0000 | 0.0000 | lower_is_better |
| MOT17-05 | fragmentations | 10.0000 | 9.0000 | -1.0000 | lower_is_better |
| MOT17-05 | precision | 1.0000 | 1.0000 | 0.0000 | higher_is_better |
| MOT17-05 | recall | 0.5455 | 0.5455 | 0.0000 | higher_is_better |
| MOT17-09 | frames_evaluated | 50.0000 | 50.0000 | 0.0000 | higher_is_better |
| MOT17-09 | MOTA | 0.8125 | 0.8125 | 0.0000 | higher_is_better |
| MOT17-09 | MOTP | 0.0000 | 0.0000 | 0.0000 | lower_is_better |
| MOT17-09 | IDF1 | 0.8903 | 0.8903 | 0.0000 | higher_is_better |
| MOT17-09 | IDP | 0.9930 | 0.9930 | 0.0000 | higher_is_better |
| MOT17-09 | IDR | 0.8068 | 0.8068 | 0.0000 | higher_is_better |
| MOT17-09 | mostly_tracked | 5.0000 | 5.0000 | 0.0000 | higher_is_better |
| MOT17-09 | mostly_lost | 1.0000 | 1.0000 | 0.0000 | lower_is_better |
| MOT17-09 | false_positives | 0.0000 | 0.0000 | 0.0000 | lower_is_better |
| MOT17-09 | misses | 66.0000 | 66.0000 | 0.0000 | lower_is_better |
| MOT17-09 | id_switches | 0.0000 | 0.0000 | 0.0000 | lower_is_better |
| MOT17-09 | fragmentations | 2.0000 | 2.0000 | 0.0000 | lower_is_better |
| MOT17-09 | precision | 1.0000 | 1.0000 | 0.0000 | higher_is_better |
| MOT17-09 | recall | 0.8125 | 0.8125 | 0.0000 | higher_is_better |
| MOT17-10 | frames_evaluated | 50.0000 | 50.0000 | 0.0000 | higher_is_better |
| MOT17-10 | MOTA | 0.8649 | 0.8491 | -0.0159 | higher_is_better |
| MOT17-10 | MOTP | 0.0052 | 0.0111 | 0.0058 | lower_is_better |
| MOT17-10 | IDF1 | 0.8723 | 0.8193 | -0.0530 | higher_is_better |
| MOT17-10 | IDP | 0.9352 | 0.8784 | -0.0568 | higher_is_better |
| MOT17-10 | IDR | 0.8173 | 0.7676 | -0.0497 | higher_is_better |
| MOT17-10 | mostly_tracked | 19.0000 | 18.0000 | -1.0000 | higher_is_better |
| MOT17-10 | mostly_lost | 0.0000 | 0.0000 | 0.0000 | lower_is_better |
| MOT17-10 | false_positives | 0.0000 | 0.0000 | 0.0000 | lower_is_better |
| MOT17-10 | misses | 127.0000 | 127.0000 | 0.0000 | lower_is_better |
| MOT17-10 | id_switches | 9.0000 | 25.0000 | 16.0000 | lower_is_better |
| MOT17-10 | fragmentations | 7.0000 | 10.0000 | 3.0000 | lower_is_better |
| MOT17-10 | precision | 1.0000 | 1.0000 | 0.0000 | higher_is_better |
| MOT17-10 | recall | 0.8739 | 0.8739 | 0.0000 | higher_is_better |
| OVERALL | frames_evaluated | 200.0000 | 200.0000 | 0.0000 | higher_is_better |
| OVERALL | MOTA | 0.7330 | 0.7277 | -0.0053 | higher_is_better |
| OVERALL | MOTP | 0.0018 | 0.0028 | 0.0010 | lower_is_better |
| OVERALL | IDF1 | 0.7797 | 0.7664 | -0.0133 | higher_is_better |
| OVERALL | IDP | 0.9166 | 0.9025 | -0.0140 | higher_is_better |
| OVERALL | IDR | 0.6860 | 0.6736 | -0.0125 | higher_is_better |
| OVERALL | mostly_tracked | 43.0000 | 42.0000 | -1.0000 | higher_is_better |
| OVERALL | mostly_lost | 7.0000 | 8.0000 | 1.0000 | lower_is_better |
| OVERALL | false_positives | 0.0000 | 0.0000 | 0.0000 | lower_is_better |
| OVERALL | misses | 707.0000 | 707.0000 | 0.0000 | lower_is_better |
| OVERALL | id_switches | 15.0000 | 37.0000 | 22.0000 | lower_is_better |
| OVERALL | fragmentations | 19.0000 | 21.0000 | 2.0000 | lower_is_better |
| OVERALL | precision | 1.0000 | 1.0000 | 0.0000 | higher_is_better |
| OVERALL | recall | 0.7387 | 0.7387 | 0.0000 | higher_is_better |

## Per-Sequence Conclusion

| sequence | MOTA | IDF1 | switches |
| --- | --- | --- | --- |
| MOT17-02 | worsened (-0.0052) | worsened (-0.0030) | worsened (+6) |
| MOT17-05 | tied (+0.0000) | improved (+0.0030) | tied (+0) |
| MOT17-09 | tied (+0.0000) | tied (+0.0000) | tied (+0) |
| MOT17-10 | worsened (-0.0159) | worsened (-0.0530) | worsened (+16) |
| OVERALL | worsened (-0.0053) | worsened (-0.0133) | worsened (+22) |

## Pruning Stats

| method | sequence | frames | cand red | cost red | invariant | subset | repair rate | NaN/Inf | agreement | outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| baseline_full_gm_adapter | MOT17-02 | 50 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0/0 | 1.0000 | 833 |
| fgap_strict_sensitivity_topk_fixed | MOT17-02 | 50 | 0.8299 | 0.2323 | 1.0000 | 1.0000 | 0.0000 | 0/0 | 0.9918 | 833 |
| baseline_full_gm_adapter | MOT17-05 | 50 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0/0 | 1.0000 | 234 |
| fgap_strict_sensitivity_topk_fixed | MOT17-05 | 50 | 0.4442 | 0.2884 | 1.0000 | 1.0000 | 0.0000 | 0/0 | 0.9900 | 234 |
| baseline_full_gm_adapter | MOT17-09 | 50 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0/0 | 1.0000 | 286 |
| fgap_strict_sensitivity_topk_fixed | MOT17-09 | 50 | 0.5872 | 0.3045 | 1.0000 | 1.0000 | 0.0000 | 0/0 | 1.0000 | 286 |
| baseline_full_gm_adapter | MOT17-10 | 50 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0/0 | 1.0000 | 880 |
| fgap_strict_sensitivity_topk_fixed | MOT17-10 | 50 | 0.8386 | 0.1814 | 1.0000 | 1.0000 | 0.0200 | 0/0 | 0.9129 | 880 |
| baseline_full_gm_adapter | OVERALL | 200 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0/0 | 1.0000 | 2233 |
| fgap_strict_sensitivity_topk_fixed | OVERALL | 200 | 0.6750 | 0.2516 | 1.0000 | 1.0000 | 0.0050 | 0/0 | 0.9737 | 2233 |

## Caveat

This is a controlled internal MOT-style evaluation using labeled GT feature files and an experimental/minimal tracker path. It is not an official MOTChallenge benchmark result.

## Conclusion

ready_for_stage3_paper_tables: false
Recommended claim: controlled internal efficiency-preservation result, not an official MOTChallenge benchmark claim.