# Stage 2E Controlled MOT-Style Metric Evaluation

Command: `python experiments\fgap_stage2\run_stage2e_metric_eval.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-05 MOT17-09 --max_frames 50 --max_age 100 --n_init 1 --fgap_k 2 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --strategy sensitivity_topk_fixed --methods baseline_full_gm_adapter fgap_strict_sensitivity_topk_fixed --output_dir outputs\fgap_stage2e_metric_eval`
Original GMTracker source files modified: no.
Tracker backend: `minimal_experimental_track_manager` with `baseline_full_gm_adapter` and feasibility-aware FGAP strict assignment.

## Data

- MOT root: `D:\coding\C\MOT17\train`
- NPY root: `npytrain_gt`
- Sequences: `MOT17-05, MOT17-09`
- `MOT17-05` GT: `D:\coding\C\MOT17\train\MOT17-05-DPM\gt\gt.txt`; filter: frames in evaluated set; mark==1; class in [1]; kept rows: 429
- `MOT17-09` GT: `D:\coding\C\MOT17\train\MOT17-09-DPM\gt\gt.txt`; filter: frames in evaluated set; mark==1; class in [1]; kept rows: 352

## Checkpoints

- `MOT17-05`: `experiments\moving\params\0001\fold2`
- `MOT17-09`: `experiments\static\params\0001\fold2`

## Metric Results

| method | sequence | frames | MOTA | MOTP | IDF1 | IDP | IDR | FP | misses | switches | precision | recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_full_gm_adapter | MOT17-05 | 50 | 0.5315 | 0.0020 | 0.5430 | 0.7692 | 0.4196 | 0 | 195 | 6 | 1.0000 | 0.5455 |
| fgap_strict_sensitivity_topk_fixed | MOT17-05 | 50 | 0.5315 | 0.0000 | 0.5460 | 0.7735 | 0.4219 | 0 | 195 | 6 | 1.0000 | 0.5455 |
| baseline_full_gm_adapter | MOT17-09 | 50 | 0.8125 | 0.0000 | 0.8903 | 0.9930 | 0.8068 | 0 | 66 | 0 | 1.0000 | 0.8125 |
| fgap_strict_sensitivity_topk_fixed | MOT17-09 | 50 | 0.8125 | 0.0000 | 0.8903 | 0.9930 | 0.8068 | 0 | 66 | 0 | 1.0000 | 0.8125 |
| baseline_full_gm_adapter | OVERALL | 100 | 0.6720 | 0.0010 | 0.7166 | 0.8811 | 0.6132 | 0 | 261 | 6 | 1.0000 | 0.6790 |
| fgap_strict_sensitivity_topk_fixed | OVERALL | 100 | 0.6720 | 0.0000 | 0.7181 | 0.8833 | 0.6144 | 0 | 261 | 6 | 1.0000 | 0.6790 |

## FGAP Minus Baseline

| sequence | metric | baseline | fgap | delta | interpretation |
| --- | --- | ---: | ---: | ---: | --- |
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
| OVERALL | frames_evaluated | 100.0000 | 100.0000 | 0.0000 | higher_is_better |
| OVERALL | MOTA | 0.6720 | 0.6720 | 0.0000 | higher_is_better |
| OVERALL | MOTP | 0.0010 | 0.0000 | -0.0010 | lower_is_better |
| OVERALL | IDF1 | 0.7166 | 0.7181 | 0.0015 | higher_is_better |
| OVERALL | IDP | 0.8811 | 0.8833 | 0.0021 | higher_is_better |
| OVERALL | IDR | 0.6132 | 0.6144 | 0.0012 | higher_is_better |
| OVERALL | mostly_tracked | 9.0000 | 9.0000 | 0.0000 | higher_is_better |
| OVERALL | mostly_lost | 2.0000 | 3.0000 | 1.0000 | lower_is_better |
| OVERALL | false_positives | 0.0000 | 0.0000 | 0.0000 | lower_is_better |
| OVERALL | misses | 261.0000 | 261.0000 | 0.0000 | lower_is_better |
| OVERALL | id_switches | 6.0000 | 6.0000 | 0.0000 | lower_is_better |
| OVERALL | fragmentations | 12.0000 | 11.0000 | -1.0000 | lower_is_better |
| OVERALL | precision | 1.0000 | 1.0000 | 0.0000 | higher_is_better |
| OVERALL | recall | 0.6790 | 0.6790 | 0.0000 | higher_is_better |

## Pruning Stats

| method | sequence | frames | cand red | cost red | invariant | subset | repair rate | NaN/Inf | agreement | outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| baseline_full_gm_adapter | MOT17-05 | 50 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0/0 | 1.0000 | 234 |
| fgap_strict_sensitivity_topk_fixed | MOT17-05 | 50 | 0.4442 | 0.2884 | 1.0000 | 1.0000 | 0.0000 | 0/0 | 0.9900 | 234 |
| baseline_full_gm_adapter | MOT17-09 | 50 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0/0 | 1.0000 | 286 |
| fgap_strict_sensitivity_topk_fixed | MOT17-09 | 50 | 0.5872 | 0.3045 | 1.0000 | 1.0000 | 0.0000 | 0/0 | 1.0000 | 286 |

## Caveat

This is a controlled internal MOT-style evaluation using labeled GT feature files and an experimental/minimal tracker path. It is not an official MOTChallenge benchmark result.

## Conclusion

ready_for_stage2F_larger_metric_eval: true