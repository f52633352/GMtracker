# Stage 2D Tracking Smoke Report

Command: `python experiments\fgap_stage2\run_stage2d_tracking_smoke.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-05 MOT17-09 --max_frames 100 --min_confidence 0.0 --max_age 100 --n_init 1 --fgap_k 2 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --modes baseline_original fgap_dry_log fgap_strict --output_dir outputs\fgap_stage2d_tracking_smoke`
Runtime reduction: none.
Original GMTracker source files modified: no.
Tracker backend: `minimal_experimental_track_manager`.
Baseline association: `baseline_full_gm_adapter`.

## Data and Checkpoints

- MOT root: `D:\coding\C\MOT17\train`
- NPY root: `npytrain_gt`
- Sequences: `MOT17-05, MOT17-09`
- `MOT17-05` checkpoint: `experiments\moving\params\0001\fold2`
- `MOT17-09` checkpoint: `experiments\static\params\0001\fold2`

## Summary

| sequence | mode | frames | matches | created | deleted | active | cand red | cost red | agreement | invariant | subset | purity | switches | outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17-05 | baseline_original | 100 | 398 | 8 | 0 | 7.81 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.7124 | 14 | 406 |
| MOT17-05 | fgap_dry_log | 100 | 398 | 8 | 0 | 7.81 | 0.3770 | 0.2028 | 0.9305 | 1.0000 | 1.0000 | 0.7124 | 14 | 406 |
| MOT17-05 | fgap_strict | 100 | 398 | 8 | 0 | 7.81 | 0.3771 | 0.1229 | 0.9414 | 1.0000 | 1.0000 | 0.6706 | 20 | 406 |
| MOT17-09 | baseline_original | 100 | 629 | 8 | 0 | 7.15 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9621 | 2 | 637 |
| MOT17-09 | fgap_dry_log | 100 | 629 | 8 | 0 | 7.15 | 0.6215 | 0.2448 | 0.9871 | 1.0000 | 1.0000 | 0.9621 | 2 | 637 |
| MOT17-09 | fgap_strict | 100 | 629 | 8 | 0 | 7.15 | 0.6215 | 0.2627 | 0.9783 | 1.0000 | 1.0000 | 0.8710 | 4 | 637 |

## Safety Checks

- Baseline vs dry-log output equality: True
- Failure frame rows: 314
- These are smoke metrics only; no IDF1, MOTA, or HOTA was computed.

## Failure Frames

| sequence | frame | mode | reasons |
| --- | ---: | --- | --- |
| MOT17-05 | 2 | fgap_dry_log | repair_used |
| MOT17-05 | 3 | fgap_dry_log | repair_used |
| MOT17-05 | 8 | fgap_dry_log | repair_used |
| MOT17-05 | 10 | fgap_dry_log | repair_used |
| MOT17-05 | 15 | fgap_dry_log | repair_used |
| MOT17-05 | 16 | fgap_dry_log | repair_used |
| MOT17-05 | 17 | fgap_dry_log | repair_used |
| MOT17-05 | 18 | fgap_dry_log | repair_used |
| MOT17-05 | 19 | fgap_dry_log | repair_used |
| MOT17-05 | 20 | fgap_dry_log | repair_used |
| MOT17-05 | 21 | fgap_dry_log | repair_used |
| MOT17-05 | 22 | fgap_dry_log | repair_used |
| MOT17-05 | 23 | fgap_dry_log | repair_used |
| MOT17-05 | 24 | fgap_dry_log | repair_used |
| MOT17-05 | 25 | fgap_dry_log | repair_used |
| MOT17-05 | 26 | fgap_dry_log | repair_used |
| MOT17-05 | 27 | fgap_dry_log | repair_used |
| MOT17-05 | 28 | fgap_dry_log | repair_used |
| MOT17-05 | 29 | fgap_dry_log | repair_used |
| MOT17-05 | 30 | fgap_dry_log | repair_used |
| MOT17-05 | 31 | fgap_dry_log | repair_used |
| MOT17-05 | 32 | fgap_dry_log | repair_used |
| MOT17-05 | 33 | fgap_dry_log | repair_used |
| MOT17-05 | 34 | fgap_dry_log | repair_used |
| MOT17-05 | 35 | fgap_dry_log | repair_used |
| MOT17-05 | 36 | fgap_dry_log | repair_used |
| MOT17-05 | 37 | fgap_dry_log | repair_used |
| MOT17-05 | 38 | fgap_dry_log | repair_used |
| MOT17-05 | 39 | fgap_dry_log | repair_used |
| MOT17-05 | 40 | fgap_dry_log | repair_used |
| MOT17-05 | 41 | fgap_dry_log | repair_used |
| MOT17-05 | 42 | fgap_dry_log | repair_used |
| MOT17-05 | 43 | fgap_dry_log | repair_used |
| MOT17-05 | 44 | fgap_dry_log | repair_used |
| MOT17-05 | 45 | fgap_dry_log | repair_used |
| MOT17-05 | 46 | fgap_dry_log | repair_used |
| MOT17-05 | 47 | fgap_dry_log | repair_used |
| MOT17-05 | 48 | fgap_dry_log | repair_used |
| MOT17-05 | 49 | fgap_dry_log | repair_used |
| MOT17-05 | 50 | fgap_dry_log | repair_used |
| MOT17-05 | 51 | fgap_dry_log | repair_used |
| MOT17-05 | 52 | fgap_dry_log | repair_used |
| MOT17-05 | 53 | fgap_dry_log | repair_used |
| MOT17-05 | 54 | fgap_dry_log | repair_used |
| MOT17-05 | 55 | fgap_dry_log | repair_used |
| MOT17-05 | 56 | fgap_dry_log | repair_used |
| MOT17-05 | 57 | fgap_dry_log | repair_used |
| MOT17-05 | 58 | fgap_dry_log | repair_used |
| MOT17-05 | 59 | fgap_dry_log | repair_used |
| MOT17-05 | 60 | fgap_dry_log | repair_used |

## Conclusion

ready_for_stage2E_metric_eval: false
This is only an integration smoke test. It does not claim tracking improvement or official MOT performance.