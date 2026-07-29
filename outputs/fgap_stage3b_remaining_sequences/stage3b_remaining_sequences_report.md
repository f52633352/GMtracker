# Stage 3B Remaining Sequences Report

This is a controlled internal MOT-style evaluation, not an official MOTChallenge benchmark result.

## Commands Run

The combined remaining-sequence command timed out after 30 minutes. MOT17-04 was then attempted separately at 50, 30, and 10 frames and still timed out. MOT17-11 and MOT17-13 completed at 50 frames each:

```powershell
python experiments\fgap_stage2\run_stage2h_motion_switch_control.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-11 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies adaptive_k_affinity_motion_union --base_k 2 --max_k 4 --gamma_iou 0.25 --low_iou_threshold 0.01 --low_raw_cosine_threshold 0.30 --low_affinity_margin 0.03 --low_score_margin 0.03 --output_dir outputs\fgap_stage3b_remaining_sequences_MOT17-11
python experiments\fgap_stage2\run_stage2h_motion_switch_control.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-13 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies adaptive_k_affinity_motion_union --base_k 2 --max_k 4 --gamma_iou 0.25 --low_iou_threshold 0.01 --low_raw_cosine_threshold 0.30 --low_affinity_margin 0.03 --low_score_margin 0.03 --output_dir outputs\fgap_stage3b_remaining_sequences_MOT17-13
```

Original GMTracker source files were not modified.

## Checkpoints

Static sequences use `experiments\static\params\0001\fold2`; moving sequences use `experiments\moving\params\0001\fold2`.

## Metric Deltas

| sequence | dMOTA | dIDF1 | dSwitches | dMisses | dFP | interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| MOT17-04 | NA | NA | NA | NA | NA | runtime_blocked_no_metrics |
| MOT17-11 | -0.0052287582 | 0.0535211268 | 4.0 | 0.0 | 0.0 | switches_increased |
| MOT17-13 | -0.0099277978 | -0.0357142857 | 11.0 | 0.0 | 0.0 | regressed_IDF1 |

## Pruning Safety

| sequence | candidate_reduction | invariant_pass_rate | repair_rate | fallback_rate | NaN_count | Inf_count | baseline_agreement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MOT17-04 | NA | NA | NA | NA | NA | NA | NA |
| MOT17-11 | 0.46642489801864806 | 1.0 | 0.0 | 0.0 | 0 | 0 | 0.9898412698412699 |
| MOT17-13 | 0.6330102376476324 | 1.0 | 0.0 | 0.0 | 0 | 0 | 0.953286956521739 |

## Conclusion

MOT17-11 completed cleanly and improved IDF1, but increased switches by 4. MOT17-13 completed cleanly but regressed IDF1 and switches. MOT17-04 remains runtime-blocked in this environment, so the remaining-sequence pass is incomplete.
