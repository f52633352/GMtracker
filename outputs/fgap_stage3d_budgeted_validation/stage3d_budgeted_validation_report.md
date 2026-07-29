# Stage 3D Budgeted Sensitivity Validation

Command: `python experiments\fgap_stage3\run_stage3d_budgeted_validation.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-04 MOT17-09 --exact_frames_mot17_04 5 --exact_frames_mot17_09 10 --budgets 4 8 12 --max_age 100 --n_init 1 --operator mean_mask --reid_thr -1.1 --checkpoint_policy sequence_aware --strategy adaptive_k_affinity_motion_union --base_k 2 --max_k 4 --gamma_iou 0.25 --enable_cache --output_dir outputs\fgap_stage3d_budgeted_validation`

Original GMTracker source files modified: no.

Caveat: budgeted sensitivity is approximate and controlled internal only. It is not an official MOTChallenge benchmark result.

## Budget Summary

| sequence | budget | assign agreement | candidate Jaccard | top25 overlap | speedup | recommendation |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| MOT17-04 | 4 | 1.0000 | 0.5377 | 0.1125 | 16.07 | diagnostic_only |
| MOT17-04 | 8 | 1.0000 | 0.5399 | 0.1125 | 9.05 | diagnostic_only |
| MOT17-04 | 12 | 1.0000 | 0.5370 | 0.1125 | 6.15 | diagnostic_only |
| MOT17-09 | 4 | 1.0000 | 0.6821 | 0.2963 | 2.69 | diagnostic_only |
| MOT17-09 | 8 | 1.0000 | 0.7326 | 0.4074 | 1.39 | diagnostic_only |
| MOT17-09 | 12 | 1.0000 | 0.7887 | 0.5185 | 1.00 | diagnostic_only |

Selected budget: `none`

## Runtime Counters

- GraphNet calls: 794
- SCS calls: 794
- Model loads: 1
- Checkpoint loads: 1
- CPU SCS fallback calls: 794

## Conclusion

No budget met the validation criteria. Budgeted sensitivity should not be used in final controlled tracking tables.