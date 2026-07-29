# Stage 2D Repair Fix Report

Command: `python experiments\fgap_stage2\run_stage2d_repair_fix.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-05 MOT17-09 --max_frames 50 --min_confidence 0.0 --max_age 100 --n_init 1 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies sensitivity_topk_fixed sensitivity_topk_adaptive_min_degree sensitivity_topk_adaptive_k affinity_topk_fixed --base_k 2 --min_degree 2 --max_k 4 --modes fgap_dry_log fgap_strict --output_dir outputs\fgap_stage2d_repair_fix`
Runtime reduction: max_frames reduced to 50 after the 100-frame command timed out.
Original GMTracker source files modified: no.

## Data and Checkpoints

- MOT root: `D:\coding\C\MOT17\train`
- NPY root: `npytrain_gt`
- Sequences: `MOT17-05, MOT17-09`
- `MOT17-05` checkpoint: `experiments\moving\params\0001\fold2`
- `MOT17-09` checkpoint: `experiments\static\params\0001\fold2`

## Diagnosis

The frequent Stage 2D repair count is primarily caused by rectangular online track/detection association components being counted as repair even when the retained candidate graph has a feasible masked matching. The repair-fix diagnostics separate feasible rectangular masked assignment from true no-covering-matching repair.

## Strategy Summary

| sequence | mode | strategy | frames | repair rate | cand red | cost red | agreement | retained baseline | invariant | subset | purity | switches |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17-05 | fgap_dry_log | affinity_topk_fixed | 50 | 0.0000 | 0.4323 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8151 | 10 |
| MOT17-05 | fgap_dry_log | sensitivity_topk_adaptive_k | 50 | 0.0000 | 0.4446 | 0.2705 | 0.9900 | 0.9967 | 1.0000 | 1.0000 | 0.8151 | 10 |
| MOT17-05 | fgap_dry_log | sensitivity_topk_adaptive_min_degree | 50 | 0.0000 | 0.4446 | 0.2705 | 0.9900 | 0.9967 | 1.0000 | 1.0000 | 0.8151 | 10 |
| MOT17-05 | fgap_dry_log | sensitivity_topk_fixed | 50 | 0.0000 | 0.4446 | 0.2705 | 0.9900 | 0.9967 | 1.0000 | 1.0000 | 0.8151 | 10 |
| MOT17-05 | fgap_strict | affinity_topk_fixed | 50 | 0.0000 | 0.4323 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8151 | 10 |
| MOT17-05 | fgap_strict | sensitivity_topk_adaptive_k | 50 | 0.0000 | 0.4442 | 0.2884 | 0.9900 | 0.9967 | 1.0000 | 1.0000 | 0.8210 | 10 |
| MOT17-05 | fgap_strict | sensitivity_topk_adaptive_min_degree | 50 | 0.0000 | 0.4442 | 0.2884 | 0.9900 | 0.9967 | 1.0000 | 1.0000 | 0.8210 | 10 |
| MOT17-05 | fgap_strict | sensitivity_topk_fixed | 50 | 0.0000 | 0.4442 | 0.2884 | 0.9900 | 0.9967 | 1.0000 | 1.0000 | 0.8210 | 10 |
| MOT17-09 | fgap_dry_log | affinity_topk_fixed | 50 | 0.0000 | 0.6036 | 0.2993 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9592 | 1 |
| MOT17-09 | fgap_dry_log | sensitivity_topk_adaptive_k | 50 | 0.0000 | 0.5872 | 0.3045 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9592 | 1 |
| MOT17-09 | fgap_dry_log | sensitivity_topk_adaptive_min_degree | 50 | 0.0000 | 0.5872 | 0.3045 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9592 | 1 |
| MOT17-09 | fgap_dry_log | sensitivity_topk_fixed | 50 | 0.0000 | 0.5872 | 0.3045 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9592 | 1 |
| MOT17-09 | fgap_strict | affinity_topk_fixed | 50 | 0.0000 | 0.6036 | 0.2993 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9592 | 1 |
| MOT17-09 | fgap_strict | sensitivity_topk_adaptive_k | 50 | 0.0000 | 0.5872 | 0.3045 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9592 | 1 |
| MOT17-09 | fgap_strict | sensitivity_topk_adaptive_min_degree | 50 | 0.0000 | 0.5872 | 0.3045 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9592 | 1 |
| MOT17-09 | fgap_strict | sensitivity_topk_fixed | 50 | 0.0000 | 0.5872 | 0.3045 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9592 | 1 |

## Strategy Comparison

| strategy | repair reduction | candidate reduction loss | cost reduction loss | agreement gain | id switch delta | purity delta | recommended | reason |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| affinity_topk_fixed | 0.0000 | -0.0023 | 0.1468 | 0.0050 | 0.0000 | -0.0030 | True | passes_stage2e_smoke_thresholds |
| sensitivity_topk_adaptive_k | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | True | passes_stage2e_smoke_thresholds |
| sensitivity_topk_adaptive_min_degree | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | True | passes_stage2e_smoke_thresholds |
| sensitivity_topk_fixed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | True | passes_stage2e_smoke_thresholds |

## Conclusion

Recommended strategy: `sensitivity_topk_fixed`
ready_for_stage2E_official_metric_eval: true
This remains a smoke diagnostic. No IDF1, MOTA, HOTA, or official MOTChallenge evaluation was computed.