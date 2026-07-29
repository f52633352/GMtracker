# Stage 2A MOT Pairwise Adapter

Stage 2A converts labeled MOT-style feature `.npy` files into pairwise tracklet-vs-detection graph matching cases. It reuses the Stage 1A GraphPack adapter, Stage 1B sensitivity probe, and Stage 1C fixed pruning modes.

This is not full MOT tracking. It does not compute IDF1, MOTA, HOTA, or modify GMTracker inference code.

Quick audit / run:

```bash
python experiments/fgap_stage2/run_stage2a_pairwise.py --quick
```

Manual run:

```bash
python experiments/fgap_stage2/run_stage2a_pairwise.py --mot_root data/MOT17/train --npy_root npy/npytrain --checkpoint_dir experiments/moving/params/0001/fold2 --sequences MOT17-05 MOT17-09 --max_cases 30 --min_nodes 3 --max_nodes 10 --history_window 30 --operators mean_mask gaussian_noise --k_values 1 2 3 --geometry_mode ones --output_dir outputs/fgap_stage2a_pairwise
```

If no usable labeled feature file is found, Stage 2A writes `data_audit.json` and `data_audit.md` and stops without fabricating results.

## Stage 2C Sequence Dry-Run

Stage 2C applies the same pairwise matching/pruning module over many GT-labeled frames using oracle-state tracklets. It is still not full tracking and does not compute MOTChallenge metrics.

Quick dry-run:

```bash
python experiments/fgap_stage2/run_stage2c_dryrun.py --mot_root D:/coding/C/MOT17/train --npy_root npytrain_gt --sequences MOT17-05 MOT17-09 --max_frames_per_sequence 40 --frame_stride 5 --min_nodes 3 --max_nodes 10 --history_window 30 --operators mean_mask --k_values 1 2 --methods full_gm random_topk affinity_topk sensitivity_topk --evaluation_modes strict_masked_pruning partition_only --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --output_dir outputs/fgap_stage2c_dryrun
```

## Stage 2D Tracking Smoke

Stage 2D runs a small online tracking smoke loop with an experimental track manager. It compares a baseline full-GM adapter, an FGAP dry-log mode that does not alter tracker state, and an FGAP strict mode that drives updates. Outputs are smoke artifacts only, not official MOTChallenge results.

Quick smoke:

```bash
python experiments/fgap_stage2/run_stage2d_tracking_smoke.py --mot_root D:/coding/C/MOT17/train --npy_root npytrain_gt --sequences MOT17-05 MOT17-09 --max_frames 100 --min_confidence 0.0 --max_age 100 --n_init 1 --fgap_k 2 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --modes baseline_original fgap_dry_log fgap_strict --output_dir outputs/fgap_stage2d_tracking_smoke
```

## Stage 2D Repair Fix

Stage 2D-fix diagnoses candidate/component repair usage in the tracking smoke loop and tests non-GT candidate expansion or feasibility-aware strategies. It still does not compute official MOT metrics.

Repair diagnostic:

```bash
python experiments/fgap_stage2/run_stage2d_repair_fix.py --mot_root D:/coding/C/MOT17/train --npy_root npytrain_gt --sequences MOT17-05 MOT17-09 --max_frames 50 --min_confidence 0.0 --max_age 100 --n_init 1 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies sensitivity_topk_fixed sensitivity_topk_adaptive_min_degree sensitivity_topk_adaptive_k affinity_topk_fixed --base_k 2 --min_degree 2 --max_k 4 --modes fgap_dry_log fgap_strict --output_dir outputs/fgap_stage2d_repair_fix
```

## Stage 2E Controlled MOT-Style Metrics

Stage 2E computes internal MOT-style metrics for the experimental tracker outputs. These metrics are controlled diagnostics, not official MOTChallenge benchmark results.

```bash
python experiments/fgap_stage2/run_stage2e_metric_eval.py --mot_root D:/coding/C/MOT17/train --npy_root npytrain_gt --sequences MOT17-05 MOT17-09 --max_frames 50 --max_age 100 --n_init 1 --fgap_k 2 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --strategy sensitivity_topk_fixed --methods baseline_full_gm_adapter fgap_strict_sensitivity_topk_fixed --output_dir outputs/fgap_stage2e_metric_eval
```

## Stage 2F Switch Fix

Stage 2F-fix diagnoses controlled MOT-style switch regressions and compares non-GT mitigation strategies such as adaptive-k, affinity union, and risk-triggered full-GM fallback. It remains an internal diagnostic and does not produce official MOTChallenge results.

```bash
python experiments/fgap_stage2/run_stage2f_switch_fix.py --mot_root D:/coding/C/MOT17/train --npy_root npytrain_gt --sequences MOT17-10 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies sensitivity_topk_fixed_k2 affinity_topk_fixed_k2 sensitivity_topk_adaptive_k sensitivity_affinity_union_k2 sensitivity_safe_fullgm_fallback --base_k 2 --max_k 4 --low_margin_threshold 0.05 --low_score_margin_threshold 0.05 --output_dir outputs/fgap_stage2f_switch_fix
```

## Stage 2G Selective Fallback

Stage 2G tunes non-GT risk scoring on top of adaptive-k. It compares selective full-GM fallback, affinity union, and candidate expansion on high-risk frames. GT and baseline outputs are used only for post-hoc metric evaluation and diagnostics.

```bash
python experiments/fgap_stage2/run_stage2g_selective_fallback.py --mot_root D:/coding/C/MOT17/train --npy_root npytrain_gt --sequences MOT17-10 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --geometry_mode ones --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies sensitivity_topk_adaptive_k adaptive_k_selective_fullgm_fallback_conservative adaptive_k_selective_fullgm_fallback_moderate adaptive_k_affinity_union_on_risk adaptive_k_expand_on_risk --base_k 2 --max_k 4 --risk_threshold_conservative 2 --risk_threshold_moderate 1 --low_affinity_margin 0.03 --low_mean_affinity_margin 0.06 --low_score_margin 0.03 --low_mean_score_margin 0.06 --max_allowed_fallback_rate 0.30 --output_dir outputs/fgap_stage2g_selective_fallback_mot17_10
```

## Stage 2H Motion Switch Control

Stage 2H adds non-GT motion and temporal consistency signals to candidate expansion and switch-risk control. It compares bbox-IoU scoring, motion-guarded fallback, and affinity+motion union strategies in the controlled internal metric loop.

```bash
python experiments/fgap_stage2/run_stage2h_motion_switch_control.py --mot_root D:/coding/C/MOT17/train --npy_root npytrain_gt --sequences MOT17-02 MOT17-05 MOT17-09 MOT17-10 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies adaptive_k_expand_on_risk adaptive_k_expand_on_risk_bbox_iou adaptive_k_motion_guarded adaptive_k_affinity_motion_union --base_k 2 --max_k 4 --gamma_iou 0.25 --low_iou_threshold 0.01 --low_raw_cosine_threshold 0.30 --low_affinity_margin 0.03 --low_score_margin 0.03 --output_dir outputs/fgap_stage2h_motion_switch_control
```
