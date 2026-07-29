# ScanNet-mini Paper-Metric Controlled Experiment

Command: `python experiments\fgap_stage4\run_scannet_metric_improve.py --superglue_root external\SuperGluePretrainedNetwork --image_root external\SuperGluePretrainedNetwork\assets\scannet_sample_images --pair_list external\SuperGluePretrainedNetwork\assets\scannet_sample_pairs_with_gt.txt --descriptor_npz_dir outputs\fgap_stage4d_scannet_descriptor_mini\descriptor_npz --superglue_npz_dir outputs\fgap_stage4c_scannet_mini\superglue_npz --max_pairs 15 --tune_pairs 5 --eval_pairs 10 --max_keypoints_values 128 --k_values 2 3 --confidence_thresholds 0.0 0.2 --output_dir outputs\fgap_scannet_metric_improve`

Original GMTracker source files modified: no.

## Data Source

- SuperGlue root: `external\SuperGluePretrainedNetwork`
- Image root: `external\SuperGluePretrainedNetwork\assets\scannet_sample_images`
- Pair list: `external\SuperGluePretrainedNetwork\assets\scannet_sample_pairs_with_gt.txt`
- Descriptor NPZ dir: `outputs\fgap_stage4d_scannet_descriptor_mini\descriptor_npz`
- SuperGlue NPZ dir: `outputs\fgap_stage4c_scannet_mini\superglue_npz`

## Metric Status

- Original-paper-style AUC metrics computed: yes.
- Pair list contains image names, rotations, intrinsics and 4x4 relative pose.
- Metrics follow the SuperGlue-style definitions: pose AUC from max(rotation, translation direction) error, epipolar precision threshold 5e-4, and matching score as correct matches divided by source keypoints.

## Best FAPMatcher Selection

- Selected method: fapmatcher_superglue_filter
- Selected parameters: `{"alpha": 1.0, "beta": 0.25, "confidence_threshold": 0.0, "delta": 0.5, "eta_overlap": 0.4, "gamma": 0.25, "k": 3, "max_keypoints": 128, "patch_enabled": true, "rho_protect": 0.25}`
- Tune AUC@20: 40.16
- Tune P/MS: 46.88/13.59
- Tune candidate reduction: 96.54%

## Eval Split Results

| Method | Pairs | AUC@5 | AUC@10 | AUC@20 | P | MS | Cand. Red. | Success Pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SuperGlue baseline | 10 | 7.63 | 8.81 | 9.41 | 50.33 | 9.77 | 99.89 | 8 |
| Full descriptor matching | 10 | 0.00 | 0.00 | 0.00 | 7.78 | 7.78 | 0.00 | 10 |
| Random Top-k baseline | 10 | 0.00 | 0.00 | 0.00 | 4.77 | 4.73 | 97.82 | 10 |
| Affinity Top-k baseline | 10 | 0.00 | 0.00 | 0.00 | 7.31 | 6.63 | 97.53 | 10 |
| FAPMatcher | 10 | 14.77 | 17.39 | 24.51 | 53.80 | 9.30 | 96.41 | 8 |

Overleaf Chapter 4 ScanNet table updated: yes.

## Limitations

This is a ScanNet-mini paper-metric controlled experiment, not a full ScanNet benchmark. No SuperGlue, SuperPoint or GMatcher model is trained.
