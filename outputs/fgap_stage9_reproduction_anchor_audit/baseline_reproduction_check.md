# Baseline Reproduction Check

## MOT17

- original_gmtracker_checkpoints_available: True
- full_mot17_data_available: True
- original_evaluation_script_available: True
- previous_runs_used_original_detector_features: False
- previous_runs_same_frames_sequences_as_paper: False
- reproduction_status: controlled_subset_not_official_reproduction
- reason: Local GMTracker code/checkpoints exist, but previous FGAP outputs are controlled subset/adapter experiments, not full official MOT17 reproduction unless full data and TrackEval protocol are verified.

## ScanNet

- original_scannet_full_data_available: False
- only_sample_pairs_available: True
- original_gmatcher_scannet_code_checkpoint_available: False
- original_image_matching_eval_script_available: True
- previous_runs_use_superglue_sample_images_only: True
- previous_runs_use_frozen_mot_graphnet_adapter: True
- recovered_superglue_sanity_is_official: False
- reproduction_status: not_reproduced_adapter_mini_only
- reason: Only sample ScanNet pairs/SuperGlue utilities are present; Stage 8 uses frozen MOT GraphNet through a ScanNet adapter, not reproduced original ScanNet GMatcher/QuadTree pipeline.

## 3DMatch

- full_3dmatch_benchmark_data_available: False
- original_geotransformer_graph_matching_code_checkpoint_available: False
- official_patch_superpoint_overlap_labels_available: False
- exact_pir_available: False
- pir_proxy_used: True
- reproduction_status: not_reproduced_mini_proxy_only
- reason: Current 3DMatch results are mini/proxy outputs; exact official PIR labels/full benchmark assets are not verified locally.
