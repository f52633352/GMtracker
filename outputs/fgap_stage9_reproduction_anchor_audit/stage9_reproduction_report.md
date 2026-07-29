# Stage 9 Reproduction Anchor Audit Report

## Dashboard
- protected_source_diff: CLEAN
- mot_reproduction_status: controlled_subset_not_official_reproduction
- scannet_reproduction_status: not_reproduced_adapter_mini_only
- threedmatch_reproduction_status: not_reproduced_mini_proxy_only
- mot_original_checkpoint_available: True
- scannet_original_checkpoint_available: False
- threedmatch_original_checkpoint_available: False
- mot_full_data_available: True
- scannet_full_data_available: False
- threedmatch_full_data_available: False
- mot_current_result_type: controlled subset reproduction
- scannet_current_result_type: adapter-based proxy / strict small-subset method-fidelity result
- threedmatch_current_result_type: mini proxy / PIR_proxy result
- scannet_gap_severity: large
- can_claim_original_experiment_reproduced: False
- can_claim_scannet_improvement_over_original: False
- can_claim_full_scannet_benchmark: False
- can_claim_full_3dmatch_benchmark: False
- recommended_next_action: Reproduce the original dataset-specific baseline first; for ScanNet, use or train a true ScanNet image-matching backbone before further FAPMatcher performance tuning.

## Dataset Conclusions
- MOT17: controlled_subset_not_official_reproduction (Local GMTracker code/checkpoints exist, but previous FGAP outputs are controlled subset/adapter experiments, not full official MOT17 reproduction unless full data and TrackEval protocol are verified.)
- ScanNet: not_reproduced_adapter_mini_only (Only sample ScanNet pairs/SuperGlue utilities are present; Stage 8 uses frozen MOT GraphNet through a ScanNet adapter, not reproduced original ScanNet GMatcher/QuadTree pipeline.)
- 3DMatch: not_reproduced_mini_proxy_only (Current 3DMatch results are mini/proxy outputs; exact official PIR labels/full benchmark assets are not verified locally.)

## Claim Safety
- Original experiment reproduced: false
- ScanNet improvement over original: false
- Full ScanNet benchmark: false
- Full 3DMatch benchmark: false

## Recommendation
Reproduce the original dataset-specific baseline first; for ScanNet, use or train a true ScanNet image-matching backbone before further FAPMatcher performance tuning.
