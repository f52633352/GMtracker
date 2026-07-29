# Stage 10 Original Baseline Reproduction Report

- protected_source_diff: CLEAN
- scannet_original_assets_available: False
- scannet_original_checkpoint_available: False
- scannet_original_eval_available: True
- scannet_original_baseline_reproduced: False
- strongest_available_scannet_baseline: SuperGlue-Sanity-RecoveredConvention
- strongest_available_baseline_type: external_baseline_sanity
- baseline_auc5: 11.66140174635457
- baseline_auc10: 22.520842399521353
- baseline_auc20: 27.927087866427343
- baseline_P: 68.72021809766294
- baseline_MS: 18.055555555555554
- stage8_fapmatcher_auc5: 0.0
- stage8_fapmatcher_auc10: 0.0
- stage8_fapmatcher_auc20: 0.0
- stage8_fapmatcher_P: 21.875
- stage8_fapmatcher_MS: 21.875
- gap_explained: The available baseline is stronger because Stage 8 FAPMatcher is attached to a frozen MOT-style GraphNet adapter, not a reproduced ScanNet image-matching backbone.
- can_claim_scannet_original_reproduction: False
- can_apply_fapmatcher_to_reproduced_baseline_now: False
- recommended_next_action: 1. Locate or add the original ScanNet GMatcher / QuadTree-style code and checkpoint, or choose a legitimate ScanNet image-matching backbone to reproduce.
2. Reproduce that baseline on the recovered valid-pair protocol first.
3. Only then integrate FAPMatcher into that baseline pipeline.
4. Do not continue partition-only tuning on the frozen MOT GraphNet adapter for original-paper-level ScanNet claims.

## Conclusion
The original ScanNet baseline is not reproduced. The strongest available baseline is local SuperGlue sanity on recovered valid ScanNet-mini pairs.

Do not claim ScanNet improvement over the original paper until the original baseline is reproduced and FAPMatcher is integrated into that same pipeline.
