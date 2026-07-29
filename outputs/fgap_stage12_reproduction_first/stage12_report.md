# Stage 12 Reproduction-First Report

- protected_source_diff: CLEAN
- mot17_status: CONTROLLED_SUBSET_REPRODUCED
- scannet_status: AVAILABLE_EXTERNAL_BASELINE
- threedmatch_status: MINI_PROXY_ONLY
- mot17_baseline_reproduced: False
- scannet_baseline_reproduced: False
- threedmatch_baseline_reproduced: False
- mot17_full_fapmatcher_available: False
- scannet_full_fapmatcher_available: True
- threedmatch_full_fapmatcher_available: False
- metrics_aligned_mot17: True
- metrics_aligned_scannet: True
- metrics_aligned_3dmatch: True
- can_claim_reproduced_and_improved_mot17: False
- can_claim_reproduced_and_improved_scannet: False
- can_claim_reproduced_and_improved_3dmatch: False
- recommended_next_action: Reproduce original dataset-specific baselines/checkpoints for ScanNet and 3DMatch before claiming original-paper-level improvements; use current MOT17 and ScanNet results only as controlled/external-baseline subset evidence.

## Comparisons
- MOT17: {'task': 'MOT17', 'baseline_method': 'baseline_full_gm_adapter', 'fapmatcher_method': 'adaptive_k_affinity_motion_union', 'baseline_MOTA': 0.7330010478925109, 'fapmatcher_MOTA': 0.7333430548852284, 'baseline_IDF1': 0.779662710632816, 'fapmatcher_IDF1': 0.7786159089044318, 'baseline_IDs': 30.0, 'fapmatcher_IDs': 28.0, 'fapmatcher_candidate_reduction': 0.33008025653508455, 'same_subset': True, 'official_reproduction': False}
- ScanNet: {'task': 'ScanNet', 'baseline_method': 'SuperGlue-Sanity-RecoveredConvention', 'fapmatcher_method': 'FAPMatcher-SG Anchor-Preserving', 'baseline_AUC20': 27.927087866427343, 'fapmatcher_AUC20': 59.28133286394532, 'baseline_P': 68.72021809766294, 'fapmatcher_P': 98.70064967516242, 'baseline_MS': 18.055555555555554, 'fapmatcher_MS': 25.651041666666668, 'fapmatcher_candidate_reduction_full': 0.991485595703125, 'fapmatcher_candidate_reduction_expanded': 0.5093157457765671, 'original_reproduction': False, 'classification': 'AVAILABLE_EXTERNAL_BASELINE'}
- 3DMatch: {'task': '3DMatch', 'baseline_method': 'Full Matching mini baseline', 'fapmatcher_method': 'FAPMatcher 3DMatch-mini proxy', 'baseline_RR': 0.2, 'fapmatcher_RR': 0.4, 'baseline_IR': 0.012109375, 'fapmatcher_IR': 0.013066576660041972, 'baseline_candidate_reduction': 0.0, 'fapmatcher_candidate_reduction': 0.9861953735351563, 'official_reproduction': False, 'classification': 'MINI_PROXY_ONLY'}
