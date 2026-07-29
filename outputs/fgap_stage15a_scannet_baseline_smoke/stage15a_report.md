# Stage 15A ScanNet Baseline Smoke Report

- protected_source_diff: CLEAN
- mot_skipped: True
- threedmatch_skipped: True
- superglue_available: True
- loftr_code_available: True
- loftr_checkpoint_available: False
- loftr_smoke_run: False
- loftr_smoke_metrics: {'method': 'LoFTR baseline', 'status': 'BLOCKED_MISSING_CHECKPOINT', 'AUC@5': 'NA', 'AUC@10': 'NA', 'AUC@20': 'NA', 'P': 'NA', 'MS': 'NA', 'num_pairs': 0}
- quadtree_code_available: True
- quadtree_checkpoint_available: False
- quadtree_smoke_run: False
- quadtree_smoke_metrics: {'method': 'QuadTree/LoFTR baseline', 'status': 'BLOCKED_MISSING_CHECKPOINT', 'AUC@5': 'NA', 'AUC@10': 'NA', 'AUC@20': 'NA', 'P': 'NA', 'MS': 'NA', 'num_pairs': 0}
- strongest_available_scannet_baseline: SuperGlue baseline smoke
- superglue_smoke_metrics: {'num_pairs': 3, 'AUC@5': 17.483098637825282, 'AUC@10': 25.408215985579307, 'AUC@20': 29.370774659456316, 'P': 48.074231177094376, 'MS': 12.760416666666666, 'method': 'SuperGlue baseline'}
- fapmatcher_sg_comparison_available: False
- checkpoint_approval_needed: True
- dependency_setup_needed: False
- next_recommended_action: Approve/download LoFTR indoor and QuadTree/LoFTR ScanNet checkpoints, then run Stage 15B baseline smoke.
