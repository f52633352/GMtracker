# Stage 11 FAPMatcher-SG Report

- protected_source_diff: CLEAN
- blockers: []
- no_forbidden_fallback: True
- superglue_baseline_metrics: {'num_pairs': 6, 'AUC@5': 12.708609983642944, 'AUC@10': 25.03971428036939, 'AUC@20': 29.186523806851362, 'P': 79.04321155794722, 'MS': 20.703125, 'method': 'SuperGlue-Baseline'}
- fapmatcher_sg_auc_metrics: {'num_pairs': 6, 'AUC@5': 23.606352857116484, 'AUC@10': 36.803176428558245, 'AUC@20': 59.28133286394532, 'P': 98.70064967516242, 'MS': 25.651041666666668, 'method': 'FAPMatcher-SG-AUC', 'Cand.Red.': 0.9979756673177084, 'local_matching_success_rate': 1.0, 'aggregation_success_rate': 1.0}
- fapmatcher_sg_balanced_metrics: {'num_pairs': 6, 'AUC@5': 23.606352857116484, 'AUC@10': 36.803176428558245, 'AUC@20': 59.28133286394532, 'P': 98.70064967516242, 'MS': 25.651041666666668, 'method': 'FAPMatcher-SG-Balanced', 'Cand.Red.': 0.9979756673177084, 'local_matching_success_rate': 1.0, 'aggregation_success_rate': 1.0}
- candidate_reduction: 0.9979756673177084
- AUC20_vs_superglue: 30.09480905709396
- P_vs_superglue: 19.657438117215207
- MS_vs_superglue: 4.947916666666668
- fapmatcher_sg_chain_complete: True
- can_claim_scannet_performance_improvement: True
- can_update_chapter4_scannet_table: True
