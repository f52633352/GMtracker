# Stage 8K ScanNet Performance Optimization Report

- protected_source_diff: CLEAN
- forbidden_fallback_used: False
- mapping_bug_found: True
- selected_global_mapping_convention: {'selected_mapping': 'inverse_assignment_pairs', 'mapping_bug_found': True, 'variant_summaries': {'inverse_assignment_pairs': {'num_pairs': 3, 'AUC@5': 0.0, 'AUC@10': 0.0, 'AUC@20': 0.0, 'P': 29.6875, 'MS': 29.6875}, 'source_to_target': {'num_pairs': 3, 'AUC@5': 0.0, 'AUC@10': 0.0, 'AUC@20': 0.0, 'P': 29.6875, 'MS': 29.6875}, 'target_to_source_swapped_eval': {'num_pairs': 3, 'AUC@5': 0.0, 'AUC@10': 0.0, 'AUC@20': 0.0, 'P': 29.6875, 'MS': 29.6875}}}
- stage8j_baseline_eval_metrics: {'num_pairs': 6, 'AUC@5': 0.0, 'AUC@10': 0.0, 'AUC@20': 0.0, 'P': 18.75, 'MS': 18.75, 'method': 'Stage8J-Baseline', 'Cand.Red.': 0.875, 'local_graphnet_success_rate': 1.0, 'aggregation_success_rate': 1.0, 'low_minus_high_cut_rate': 0.010828371610848375}
- stage8k_auc_priority_eval_metrics: {'num_pairs': 6, 'AUC@5': 0.0, 'AUC@10': 0.0, 'AUC@20': 0.0, 'P': 18.75, 'MS': 18.75, 'method': 'Stage8K-AUC-Priority', 'Cand.Red.': 0.875, 'local_graphnet_success_rate': 1.0, 'aggregation_success_rate': 1.0, 'low_minus_high_cut_rate': 0.010828371610848375}
- stage8k_balanced_eval_metrics: {'num_pairs': 6, 'AUC@5': 0.0, 'AUC@10': 0.0, 'AUC@20': 0.0, 'P': 18.75, 'MS': 18.75, 'method': 'Stage8K-Balanced', 'Cand.Red.': 0.875, 'local_graphnet_success_rate': 1.0, 'aggregation_success_rate': 1.0, 'low_minus_high_cut_rate': 0.010828371610848375}
- selected_auc_priority_config: {'config_id': 20, 'candidate_reduction_target': 0.875, 'max_subgraph_size': 16, 'min_candidates_per_node': 4, 'sensitivity_keep_weight': 1.0, 'edge_sensitivity_keep_weight': 1.0, 'patch_protect_weight': 0.0, 'overlap_penalty_weight': 0.0, 'preserve_top_sensitivity_edges': 0.2, 'num_pairs': 3, 'AUC@5': 0.0, 'AUC@10': 0.0, 'AUC@20': 0.0, 'P': 29.6875, 'MS': 29.6875, 'method': 'cfg_20', 'Cand.Red.': 0.875, 'local_graphnet_success_rate': 1.0, 'aggregation_success_rate': 1.0, 'low_minus_high_cut_rate': 0.011916949424303028, 'valid_config': True}
- selected_balanced_config: {'config_id': 20, 'candidate_reduction_target': 0.875, 'max_subgraph_size': 16, 'min_candidates_per_node': 4, 'sensitivity_keep_weight': 1.0, 'edge_sensitivity_keep_weight': 1.0, 'patch_protect_weight': 0.0, 'overlap_penalty_weight': 0.0, 'preserve_top_sensitivity_edges': 0.2, 'num_pairs': 3, 'AUC@5': 0.0, 'AUC@10': 0.0, 'AUC@20': 0.0, 'P': 29.6875, 'MS': 29.6875, 'method': 'cfg_20', 'Cand.Red.': 0.875, 'local_graphnet_success_rate': 1.0, 'aggregation_success_rate': 1.0, 'low_minus_high_cut_rate': 0.011916949424303028, 'valid_config': True}
- AUC20_improved: False
- P_improved: False
- MS_improved: False
- candidate_reduction: 0.875
- local_graphnet_success_rate: 1.0
- aggregation_success_rate: 1.0
- can_claim_scannet_auc_improvement: False
- can_update_chapter4_scannet_table: False
- protected_source_diff_after: CLEAN
- additional_llm_cases: 0
- additional_llm_cost: 0.0
- leakage_check: NO_ADDITIONAL_LLM_CALLS_USED
- tune_pair_count: 3
- eval_pair_count: 6

## Blockers
- none
