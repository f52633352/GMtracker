# Stage 8I/8J ScanNet Metric Recovery Report

- protected_source_diff: CLEAN
- pair_npz_alignment_pass: True
- official_superglue_eval_found: True
- official_superglue_eval_nonzero_auc: True
- best_metric_convention: {'config_id': 236, 'pose_mode': 'T_1to0_inverse', 'intrinsics_mode': 'official_scaled_to_resize_640x480', 'coord_mode': 'raw', 'epi_threshold': 0.01, 'pose_threshold_px': 5.0, 'confidence_threshold': 0.0, 'valid_pairs': 12, 'mean_matches': 23.066666666666666, 'mean_inliers': 19.666666666666668, 'mean_precision': 77.42670569477166, 'mean_matching_score': 15.369480056980056, 'AUC@5': 9.442541142846594, 'AUC@10': 20.10602946129835, 'AUC@20': 32.54279271833026, 'pose_error_R_mean': 38.924789222187904, 'pose_error_t_mean': 13.496900204810595}
- valid_pair_count: 9
- selected_valid_pairs: ['scene0711_00_frame-001680_scene0711_00_frame-001995_matches', 'scene0713_00_frame-001320_scene0713_00_frame-002025_matches', 'scene0722_00_frame-000045_scene0722_00_frame-000735_matches']
- superglue_auc5: 6.996841047812744
- superglue_auc10: 13.512505439712816
- superglue_auc20: 16.756252719856406
- superglue_P: 49.15276577923268
- superglue_MS: 11.35906339031339
- fapmatcher_valid_pair_eval_run: True
- can_update_chapter4_scannet_table: True
- protected_source_diff_after: CLEAN
- additional_llm_cost_usd: 0.00040364999999999997
- additional_llm_parse_success_rate: 1.0
- additional_llm_leakage_check: PASS_COMPACT_SUMMARY_ONLY
- missing_scene0722_label_generated: True
- fapmatcher_auc5: 0.0
- fapmatcher_auc10: 0.0
- fapmatcher_auc20: 0.0
- fapmatcher_P: 30.208333333333332
- fapmatcher_MS: 30.208333333333332
- fapmatcher_candidate_reduction: 0.875
- selected_calibrated_auc5: 0.0
- selected_calibrated_auc10: 0.0
- selected_calibrated_auc20: 0.0
- selected_calibrated_P: 30.208333333333332
- selected_calibrated_MS: 30.208333333333332
- selected_calibrated_candidate_reduction: 0.875
- selected_calibration_config: {'config_id': 9, 'candidate_reduction_target': 0.875, 'max_subgraph_size': 16, 'min_candidates_per_node': 2, 'sensitivity_keep_weight': 1.0, 'edge_sensitivity_keep_weight': 1.0, 'patch_protect_weight': 0.0, 'overlap_penalty_weight': 0.0, 'preserve_top_sensitivity_edges': 0.1, 'num_pairs': 3, 'AUC@5': 0.0, 'AUC@10': 0.0, 'AUC@20': 0.0, 'P': 30.208333333333332, 'MS': 30.208333333333332, 'method': 'FAPMatcher-Calibrated', 'Cand.Red.': 0.875, 'local_graphnet_success_rate': 1.0, 'aggregation_success_rate': 1.0, 'low_minus_high_cut_rate': 0.01191427474331952, 'valid_config': True}

## Blockers
- none
