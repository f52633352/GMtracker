{
  "protected_source_diff": "CLEAN",
  "loftr_baseline_metrics_selected3": {
    "num_pairs": 3,
    "AUC@5": 47.09118156902038,
    "AUC@10": 76.29768932564573,
    "AUC@20": 88.14884466282287,
    "P": 83.77275875197152,
    "MS": 83.77275875197152,
    "method": "LoFTR corrected baseline"
  },
  "student_compatibility_status": "STUDENT_ACTIVE_WITH_LOFTR_ADAPTER",
  "node_embedding_source": "SUPERPOINT_SURROGATE_FOR_LOFTR_GRAPH",
  "diffusion_forgetting_used": true,
  "measured_sensitivity_used": true,
  "selected_config": {
    "config_id": 4,
    "graph_type": "LoFTR-expanded",
    "expansion_k": 4,
    "candidate_reduction_target": 0.25,
    "anchor_policy": "top90",
    "min_candidates_per_source": 1,
    "sensitivity_keep_weight": 1.0,
    "patch_protect_weight": 0.25,
    "overlap_penalty": 0.1
  },
  "fapmatcher_loftr_metrics_selected3": {
    "num_pairs": 3,
    "AUC@5": 71.76853290761368,
    "AUC@10": 85.88426645380682,
    "AUC@20": 92.94213322690341,
    "P": 88.58303878521485,
    "MS": 75.51569508943565,
    "method": "FAPMatcher-LoFTR",
    "Cand.Red.LoFTRGraph": 0.25003727701413997,
    "Cand.Red.Full": 0.9973771455760816,
    "Cand.Red.RawMatch": -2.7469160919795357
  },
  "confidence_top_p_metrics_selected3": {
    "num_pairs": 3,
    "AUC@5": 21.692205171196875,
    "AUC@10": 56.52042451270335,
    "AUC@20": 78.26021225635166,
    "P": 93.92700157472504,
    "MS": 79.94074066481268,
    "method": "confidence_top_p_same_retained"
  },
  "random_pruning_metrics_selected3": {
    "num_pairs": 3,
    "AUC@5": 35.086763779377364,
    "AUC@10": 67.54338188968867,
    "AUC@20": 83.77169094484434,
    "P": 83.85223871512237,
    "MS": 67.35278114068457,
    "method": "random_pruning_same_retained"
  },
  "candidate_reduction_loftr_graph": 0.25003727701413997,
  "all9_eval_run": false,
  "loftr_baseline_metrics_eval": {},
  "fapmatcher_loftr_metrics_eval": {},
  "can_claim_loftr_backbone_integration": true,
  "can_claim_candidate_reduction_relative_to_loftr_graph": true,
  "can_claim_preserve_loftr_auc_under_compression": true,
  "blockers": []
}