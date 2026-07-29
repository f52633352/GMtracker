# Stage37B Report

{
  "protected_source_diff_status": "GIT_UNAVAILABLE_DIFF_NOT_COMPUTED",
  "runtime_ready": true,
  "input_artifacts_validated": true,
  "tune_split": [
    "MOT17-02",
    "MOT17-09"
  ],
  "heldout_split": [
    "MOT17-05",
    "MOT17-10"
  ],
  "calibration_run": true,
  "selected_quality_preserving_config": {
    "config_id": "grid_07778",
    "config": {
      "candidate_reduction_target": 0.5,
      "anchor_policy": "top90",
      "min_candidates_per_track": 1,
      "min_candidates_per_detection": 1,
      "motion_protect": "on",
      "identity_continuity_protect": "on",
      "llm_prior_weight": 0.25,
      "sensitivity_keep_weight": 1.0,
      "edge_sensitivity_weight": 1.0,
      "patch_or_overlap_protect": 0.25
    },
    "tune_metrics": {
      "config_id": "grid_07778",
      "candidate_reduction_target": 0.5,
      "anchor_policy": "top90",
      "min_candidates_per_track": 1,
      "min_candidates_per_detection": 1,
      "motion_protect": "on",
      "identity_continuity_protect": "on",
      "llm_prior_weight": 0.25,
      "sensitivity_keep_weight": 1.0,
      "edge_sensitivity_weight": 1.0,
      "patch_or_overlap_protect": 0.25,
      "MOTA": 0.7677951388888888,
      "IDF1": 0.8469879898612636,
      "FP": 0.0,
      "FN": 385.0,
      "IDs": 0.0,
      "Precision": 1.0,
      "Recall": 0.7677951388888888,
      "candidate_reduction": 0.49897100093545366
    }
  },
  "selected_balanced_config": {
    "config_id": "grid_07778",
    "config": {
      "candidate_reduction_target": 0.5,
      "anchor_policy": "top90",
      "min_candidates_per_track": 1,
      "min_candidates_per_detection": 1,
      "motion_protect": "on",
      "identity_continuity_protect": "on",
      "llm_prior_weight": 0.25,
      "sensitivity_keep_weight": 1.0,
      "edge_sensitivity_weight": 1.0,
      "patch_or_overlap_protect": 0.25
    },
    "tune_metrics": {
      "config_id": "grid_07778",
      "candidate_reduction_target": 0.5,
      "anchor_policy": "top90",
      "min_candidates_per_track": 1,
      "min_candidates_per_detection": 1,
      "motion_protect": "on",
      "identity_continuity_protect": "on",
      "llm_prior_weight": 0.25,
      "sensitivity_keep_weight": 1.0,
      "edge_sensitivity_weight": 1.0,
      "patch_or_overlap_protect": 0.25,
      "MOTA": 0.7677951388888888,
      "IDF1": 0.8469879898612636,
      "FP": 0.0,
      "FN": 385.0,
      "IDs": 0.0,
      "Precision": 1.0,
      "Recall": 0.7677951388888888,
      "candidate_reduction": 0.49897100093545366
    }
  },
  "stage33a_metrics": {
    "method": "FGAP_adaptive_k_affinity_motion_union",
    "sequence": "OVERALL",
    "frames": "200.0",
    "MOTA": "0.7333430548852284",
    "IDF1": "0.7786159089044318",
    "HOTA": "NA",
    "FP": "0.0",
    "FN": "707.0",
    "IDs": "14.0",
    "MT": "NA",
    "ML": "NA",
    "Frag": "19.0",
    "Precision": "1.0",
    "Recall": "0.7387319108726289",
    "candidate_reduction": "0.33008025653508455",
    "metric_status": "controlled_core_metric_aligned",
    "metric_source": "outputs\\fgap_paper_metric_aligned\\mot_paper_metrics.csv",
    "candidate_reduction_source": "outputs\\fgap_stage3_tables\\table6_best_final_controlled_tracking.csv"
  },
  "stage36b_metrics": {
    "method": "MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B",
    "sequence": "OVERALL",
    "frames": "200.0",
    "MOTA": "0.7253153373766115",
    "IDF1": "0.7811231172656364",
    "FP": "0.0",
    "FN": "707.0",
    "IDs": "50.0",
    "Precision": "1.0",
    "Recall": "0.7387319108726289",
    "candidate_reduction": "0.4979337026290337",
    "metric_status": "fresh_recomputed_stage36b_controlled"
  },
  "stage37b_quality_preserving_heldout_metrics": {
    "method": "Stage37B_quality_preserving_full_fidelity",
    "sequence": "OVERALL",
    "frames": 100.0,
    "MOTA": 0.6758841952486441,
    "IDF1": 0.6744527332762627,
    "FP": 0.0,
    "FN": 322.0,
    "IDs": 64.0,
    "Precision": 1.0,
    "Recall": 0.709668682856369,
    "candidate_reduction": 0.49308781243087807,
    "metric_status": "fresh_recomputed_stage37b_controlled"
  },
  "stage37b_balanced_heldout_metrics": {
    "method": "Stage37B_balanced_full_fidelity",
    "sequence": "OVERALL",
    "frames": 100.0,
    "MOTA": 0.6758841952486441,
    "IDF1": 0.6744527332762627,
    "FP": 0.0,
    "FN": 322.0,
    "IDs": 64.0,
    "Precision": 1.0,
    "Recall": 0.709668682856369,
    "candidate_reduction": 0.49308781243087807,
    "metric_status": "fresh_recomputed_stage37b_controlled"
  },
  "stage37b_quality_preserving_all200_metrics": {
    "method": "Stage37B_quality_preserving_full_fidelity",
    "sequence": "OVERALL",
    "frames": 200.0,
    "MOTA": 0.7218396670687665,
    "IDF1": 0.7607203615687631,
    "FP": 0.0,
    "FN": 707.0,
    "IDs": 64.0,
    "Precision": 1.0,
    "Recall": 0.7387319108726289,
    "candidate_reduction": 0.4958527506667839,
    "metric_status": "fresh_recomputed_stage37b_controlled"
  },
  "stage37b_balanced_all200_metrics": {
    "method": "Stage37B_balanced_full_fidelity",
    "sequence": "OVERALL",
    "frames": 200.0,
    "MOTA": 0.7218396670687665,
    "IDF1": 0.7607203615687631,
    "FP": 0.0,
    "FN": 707.0,
    "IDs": 64.0,
    "Precision": 1.0,
    "Recall": 0.7387319108726289,
    "candidate_reduction": 0.4958527506667839,
    "metric_status": "fresh_recomputed_stage37b_controlled"
  },
  "confidence_top_p_metrics": {
    "method": "heldout_confidence_top_p_same_retained",
    "sequence": "OVERALL",
    "frames": 100.0,
    "MOTA": 0.7003655067210182,
    "IDF1": 0.7353552647670295,
    "FP": 0.0,
    "FN": 322.0,
    "IDs": 12.0,
    "Precision": 1.0,
    "Recall": 0.709668682856369,
    "candidate_reduction": "same_retained",
    "metric_status": "fresh_recomputed_stage37b_controlled"
  },
  "random_metrics": {
    "method": "heldout_random_same_retained",
    "sequence": "OVERALL",
    "frames": 100.0,
    "MOTA": 0.08217651266310655,
    "IDF1": 0.12510700745994863,
    "FP": 0.0,
    "FN": 322.0,
    "IDs": 997.0,
    "Precision": 1.0,
    "Recall": 0.709668682856369,
    "candidate_reduction": "same_retained",
    "metric_status": "fresh_recomputed_stage37b_controlled"
  },
  "candidate_reduction": {
    "quality_preserving": 0.4958527506667839,
    "balanced": 0.4958527506667839
  },
  "missing_mot_metrics": [
    {
      "metric": "HOTA",
      "reason": "TOOL_UNAVAILABLE"
    },
    {
      "metric": "DetA",
      "reason": "TOOL_UNAVAILABLE"
    },
    {
      "metric": "AssA",
      "reason": "TOOL_UNAVAILABLE"
    },
    {
      "metric": "LocA",
      "reason": "TOOL_UNAVAILABLE"
    },
    {
      "metric": "MT",
      "reason": "NOT_EMITTED_BY_CONTROLLED_EVAL"
    },
    {
      "metric": "ML",
      "reason": "NOT_EMITTED_BY_CONTROLLED_EVAL"
    }
  ],
  "tradeoff_classification": "FULL_FIDELITY_REDUCTION_WITH_QUALITY_COST",
  "can_claim_full_fidelity_tradeoff_recovered": false,
  "can_claim_full_fidelity_candidate_reduction": true,
  "blockers": [],
  "recommended_next_action": "Keep Stage33A as practical MOT row and Stage36B/37B as full-fidelity method-chain evidence with caveat.",
  "diagnosis": {
    "diagnosis_rows": [
      {
        "sequence": "MOT17-02",
        "stage33a_MOTA": "0.7204861111111112",
        "stage36b_MOTA": "0.7230902777777778",
        "delta_MOTA": 0.0026041666666666297,
        "stage33a_IDs": "3.0",
        "stage36b_IDs": "0.0",
        "delta_IDs": -3.0,
        "avg_candidate_reduction": 0.4894463667820069,
        "diagnosis": "no ID switch increase"
      },
      {
        "sequence": "MOT17-05",
        "stage33a_MOTA": "0.5314685314685315",
        "stage36b_MOTA": "0.5384615384615384",
        "delta_MOTA": 0.006993006993006978,
        "stage33a_IDs": "6.0",
        "stage36b_IDs": "3.0",
        "delta_IDs": -3.0,
        "avg_candidate_reduction": 0.4516709183673469,
        "diagnosis": "no ID switch increase"
      },
      {
        "sequence": "MOT17-09",
        "stage33a_MOTA": "0.8125",
        "stage36b_MOTA": "0.8125",
        "delta_MOTA": 0.0,
        "stage33a_IDs": "0.0",
        "stage36b_IDs": "0.0",
        "delta_IDs": 0.0,
        "avg_candidate_reduction": 0.48522448979591837,
        "diagnosis": "no ID switch increase"
      },
      {
        "sequence": "MOT17-10",
        "stage33a_MOTA": "0.8689175769612711",
        "stage36b_MOTA": "0.8272095332671301",
        "delta_MOTA": -0.04170804369414105,
        "stage33a_IDs": "5.0",
        "stage36b_IDs": "47.0",
        "delta_IDs": 42.0,
        "avg_candidate_reduction": 0.4890107001249253,
        "diagnosis": "worse IDs correlate with aggressive full-fidelity pruning"
      }
    ],
    "failure_frame_count": 177,
    "removed_good_candidate_count": 0
  }
}
