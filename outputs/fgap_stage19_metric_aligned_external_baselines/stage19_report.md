{
  "protected_source_diff": "CLEAN",
  "mot_skipped": true,
  "scannet_baseline": "LoFTR corrected",
  "scannet_eval_pair_count": 6,
  "scannet_baseline_auc5": 23.96804535100159,
  "scannet_baseline_auc10": 49.96746382726304,
  "scannet_baseline_auc20": 66.65039858029819,
  "scannet_baseline_P": 61.50829576922657,
  "scannet_baseline_MS": 61.50829576922657,
  "scannet_fapmatcher_auc5": 38.11099442780858,
  "scannet_fapmatcher_auc10": 60.72216388057095,
  "scannet_fapmatcher_auc20": 72.02774860695216,
  "scannet_fapmatcher_P": 73.4875299265299,
  "scannet_fapmatcher_MS": 64.3006781693149,
  "scannet_candidate_reduction_loftr_graph": 0.24996957783372645,
  "scannet_candidate_reduction_full_space": 0.9975733322844057,
  "can_claim_scannet_metric_aligned_eval": true,
  "can_claim_scannet_candidate_reduction": true,
  "can_claim_scannet_improvement": true,
  "threedmatch_baseline_status": "BLOCKED_ASSET_READINESS",
  "threedmatch_checkpoint_needed": true,
  "threedmatch_data_needed": false,
  "threedmatch_exact_pir_available": false,
  "threedmatch_smoke_run": false,
  "threedmatch_metrics": {},
  "can_claim_3dmatch_metric_aligned_eval": false,
  "result_classification": [
    {
      "dataset": "ScanNet",
      "result_type": "FAPMATCHER_EXTERNAL_BASELINE_INTEGRATION",
      "original_reproduction": false,
      "notes": "LoFTR external baseline; not original GMatcher reproduction."
    },
    {
      "dataset": "3DMatch",
      "result_type": "MINI_PROXY_ONLY",
      "original_reproduction": false,
      "notes": "GeoTransformer/FCGF readiness only unless smoke metrics are produced."
    }
  ],
  "approvals_needed": [
    "checkpoint",
    "exact PIR labels"
  ],
  "next_recommended_action": "Use ScanNet held-out results if gates pass; resolve GeoTransformer/FCGF checkpoints, 3DMatch data, and exact PIR labels before 3DMatch metric-aligned claims."
}