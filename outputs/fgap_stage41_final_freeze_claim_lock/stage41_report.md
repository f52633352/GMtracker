{
  "protected_source_diff_status": "CLEAN",
  "final_artifact_integrity_passed": true,
  "final_ledger_created": true,
  "final_tables_created": true,
  "final_claims_locked": true,
  "final_caveats_created": true,
  "final_manifest_created": true,
  "freeze_decision": "FREEZE_READY_WITH_CAVEATS",
  "mot_status": "MOT17_CONTROLLED_SUBSET_WITH_MTML_HOTA",
  "scannet_status": "SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE",
  "threedmatch_status": "THREEDMATCH_GEOTRANSFORMER_CPU_SMOKE_WITH_PIR_PROXY",
  "overall_status": "FROZEN_EVIDENCE_READY_WITH_CAVEATS",
  "remaining_runnable_gaps": [],
  "remaining_hard_blockers": [
    "exact 3DMatch PIR labels unavailable",
    "official-route caveats remain"
  ],
  "allowed_claims": [
    "FAPMatcher reduces candidate/correspondence search space.",
    "ScanNet LoFTR-backed metric-aligned improvement is supported.",
    "3DMatch CPU-smoke candidate reduction is supported.",
    "3DMatch CPU-smoke LLM/Student causal effect is supported.",
    "MOT17 controlled-core and MT/ML/HOTA evaluation is completed.",
    "MOT17 full-fidelity method-chain execution is supported."
  ],
  "caveated_claims": [
    "General quality preservation.",
    "General quality improvement.",
    "MOT17 full-fidelity tracking quality.",
    "3DMatch CPU-smoke metric improvement.",
    "Forgetting sensitivity usefulness.",
    "PIR_proxy interpretation."
  ],
  "forbidden_claims": [
    "Official MOTChallenge benchmark.",
    "Official 3DMatch reproduction.",
    "Original GMatcher reproduction.",
    "Official GeoTransformer reproduction.",
    "SOTA.",
    "Full benchmark completion.",
    "Uniform MOT17 full-fidelity tracking improvement."
  ],
  "blockers": [],
  "recommended_next_action": "Proceed to paper experiment-section revision using final frozen tables and caveats."
}