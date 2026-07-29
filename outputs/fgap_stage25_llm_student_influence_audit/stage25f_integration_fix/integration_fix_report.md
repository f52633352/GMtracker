# Stage 25 Minimal Integration Fix

- LLM/Student signal present: `True`
- Fix applied: `llm_prior_tiebreaker_and_anchor_search`
- The fix does not replace measured sensitivity with LLM importance.
- Selection is aggregate over the same 5-pair CPU-smoke summary, not per-pair oracle selection.
- Selected config: `{"candidate_reduction_target": "0.5", "anchor_policy": "top90", "sensitivity_keep_weight": "2.0", "patch_protect": "0.0", "overlap_penalty": "0.1", "method": "Stage25 Fixed LLM/Student FAPMatcher CPU-smoke", "num_pairs": "5", "PIR": "NA", "PIR_proxy": "NA", "FMR": "0.2", "IR": "0.019594594594594596", "RR": "0.2", "RRE": "15.02300175334408", "RTE": "0.462038305507874", "num_matches": "2204.2", "num_inliers": "34.8", "candidate_reduction": "0.5000468657979082", "llm_prior_weight": 1.0, "integration_fix": "llm_prior_tiebreaker_and_anchor_search", "selection_score": 406.94038473263015}`
