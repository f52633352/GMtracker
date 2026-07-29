# MOT17 Original-Plan Gap

- Original intended experiment: MOT-style tracking baseline vs FAPMatcher with paper-style MOT metrics, ideally official if available.
- Current method: controlled internal subset, baseline_full_gm_adapter vs FGAP_adaptive_k_affinity_motion_union.
- Metrics: MOTA, IDF1, FP, FN, IDs, Precision, Recall, candidate reduction. HOTA/MT/ML missing.
- Data/split: MOT17-02/05/09/10, 50 frames each, 200 total.
- Result: small MOTA gain, one fewer ID switch, slight IDF1 drop, 33.0% candidate reduction.
- Missing/why: official MOTChallenge and HOTA/MT/ML are unavailable because no final official command/TrackEval route is present and controlled evaluator does not emit them.
- Usable: yes, controlled-subset evidence only.
- Full alignment requires official MOTChallenge/TrackEval route and HOTA/MT/ML outputs.
