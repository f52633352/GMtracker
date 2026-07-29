# Stage 33A Report

- Protected source diff: `CLEAN`
- Split recovered: `True`
- Same split verified: `True`
- Metric alignment status: `MOT_CONTROLLED_METRIC_ALIGNED_CORE`

## Baseline
```json
{
  "method": "baseline_full_gm_adapter",
  "sequence": "OVERALL",
  "frames": "200.0",
  "MOTA": "0.7330010478925109",
  "IDF1": "0.7796627106328159",
  "HOTA": "NA",
  "FP": "0.0",
  "FN": "707.0",
  "IDs": "15.0",
  "MT": "NA",
  "ML": "NA",
  "Frag": "19.0",
  "Precision": "1.0",
  "Recall": "0.7387319108726289",
  "candidate_reduction": "0.0",
  "metric_status": "controlled_core_metric_aligned",
  "metric_source": "outputs\\fgap_paper_metric_aligned\\mot_paper_metrics.csv",
  "candidate_reduction_source": "outputs\\fgap_stage3_tables\\table6_best_final_controlled_tracking.csv"
}
```

## FAPMatcher
```json
{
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
}
```

## Missing Metrics
- HOTA: TOOL_UNAVAILABLE
- DetA: TOOL_UNAVAILABLE
- AssA: TOOL_UNAVAILABLE
- LocA: TOOL_UNAVAILABLE
- MT: NOT_EMITTED_BY_CONTROLLED_EVAL
- ML: NOT_EMITTED_BY_CONTROLLED_EVAL
