# Stage 34A MOT17 Full-Fidelity Controlled Integration

- Protected source diff: `CLEAN`
- Same split verified: `True`
- LLM teacher used: `True`
- Student trained: `True`
- Diffusion forgetting used: `True`
- Edge forgetting used: `True`
- Measured sensitivity used: `True`
- Sensitivity partition used: `True`
- Method fidelity status: `PARTIAL_FIDELITY_MOT17_CONTROLLED`
- Full-fidelity controlled claim supported: `False`
- Blockers: `BLOCKED_FULL_FIDELITY_TRACKING_OUTPUT_NOT_GENERATED`

## Metrics

- Baseline: `{"FN": "707.0", "FP": "0.0", "IDF1": "0.7796627106328159", "IDs": "15.0", "MOTA": "0.7330010478925109", "Precision": "1.0", "Recall": "0.7387319108726289", "candidate_reduction": "0.0", "method": "baseline_full_gm_adapter", "metric_source": "outputs\\fgap_paper_metric_aligned\\mot_paper_metrics.csv", "metric_status": "controlled_core_metric_aligned"}`
- Stage33A: `{"FN": "707.0", "FP": "0.0", "IDF1": "0.7786159089044318", "IDs": "14.0", "MOTA": "0.7333430548852284", "Precision": "1.0", "Recall": "0.7387319108726289", "candidate_reduction": "0.33008025653508455", "method": "Stage33A_FGAP_adaptive_k_affinity_motion_union", "metric_source": "outputs\\fgap_paper_metric_aligned\\mot_paper_metrics.csv", "metric_status": "controlled_core_metric_aligned"}`
- Full-fidelity: `{"candidate_reduction": 0.5, "method": "MOT17_FULL_FIDELITY_FAPMATCHER", "metric_status": "BLOCKED_FULL_FIDELITY_TRACKING_OUTPUT_NOT_GENERATED"}`
