# Stage 7E Edge/Patch Calibration Report

Exact command:
`python experiments\fgap_stage7\run_stage7e_edge_patch_calibration.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --student_dir outputs\fgap_stage7b_llm_distillation\models --teacher_dir outputs\fgap_stage7a_llm_guided_fgap_api_budget --stage7cd_dir outputs\fgap_stage7cd_edge_patch --sequences MOT17-05 MOT17-09 MOT17-10 --max_cases 20 --probe_budget_nodes 8 --max_edge_probes 16 --base_k 2 --run_edge_fusion_ablation --run_patch_ablation --run_final_calibrated_comparison --output_dir outputs\fgap_stage7e_edge_patch_calibration`

Original GMTracker source files modified: no

LLM API called: no

Label: controlled internal edge/patch calibration experiment, not official benchmark

## Best Edge Fusion Parameters

```json
{
  "GraphNet/SCS calls": "9.00/9.00",
  "NaN/Inf": "0/0",
  "assignment_agreement_with_frozen": 1.0,
  "assignment_agreement_with_full": 1.0,
  "beta_e": 0.1,
  "beta_n": 0.25,
  "candidate_gt_retention": 1.0,
  "candidate_reduction": 0.4237584325396826,
  "cases": 20,
  "component_cost_reduction": 0.0410888671875,
  "edge_aggregation": "topk_mean",
  "fallback_rate": 0.0,
  "invariant_pass_rate": 1.0,
  "method": "node_edge_sensitivity_variant",
  "normalization": "rank_percentile",
  "notes": "controlled internal edge fusion ablation",
  "overlap_reduction": 0.0,
  "overlap_score_after": 0.0,
  "overlap_score_before": 0.0,
  "probe_count_edge": 16.0,
  "probe_count_node": 8.0,
  "repair_rate": 0.0,
  "runtime_ms": 0.7405399810522795
}
```

## Best Patch Parameters

```json
{
  "GraphNet/SCS calls": "9.00/9.00",
  "NaN/Inf": "0/0",
  "assignment_agreement_with_frozen": 1.0,
  "assignment_agreement_with_full": 1.0,
  "candidate_gt_retention": 1.0,
  "candidate_reduction": 0.41259956065759634,
  "cases": 20,
  "component_cost_reduction": 0.0410888671875,
  "eta_overlap": 0.4,
  "fallback_rate": 0.0,
  "invariant_pass_rate": 1.0,
  "method": "best_node_edge_patch_variant",
  "notes": "patch calibration source=best_node_edge_no_patch",
  "overlap_reduction": 0.034397010628378404,
  "overlap_score_after": 0.062016940733616036,
  "overlap_score_before": 0.09641395136199446,
  "patch_trigger": "always",
  "probe_count_edge": 16.0,
  "probe_count_node": 8.0,
  "repair_rate": 0.0,
  "rho_protect": 0.25,
  "runtime_ms": 1.2703850050456822,
  "source_method": "best_node_edge_no_patch"
}
```

## Final Calibrated Comparison

| method | cases | candidate_reduction | component_cost_reduction | assignment_agreement_with_frozen | assignment_agreement_with_full | candidate_gt_retention | overlap_score_before | overlap_score_after | overlap_reduction | probe_count_node | probe_count_edge | GraphNet/SCS calls | runtime_ms | invariant_pass_rate | repair_rate | fallback_rate | NaN/Inf | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen_fgap_no_llm | 20 | 0.3796 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 8.0000 | 0.0000 | 9.00/9.00 | 277.9199 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal edge/patch calibration experiment |
| llm_hybrid | 20 | 0.5295 | 0.0455 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 8.0000 | 0.0000 | 9.00/9.00 | 279.8663 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal edge/patch calibration experiment |
| student_probe_selection | 20 | 0.5976 | 0.1395 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 8.0000 | 0.0000 | 9.00/9.00 | 260.6036 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal edge/patch calibration experiment |
| student_candidate_prior | 20 | 0.5929 | 0.1414 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 8.0000 | 0.0000 | 9.00/9.00 | 0.8157 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal edge/patch calibration experiment |
| best_edge_fusion | 20 | 0.4238 | 0.0411 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 8.0000 | 16.0000 | 9.00/9.00 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0/0 | best edge fusion selected without GT |
| best_patch_student | 20 | 0.3566 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0538 | 0.0319 | 0.0220 | 8.0000 | 0.0000 | 9.00/9.00 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0/0 | best patch selected without GT |
| best_edge_patch_combined | 20 | 0.4126 | 0.0411 | 1.0000 | 1.0000 | 1.0000 | 0.0964 | 0.0620 | 0.0344 | 8.0000 | 16.0000 | 9.00/9.00 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0/0 | best patch selected without GT |
| final_fapmatcher_calibrated | 20 | 0.4126 | 0.0411 | 1.0000 | 1.0000 | 1.0000 | 0.0964 | 0.0620 | 0.0344 | 8.0000 | 16.0000 | 9.00/9.00 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0/0 | student prior + calibrated edge/patch decision; no LLM call |

## Interpretation

Edge fusion is selected without GT labels, using assignment preservation, invariant pass rate, candidate reduction, and runtime. GT retention is reported only post-hoc.

Patch calibration is selected without GT labels, using assignment preservation, invariant pass rate, overlap reduction, and candidate reduction above the frozen baseline.

## Limitations

This is a 20-case controlled MOT calibration. It is not an official benchmark and does not claim SOTA.
