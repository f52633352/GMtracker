# Stage 7C/D Final Report

Exact command:
`python experiments\fgap_stage7\run_stage7cd_edge_patch.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --student_dir outputs\fgap_stage7b_llm_distillation\models --teacher_dir outputs\fgap_stage7a_llm_guided_fgap_api_budget --sequences MOT17-05 MOT17-09 MOT17-10 --max_cases 20 --probe_budget_nodes 8 --max_edge_probes 16 --base_k 2 --rho_protect 0.25 --eta_overlap 0.10 --run_edge_forgetting --run_patch_penalty --output_dir outputs\fgap_stage7cd_edge_patch`

Original GMTracker source files modified: no

LLM API called in this stage: no

Cases: 20

NaN/Inf count: 0/0

Label: controlled internal edge-forgetting / patch-penalty experiment, not official benchmark

## Edge Forgetting Result
| method | cases | candidate_reduction | component_cost_reduction | agreement_with_full | agreement_with_frozen_fgap | candidate_gt_retention | MOTA | IDF1 | switches | probe_count_node | probe_count_edge | GraphNet/SCS calls | runtime_ms | invariant_pass_rate | repair_rate | fallback_rate | NaN/Inf | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen_fgap_no_llm | 20 | 0.3796 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 277.9897 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| node_only_sensitivity | 20 | 0.3796 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 0.8107 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| edge_only_sensitivity | 20 | 0.4370 | 0.0411 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 0.0000 | 16.0000 | 1.00/0.00 | 2.9002 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| node_edge_sensitivity | 20 | 0.3713 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 16.0000 | 9.00/9.00 | 2.9002 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |

## Patch Penalty Result
| method | cases | candidate_reduction | component_cost_reduction | agreement_with_full | agreement_with_frozen_fgap | candidate_gt_retention | MOTA | IDF1 | switches | probe_count_node | probe_count_edge | GraphNet/SCS calls | runtime_ms | invariant_pass_rate | repair_rate | fallback_rate | NaN/Inf | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen_fgap_no_llm | 20 | 0.3796 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 277.9897 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| student_candidate_prior | 20 | 0.5929 | 0.1414 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 0.8824 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| node_edge_sensitivity | 20 | 0.3713 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 16.0000 | 9.00/9.00 | 2.9002 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| student_candidate_prior_patch | 20 | 0.3795 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 2.3270 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| node_edge_sensitivity_patch | 20 | 0.3724 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 16.0000 | 9.00/9.00 | 1.9592 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |

## Combined Comparison
| method | cases | candidate_reduction | component_cost_reduction | agreement_with_full | agreement_with_frozen_fgap | candidate_gt_retention | MOTA | IDF1 | switches | probe_count_node | probe_count_edge | GraphNet/SCS calls | runtime_ms | invariant_pass_rate | repair_rate | fallback_rate | NaN/Inf | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen_fgap_no_llm | 20 | 0.3796 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 277.9897 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| llm_hybrid | 20 | 0.5295 | 0.0455 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 268.4634 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| student_probe_selection | 20 | 0.5976 | 0.1395 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 266.7789 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| student_candidate_prior | 20 | 0.5929 | 0.1414 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 0.8824 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| node_only_sensitivity | 20 | 0.3796 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 0.8107 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| edge_only_sensitivity | 20 | 0.4370 | 0.0411 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 0.0000 | 16.0000 | 1.00/0.00 | 2.9002 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| node_edge_sensitivity | 20 | 0.3713 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 16.0000 | 9.00/9.00 | 2.9002 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| student_candidate_prior_patch | 20 | 0.3795 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 2.3270 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| node_edge_sensitivity_patch | 20 | 0.3724 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 16.0000 | 9.00/9.00 | 1.9592 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |

## Interpretation

This run covers the two original-draft alignment gaps: edge-level forgetting and overlap-aware patch score correction.
Whether edge forgetting or patch correction improves pruning should be judged from the same-case candidate reduction and assignment agreement columns above. GT retention is reported only post-hoc when available.

## Limitations

This is a small controlled internal MOT subset. It is not an official benchmark, does not train the tracker, and does not claim SOTA.
