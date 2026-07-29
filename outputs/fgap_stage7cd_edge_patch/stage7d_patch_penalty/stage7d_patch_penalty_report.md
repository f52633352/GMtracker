# Stage 7D Patch Overlap Penalty

Exact command:
`python experiments\fgap_stage7\run_stage7cd_edge_patch.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --student_dir outputs\fgap_stage7b_llm_distillation\models --teacher_dir outputs\fgap_stage7a_llm_guided_fgap_api_budget --sequences MOT17-05 MOT17-09 MOT17-10 --max_cases 20 --probe_budget_nodes 8 --max_edge_probes 16 --base_k 2 --rho_protect 0.25 --eta_overlap 0.10 --run_edge_forgetting --run_patch_penalty --output_dir outputs\fgap_stage7cd_edge_patch`

Original GMTracker source files modified: no

Label: controlled internal edge-forgetting / patch-penalty experiment, not official benchmark

## Result
| method | cases | candidate_reduction | component_cost_reduction | agreement_with_full | agreement_with_frozen_fgap | candidate_gt_retention | MOTA | IDF1 | switches | probe_count_node | probe_count_edge | GraphNet/SCS calls | runtime_ms | invariant_pass_rate | repair_rate | fallback_rate | NaN/Inf | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen_fgap_no_llm | 20 | 0.3796 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 277.9897 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| student_candidate_prior | 20 | 0.5929 | 0.1414 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 0.8824 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| node_edge_sensitivity | 20 | 0.3713 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 16.0000 | 9.00/9.00 | 2.9002 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| student_candidate_prior_patch | 20 | 0.3795 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 0.0000 | 9.00/9.00 | 2.3270 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |
| node_edge_sensitivity_patch | 20 | 0.3724 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |  |  |  | 8.0000 | 16.0000 | 9.00/9.00 | 1.9592 | 1.0000 | 0.0000 | 0.0000 | 0/0 | controlled internal; not official benchmark |

Patch implementation: score correction only. No neural patch loss was trained.
