# Stage 7A: LLM-Guided FGAP Prior

This folder contains an isolated controlled experiment that uses an LLM as a
teacher/prior for FGAP probe selection and candidate pruning. It does not modify
original GMTracker source files and does not train a network.

Experimental structure:

- `fgap_no_llm` is the frozen non-LLM FGAP baseline
  (`adaptive_k_affinity_motion_union` behavior).
- `llm_probe_selection`, `llm_candidate_prior`, `llm_strategy_gate`, and
  `llm_hybrid` are the explicit LLM-guided branch variants.
- LLM branch rows are compared against the frozen baseline only when live
  parsed LLM predictions are available.
- Dry mode writes graph summaries, prompts, schema records, runs only the
  frozen `fgap_no_llm` baseline, and marks LLM methods as
  `not_run_no_llm_predictions`.

The LLM is only given compact graph summaries:

- node counts
- affinity and score-map margin statistics
- candidate graph component statistics
- motion/IoU uncertainty statistics
- per-node risk summaries

The prompt excludes GT identity, GT matches, final metric labels, and baseline
assignments. The LLM is asked to select risky probe nodes, candidate-priority
edges, and a pruning strategy. It is not asked to predict matches.

Dry run:

```powershell
python experiments\fgap_stage7\run_stage7a_llm_guided_fgap.py `
  --mot_root D:\coding\C\MOT17\train `
  --npy_root npytrain_gt `
  --sequences MOT17-05 MOT17-09 MOT17-10 `
  --max_frames 20 `
  --llm_mode dry_run `
  --probe_budget_nodes 8 `
  --methods fgap_no_llm llm_probe_selection llm_candidate_prior llm_strategy_gate llm_hybrid `
  --output_dir outputs\fgap_stage7a_llm_guided_fgap
```

API mode requires `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL`.
Local mode requires `LOCAL_LLM_ENDPOINT` or an OpenAI-compatible
`OPENAI_BASE_URL`.

Outputs:

- `llm_graph_summaries.jsonl`
- `llm_prompts.jsonl`
- `llm_raw_responses.jsonl`
- `llm_parsed_predictions.jsonl`
- `llm_parse_errors.csv`
- `llm_method_results.csv`
- `llm_probe_diagnostics.csv`
- `llm_runtime_summary.csv`
- `stage7a_llm_guided_report.md`

This is a controlled internal pairwise MOT experiment, not an official MOT
benchmark.

## Stage 7B Distillation

Stage 7B distills the saved Stage 7A LLM teacher outputs into lightweight local
students:

- node probe-priority student
- candidate-edge priority student
- graph strategy student

The students do not predict final matches and do not use GT labels, baseline
assignments, or final metrics as labels. If fewer than 10 parsed teacher cases
are available, Stage 7B writes datasets/reports only and labels the run as a
tiny proof-of-concept.

```powershell
python experiments\fgap_stage7\run_stage7b_llm_distillation.py `
  --mot_root D:\coding\C\MOT17\train `
  --npy_root npytrain_gt `
  --teacher_output_dir outputs\fgap_stage7a_llm_guided_fgap_api_budget `
  --api_key_file D:\coding\C\api `
  --llm_model gpt-4.1-mini `
  --max_teacher_cases 20 `
  --max_usd 3.00 `
  --probe_budget_nodes 8 `
  --student_model_type random_forest `
  --eval_split case `
  --output_dir outputs\fgap_stage7b_llm_distillation
```
# Stage 7C/D: Edge Forgetting and Patch Penalty

Stage 7C/D is a controlled internal experiment that builds on the frozen non-LLM FGAP baseline and the Stage 7B local student outputs.

It adds:

- Stage 7C edge-level forgetting sensitivity with budgeted edge probes.
- Stage 7D overlap-aware patch score correction for candidate pruning.
- Stage 7E same-case comparison across frozen FGAP, LLM/student branches, edge forgetting, and patch-corrected variants.

It does not modify original GMTracker source files, does not train GMTracker/GraphNet/SuperGlue/SuperPoint/GeoTransformer, does not call the LLM API, and does not run an official benchmark.

Command:

```powershell
python experiments\fgap_stage7\run_stage7cd_edge_patch.py `
  --mot_root D:\coding\C\MOT17\train `
  --npy_root npytrain_gt `
  --student_dir outputs\fgap_stage7b_llm_distillation\models `
  --teacher_dir outputs\fgap_stage7a_llm_guided_fgap_api_budget `
  --sequences MOT17-05 MOT17-09 MOT17-10 `
  --max_cases 20 `
  --probe_budget_nodes 8 `
  --max_edge_probes 16 `
  --base_k 2 `
  --rho_protect 0.25 `
  --eta_overlap 0.10 `
  --run_edge_forgetting `
  --run_patch_penalty `
  --output_dir outputs\fgap_stage7cd_edge_patch
```

Outputs:

- `outputs/fgap_stage7cd_edge_patch/stage7c_edge_forgetting/edge_probe_details.csv`
- `outputs/fgap_stage7cd_edge_patch/stage7c_edge_forgetting/node_vs_edge_vs_both.csv`
- `outputs/fgap_stage7cd_edge_patch/stage7d_patch_penalty/patch_penalty_results.csv`
- `outputs/fgap_stage7cd_edge_patch/stage7d_patch_penalty/patch_overlap_details.csv`
- `outputs/fgap_stage7cd_edge_patch/stage7e_combined_comparison.csv`
- `outputs/fgap_stage7cd_edge_patch/stage7cd_dashboard.json`
- `outputs/fgap_stage7cd_edge_patch/stage7cd_final_report.md`

# Stage 7E: Edge/Patch Calibration

Stage 7E calibrates the Stage 7C/D edge fusion and patch correction parameters on the same small controlled MOT subset. It does not call the LLM API and does not use GT labels for candidate construction, pruning, sensitivity, patch scoring, or parameter selection. GT retention is reported only post-hoc.

Command:

```powershell
python experiments\fgap_stage7\run_stage7e_edge_patch_calibration.py `
  --mot_root D:\coding\C\MOT17\train `
  --npy_root npytrain_gt `
  --student_dir outputs\fgap_stage7b_llm_distillation\models `
  --teacher_dir outputs\fgap_stage7a_llm_guided_fgap_api_budget `
  --stage7cd_dir outputs\fgap_stage7cd_edge_patch `
  --sequences MOT17-05 MOT17-09 MOT17-10 `
  --max_cases 20 `
  --probe_budget_nodes 8 `
  --max_edge_probes 16 `
  --base_k 2 `
  --run_edge_fusion_ablation `
  --run_patch_ablation `
  --run_final_calibrated_comparison `
  --output_dir outputs\fgap_stage7e_edge_patch_calibration
```

Outputs:

- `outputs/fgap_stage7e_edge_patch_calibration/edge_fusion_ablation.csv`
- `outputs/fgap_stage7e_edge_patch_calibration/patch_parameter_ablation.csv`
- `outputs/fgap_stage7e_edge_patch_calibration/final_calibrated_comparison.csv`
- `outputs/fgap_stage7e_edge_patch_calibration/stage7e_calibration_dashboard.json`
- `outputs/fgap_stage7e_edge_patch_calibration/stage7e_calibration_report.md`
