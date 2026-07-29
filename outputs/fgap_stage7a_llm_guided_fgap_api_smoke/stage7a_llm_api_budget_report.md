# Stage 7A LLM-Guided FGAP Prior

Command: `python experiments\fgap_stage7\run_stage7a_llm_guided_fgap.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-05 MOT17-09 MOT17-10 --max_frames 20 --llm_mode api --api_key_file D:\coding\C\api --llm_model gpt-4.1-mini --smoke_max_cases 3 --max_cases 3 --max_usd 0.50 --max_output_tokens 500 --probe_budget_nodes 8 --methods fgap_no_llm llm_probe_selection llm_candidate_prior llm_strategy_gate llm_hybrid --output_dir outputs\fgap_stage7a_llm_guided_fgap_api_smoke`
Original GMTracker source files modified: no.
LLM mode used: `api`.
Cases: 3.
Graph summaries: 3.
Prompts: 3.
Parse success rate: 1.0000.
Dry mode status: not_dry_run.
API/local LLM status: ok.
Model requested: `gpt-4.1-mini`.
Models used: `gpt-4.1-mini-2025-04-14`.
API cases attempted: 3.
API cases completed: 3.
Estimated tokens: input=3539, output=1500.
Actual tokens: input=4787, output=606, total=5393.
Estimated cost USD: 0.003816.
Actual cost USD: 0.0028844.

Caveat: controlled internal LLM-guided experiment, not official benchmark.

## Frozen Baseline Comparison

Frozen baseline: `fgap_no_llm` = adaptive_k_affinity_motion_union without LLM guidance.

| method | branch | cases | cand red | d cand | cost red | agree frozen | probes | calls | fallback | invariant | repair | NaN/Inf |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| fgap_no_llm | frozen_non_llm_fgap | 3 | 0.2975 | +0.0000 | 0.0000 | 1.0000 | 8.00 | 9.00 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| llm_probe_selection | llm_guided | 3 | 0.5561 | +0.2587 | 0.3229 | 1.0000 | 8.00 | 9.00 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| llm_candidate_prior | llm_guided | 3 | 0.5498 | +0.2523 | 0.0000 | 1.0000 | 8.00 | 9.00 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| llm_strategy_gate | llm_guided | 3 | 0.4936 | +0.1962 | 0.0000 | 1.0000 | 8.00 | 9.00 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| llm_hybrid | llm_guided | 3 | 0.5093 | +0.2118 | 0.0000 | 1.0000 | 8.00 | 9.00 | 0.0000 | 1.0000 | 0.0000 | 0/0 |

## Conclusions

LLM improves over no-LLM FGAP: true.
LLM reduces probe cost: false.
LLM causes regressions: false.
