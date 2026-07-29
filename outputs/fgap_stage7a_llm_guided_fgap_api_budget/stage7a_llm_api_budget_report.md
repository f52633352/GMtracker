# Stage 7A LLM-Guided FGAP Prior

Command: `python experiments\fgap_stage7\run_stage7a_llm_guided_fgap.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-05 MOT17-09 MOT17-10 --max_frames 20 --llm_mode api --api_key_file D:\coding\C\api --llm_model gpt-4.1-mini --max_cases 20 --max_usd 3.0 --max_output_tokens 500 --probe_budget_nodes 8 --methods fgap_no_llm llm_probe_selection llm_candidate_prior llm_strategy_gate llm_hybrid --output_dir outputs\fgap_stage7a_llm_guided_fgap_api_budget`
Original GMTracker source files modified: no.
LLM mode used: `api`.
Cases: 20.
Graph summaries: 20.
Prompts: 20.
Parse success rate: 1.0000.
Dry mode status: not_dry_run.
API/local LLM status: ok.
Model requested: `gpt-4.1-mini`.
Models used: `gpt-4.1-mini-2025-04-14`.
API cases attempted: 20.
API cases completed: 20.
Estimated tokens: input=24485, output=10000.
Actual tokens: input=33209, output=4376, total=37585.
Estimated cost USD: 0.025794.
Actual cost USD: 0.020285200000000003.

Caveat: controlled internal LLM-guided experiment, not official benchmark.

## Frozen Baseline Comparison

Frozen baseline: `fgap_no_llm` = adaptive_k_affinity_motion_union without LLM guidance.

| method | branch | cases | cand red | d cand | cost red | agree frozen | probes | calls | fallback | invariant | repair | NaN/Inf |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| fgap_no_llm | frozen_non_llm_fgap | 20 | 0.3750 | +0.0000 | 0.0000 | 1.0000 | 8.00 | 9.00 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| llm_probe_selection | llm_guided | 20 | 0.5977 | +0.2228 | 0.1395 | 1.0000 | 8.00 | 9.00 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| llm_candidate_prior | llm_guided | 20 | 0.5912 | +0.2162 | 0.0930 | 1.0000 | 8.00 | 9.00 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| llm_strategy_gate | llm_guided | 20 | 0.5283 | +0.1533 | 0.0455 | 1.0000 | 8.00 | 9.00 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| llm_hybrid | llm_guided | 20 | 0.5295 | +0.1545 | 0.0455 | 1.0000 | 8.00 | 9.00 | 0.0000 | 1.0000 | 0.0000 | 0/0 |

## Conclusions

LLM improves over no-LLM FGAP: true.
LLM reduces probe cost: false.
LLM causes regressions: false.