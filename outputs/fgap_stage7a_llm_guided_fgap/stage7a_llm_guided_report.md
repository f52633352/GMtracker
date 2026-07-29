# Stage 7A LLM-Guided FGAP Prior

Command: `python experiments\fgap_stage7\run_stage7a_llm_guided_fgap.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-05 MOT17-09 MOT17-10 --max_frames 20 --llm_mode dry_run --probe_budget_nodes 8 --methods fgap_no_llm llm_probe_selection llm_candidate_prior llm_strategy_gate llm_hybrid --output_dir outputs\fgap_stage7a_llm_guided_fgap`
Original GMTracker source files modified: no.
LLM mode used: `dry_run`.
Cases: 30.
Graph summaries: 30.
Prompts: 30.
Parse success rate: 0.0000.
Dry mode status: llm_dry_run_no_predictions.
API/local LLM status: not_run.

Caveat: controlled internal LLM-guided experiment, not official benchmark.

## Frozen Baseline Comparison

Frozen baseline: `fgap_no_llm` = adaptive_k_affinity_motion_union without LLM guidance.

| method | branch | cases | cand red | d cand | cost red | agree frozen | probes | calls | fallback | invariant | repair | NaN/Inf |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| fgap_no_llm | frozen_non_llm_fgap | 30 | 0.4032 | +0.0000 | 0.0000 | 1.0000 | 8.00 | 9.00 | 0.0000 | 1.0000 | 0.0000 | 0/0 |
| llm_probe_selection | llm_guided | 30 | not_run | not_run | not_run | not_run | not_run | not_run | not_run | not_run | not_run | not_run |
| llm_candidate_prior | llm_guided | 30 | not_run | not_run | not_run | not_run | not_run | not_run | not_run | not_run | not_run | not_run |
| llm_strategy_gate | llm_guided | 30 | not_run | not_run | not_run | not_run | not_run | not_run | not_run | not_run | not_run | not_run |
| llm_hybrid | llm_guided | 30 | not_run | not_run | not_run | not_run | not_run | not_run | not_run | not_run | not_run | not_run |

## Conclusions

LLM improves over no-LLM FGAP: not_evaluated_no_live_llm.
LLM reduces probe cost: not_evaluated_no_live_llm.
LLM causes regressions: not_evaluated_no_live_llm.
Stage 7A infrastructure is ready, but numerical LLM-guided comparison was not run without a live parsed LLM branch.