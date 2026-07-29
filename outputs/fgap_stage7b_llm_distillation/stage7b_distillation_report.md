# Stage 7B LLM Distillation

Command: `python experiments\fgap_stage7\run_stage7b_llm_distillation.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --teacher_output_dir outputs\fgap_stage7a_llm_guided_fgap_api_budget --api_key_file D:\coding\C\api --llm_model gpt-4.1-mini --max_teacher_cases 20 --max_usd 3.00 --probe_budget_nodes 8 --student_model_type random_forest --eval_split case --output_dir outputs\fgap_stage7b_llm_distillation`
Teacher command: `python experiments\fgap_stage7\run_stage7a_llm_guided_fgap.py --mot_root D:\coding\C\MOT17\train --npy_root npytrain_gt --sequences MOT17-05 MOT17-09 MOT17-10 --max_frames 20 --llm_mode api --api_key_file D:\coding\C\api --llm_model gpt-4.1-mini --max_cases 20 --max_usd 3.0 --max_output_tokens 500 --probe_budget_nodes 8 --methods fgap_no_llm llm_probe_selection llm_candidate_prior llm_strategy_gate llm_hybrid --output_dir outputs\fgap_stage7a_llm_guided_fgap_api_budget`
Original GMTracker source files modified: no.
API key remained private: yes.
Caveat: controlled internal LLM distillation experiment, not official benchmark.

## Teacher

Teacher cases: 20
Teacher parse success rate: 1.0
Teacher estimated cost USD: 0.025794
Teacher actual cost USD: 0.020285200000000003
Prompt leakage hits: none

## Dataset

Node rows: 256
Edge rows: 848
Positive node label rate: 0.5625
Positive edge label rate: 0.1050
Strategy labels: `{'affinity_union': 18, 'adaptive_k': 1, 'motion_union': 1}`

## Student Metrics

- node: {'status': 'trained', 'val_rows': 96, 'task': 'node', 'roc_auc': 0.7964409722222222, 'f1': 0.7294117647058823, 'precision': 0.8378378378378378, 'recall': 0.6458333333333334, 'positive_rate': 0.5}
- edge: {'status': 'trained', 'val_rows': 384, 'task': 'edge', 'roc_auc': 0.7237979601748423, 'f1': 0.0975609756097561, 'precision': 0.16666666666666666, 'recall': 0.06896551724137931, 'positive_rate': 0.07552083333333333}
- strategy: {'task': 'strategy', 'status': 'trained', 'val_rows': 6, 'accuracy': 0.3333333333333333, 'macro_f1': 0.25}

## Downstream Comparison

| method | cases | cand red | agree no-LLM | agree LLM | invariant | NaN/Inf |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| fgap_no_llm | 6 | 0.4531 | 1.0000 | 1.0 | 1.0000 | 0/0 |
| llm_hybrid | 6 | 0.5807 | 1.0000 | 1.0 | 1.0000 | 0/0 |
| student_probe_selection | 6 | 0.6589 | 1.0000 | 1.0 | 1.0000 | 0/0 |
| student_candidate_prior | 6 | 0.6641 | 1.0000 | 1.0 | 1.0000 | 0/0 |
| student_strategy_gate | 6 | 0.5365 | 1.0000 | 1.0 | 1.0000 | 0/0 |
| student_hybrid | 6 | 0.5286 | 1.0000 | 1.0 | 1.0000 | 0/0 |

## Conclusions

At least one student trainable: true
Student approximates LLM teacher: see_metrics
Student reduces API cost: true for inference, because student-guided FGAP uses no LLM calls.
Student preserves no-LLM behavior in downstream smoke: true