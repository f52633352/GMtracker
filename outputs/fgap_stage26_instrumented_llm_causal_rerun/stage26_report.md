# Stage 26 Instrumented LLM/Student Causal Rerun

- Protected source diff: `CLEAN`
- LLM API called: `False`
- Decision trace saved: `True`
- Student predictions nonconstant: `True`
- Probe selection changed: `True`
- Sensitivity ranking changed: `True`
- Retained set changed: `True`
- Metric changed: `False`
- Candidate reduction: `0.6`
- Exact PIR available: `False`
- PIR_proxy used: `False`
- Can claim LLM/Student causal effect: `True`
- Can claim LLM/Student metric improvement: `False`
- Method fidelity status: `INSTRUMENTED_CPU_SMOKE_DECISION_TRACE`
- Blockers: `RAW_CORRESPONDENCE_ARRAYS_NOT_SAVED_IN_STAGE20F, NO_METRIC_GAIN_ON_5PAIR_CPU_SMOKE`

Recommended next action: LLM/Student changes decisions but not metrics; rerun with raw correspondence serialization and a larger CPU-smoke split.
