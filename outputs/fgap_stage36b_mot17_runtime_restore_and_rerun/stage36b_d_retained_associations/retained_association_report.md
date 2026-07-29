# Retained Association Generation

- Blockers: `none`
- Stage34A selected config: `{"anchor": "top75", "candidate_reduction": 0.5, "llm_prior_weight": 1.0, "motion_protect": true, "objective_proxy": 1.303002127510727, "sensitivity_keep_weight": 2.0, "target": 0.5}`

| method | frames | candidate_count | retained_count | candidate_reduction |
| --- | ---: | ---: | ---: | ---: |
| full_fidelity | 200 | 34119 | 17130 | 0.497934 |
| confidence_top_p | 200 | 34119 | 17124 | 0.498110 |
| random_same_retained | 200 | 34144 | 17141 | 0.497979 |
