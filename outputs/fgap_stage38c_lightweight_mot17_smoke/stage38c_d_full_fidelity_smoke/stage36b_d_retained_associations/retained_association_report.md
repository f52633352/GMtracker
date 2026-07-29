# Retained Association Generation

- Blockers: `none`
- Stage34A selected config: `{"anchor": "top75", "candidate_reduction": 0.5, "llm_prior_weight": 1.0, "motion_protect": true, "objective_proxy": 1.303002127510727, "sensitivity_keep_weight": 2.0, "target": 0.5}`

| method | frames | candidate_count | retained_count | candidate_reduction |
| --- | ---: | ---: | ---: | ---: |
| full_fidelity | 80 | 13359 | 6694 | 0.498915 |
| confidence_top_p | 80 | 13359 | 6693 | 0.498989 |
| random_same_retained | 80 | 13384 | 6709 | 0.498730 |
