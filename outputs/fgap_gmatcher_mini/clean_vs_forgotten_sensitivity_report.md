# Clean-vs-Forgotten Sensitivity Report

SENSITIVITY_PIPELINE_STATUS: PARTIAL

- Student / teacher importance active: False
- Student can be applied to ScanNet graph features: False
- Importance prior status: IMPORTANCE_PRIOR_ABLATION_ONLY_INVALID_FOR_FULL_METHOD
- Probe target selection: importance-guided budgeted diverse ranking
- Counterfactual node forgetting active: True
- Diffusion model used: False
- Node forgetting valid full method: True
- Edge forgetting active: True
- Clean GraphNet solve uses protected forward: True
- Forgotten GraphNet solves use protected forward: True
- Backend shim used: True
- Fallback solver used: False
- Distribution source: hard_assignment_one_hot_proxy
- Distribution quality: proxy_only
- Sensitivity measured from clean-vs-forgotten output shift: True
- Importance and sensitivity distinct: True
- Node sensitivity non-constant: True
- Edge sensitivity non-constant: True
- Protected source diff: CLEAN

## Remaining Blockers Before Sensitivity-Weighted Partitioning

- Student ScanNet feature adapter is missing; current importance prior is ablation-only.
- GraphNet relaxed score map is unavailable from protected forward; sensitivity uses hard-assignment one-hot proxy.
- Sensitivity-weighted partition has not yet been driven by these measured sensitivities.

- Project can proceed to partition implementation: True
