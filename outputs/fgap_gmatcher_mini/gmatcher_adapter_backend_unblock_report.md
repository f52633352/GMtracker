# GMatcher Adapter Backend Unblock Report

GMATCHER_BACKEND_STATUS: PASS_PROTECTED_FORWARD_CPU_SCS_SHIM

Protected GraphNet.forward completed under the CPU SCS backend shim without using a fallback solver.

## Backend Cause

- Previous failure: protected `GraphNet.forward` requested `prob.solve(solver=cp.SCS, gpu=True, use_indirect=True)` while `_scs_gpu` was unavailable.
- GPU SCS availability from audit: False
- CPU SCS availability from audit: True

## Verification Summary

- Protected GraphNet.forward called: True
- CVXPY backend shim used: True
- Backend shim change: SCS `gpu=True` rewritten to `gpu=False`; all other solve arguments preserved.
- External faithful wrapper used: False
- Fallback solver used: False
- Full graph solve succeeds: True
- Local subgraph solve succeeds: True
- Assignment available: True
- Score map available: False
- Distribution/proxy available: True
- Outputs finite: True
- Protected source diff: CLEAN
- Ready for clean-vs-forgotten sensitivity: True

## Remaining Blockers

- diffusion / counterfactual node forgetting missing
- clean-vs-forgotten sensitivity pipeline not yet complete
- sensitivity-weighted partition not yet driven by real measured sensitivity
