# CVXPY / SCS Backend Audit

- cvxpy version: 1.9.1
- scs version: 3.2.11
- installed solvers: CLARABEL, SCS, SCIPY, HIGHS, OSQP
- cp.SCS available: True
- GPU SCS _scs_gpu missing: True
- CPU SCS solve succeeds: True

| test | success | status | finite | exception |
|---|---:|---|---:|---|
| SCS_gpu_true_indirect | False | None | False | cannot import name '_scs_gpu' from 'scs' (C:\Users\fx\AppData\Roaming\Python\Python313\site-packages\scs\__init__.py) |
| SCS_gpu_false_indirect | True | optimal | True |  |
| SCS_indirect | True | optimal | True |  |
| SCS_default | True | optimal | True |  |
