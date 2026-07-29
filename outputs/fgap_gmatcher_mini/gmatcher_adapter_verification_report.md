# GMatcher Adapter Verification Report

GMATCHER_ADAPTER_STATUS: PARTIAL

Adapter is partially ready: original solver is importable, but one or more verification checks failed.

## Original Solver

- Class/function called: `GMMOT.gmatching.GraphNet.forward`
- Protected solver file: `GMMOT/gmatching.py`
- Checkpoint: `experiments\static\params\0001\params.pt`
- Fallback used: False

## Inputs Passed

- Real ScanNet-mini SuperPoint keypoints and descriptors from descriptor NPZ.
- Descriptors are L2-normalized and padded/truncated to 512D for GraphNet input.
- `kf_gate` is all zeros and `iou` is all ones because ScanNet does not have MOT Kalman gates or boxes.
- Complete-graph start/end incidence matrices are generated with `utils.build_graphs.gh`.

## Outputs

- Full solve success: False
- Local solve success: False
- Assignment available: False
- Score map available from protected forward: False
- Distribution/proxy available: False
- Aggregation valid: False

## Sensitivity Readiness

The adapter can support clean-vs-forgotten sensitivity only if full/local solve succeeds. The protected forward does not expose a soft score map, so the current adapter labels the assignment one-hot output as `distribution_proxy_used=True`.

## Blockers

- cannot import name '_scs_gpu' from 'scs' (C:\Users\fx\AppData\Roaming\Python\Python313\site-packages\scs\__init__.py)

## Local Subgraph Matching

- Local rows: 3
- Valid local rows: 0
