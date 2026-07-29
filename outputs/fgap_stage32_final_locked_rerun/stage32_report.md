# Stage 32 Final Locked Rerun Report

- Protected source diff: `CLEAN`
- LLM API called: `false`
- CUDA attempted: `false`
- MOT locked rerun status: `MOT_RERUN_NOT_AVAILABLE`
- ScanNet locked rerun status: `SCANNET_RERUN_NOT_AVAILABLE`
- 3DMatch locked rerun status: `THREEDMATCH_RERUN_SUCCESS`
- Metric diff passed: `True`
- Metric mismatches: none
- Final reproducibility status: `PARTIAL_LOCKED_RERUN_PASS`

## Claim Labels

- MOT remains controlled subset evidence.
- ScanNet remains LoFTR-backed metric-aligned external baseline evidence.
- 3DMatch remains GeoTransformer CPU-smoke evidence.
- SOTA, full benchmark, and official reproduction claims remain not allowed.

## Blockers

- `MOT_LOCKED_RERUN_COMMAND_NOT_AVAILABLE`
- `SCANNET_LOCKED_RERUN_COMMAND_NOT_AVAILABLE`

## Recommended Next Action

Start paper experiment-section revision using Stage 30/31 ledger and Stage 32 3DMatch locked rerun; complete concrete MOT/ScanNet rerun commands only if full locked rerun is required.
