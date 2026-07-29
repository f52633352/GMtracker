# Stage 14: Controlled External Baseline Asset Acquisition

This stage focuses only on ScanNet and 3DMatch baseline assets.

It may clone lightweight code repositories into `external/scannet_baselines/` and
`external/threedmatch_baselines/` when `--allow_code_clone` is set. It does not
download full datasets, large checkpoints, run full benchmarks, train models,
install system packages, edit Overleaf, or call LLM APIs.

The output dashboard records whether code, checkpoints, evaluation scripts, data,
and exact-label assets are ready for a minimal baseline smoke test.
