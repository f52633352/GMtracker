# 3DMatch Original-Plan Gap

- Original intended experiment: official GeoTransformer/3DMatch track with CUDA extension, official data/labels, PIR/FMR/IR/RR/RRE/RTE.
- Current method: GeoTransformer CPU-smoke adapter on all 80 recovered local pairs, with FAPMatcher LLM/Student locked config.
- Metrics: FMR, IR, RR, RRE, RTE, candidate reduction from fresh retained raw correspondence IDs. Exact PIR missing.
- Result: 60% candidate reduction, small/mixed metric gain; CPU-smoke only.
- Missing/why: official CUDA extension blocked by local CUDA/nvcc/MSVC/PyTorch setup; exact PIR labels unavailable.
- Usable: supporting CPU-smoke evidence only.
- Full alignment requires CUDA-capable official extension run and exact PIR/overlap labels.
