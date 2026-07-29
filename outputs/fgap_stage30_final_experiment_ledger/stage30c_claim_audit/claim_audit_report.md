# Stage 30 Claim Audit

- **FAPMatcher reduces candidate space**: `SUPPORTED` — ScanNet LoFTR and 3DMatch CPU-smoke use retained IDs/candidate reduction; MOT controlled subset also has reduction markers.
- **FAPMatcher preserves matching/tracking quality**: `WEAK_SUPPORTED` — Supported in ScanNet and mixed 3DMatch CPU-smoke; MOT controlled subset is small and IDF1 slightly lower overall.
- **FAPMatcher improves matching quality**: `WEAK_SUPPORTED` — ScanNet held-out LoFTR external baseline improves AUC/P/MS; 3DMatch all-pair CPU-smoke has small mixed gains only.
- **LLM/Student has causal effect**: `SUPPORTED` — 3DMatch Stage 29 retained IDs differ due to LLM/Student; Stage 26/27 traced causal retained-ID changes.
- **LLM/Student improves metrics**: `WEAK_SUPPORTED` — 3DMatch all-pair CPU-smoke improves IR/RTE slightly vs local proxy but worsens RRE; conservative mixed claim only.
- **Forgetting sensitivity is useful**: `WEAK_SUPPORTED` — Used in ScanNet and 3DMatch pipelines, but ablation strength varies and CPU-smoke/external-baseline caveats apply.
- **ScanNet metric-aligned improvement is supported**: `SUPPORTED` — Stage 19 LoFTR vs FAPMatcher-LoFTR same held-out split improves AUC@5/10/20, P, and MS with reduction.
- **3DMatch CPU-smoke candidate reduction is supported**: `SUPPORTED` — Stage 29 all 80 recovered pairs has fresh retained-ID metrics and ~60% candidate reduction.
- **3DMatch official benchmark is reproduced**: `NOT_ALLOWED` — Official CUDA extension/full benchmark/exact PIR are unavailable.
- **Original GMatcher / GeoTransformer official reproduction is achieved**: `NOT_ALLOWED` — Stage 17/18 did not find original ScanNet/3DMatch tracks; GeoTransformer route is CPU-smoke adapter.
- **SOTA is achieved**: `NOT_ALLOWED` — No official benchmark or SOTA comparison protocol is available.
- **Full benchmark evaluation is complete**: `NOT_ALLOWED` — MOT is controlled subset; ScanNet is mini external baseline; 3DMatch is CPU-smoke local recovered pairs.

Conservative override: Stage 29 is reported as `MIXED_CPU_SMOKE`, not `STRONG_CPU_SMOKE`, despite the generated Stage 29 claim matrix.
