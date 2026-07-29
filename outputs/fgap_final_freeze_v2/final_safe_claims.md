# Final Safe Claims

- FGAP results are controlled internal experiments on small subsets, not official benchmarks.
- Original GMTracker source files remained protected in the freeze audit.
- Paper-aligned tables may be used only with their controlled/not-official caveats.
- ScanNet and 3DMatch results are mini/descriptor experiments, not full benchmark claims.
- Stage 7A implemented an LLM teacher/prior using compact graph summaries; the LLM did not directly predict final matches.
- Stage 7B showed the node-risk student can approximate teacher probe selection in a small proof-of-concept.
- Stage 7C/D added edge forgetting and overlap-aware patch correction as controlled method components.
- Stage 7E calibrated edge/patch fusion: final calibrated edge+patch improved over frozen FGAP while preserving assignment agreement, but did not beat the strongest student-only branch.
- No Stage 7 official benchmark or SOTA claim is safe.
