# Main Evidence Summary

| task | baseline | method | split | core metrics | candidate reduction | status/caveat |
| --- | --- | --- | --- | --- | --- | --- |
| MOT17 | GMTracker controlled adapter | FGAP adaptive motion union | controlled internal subset | MOTA 0.7333 / IDF1 0.7786 | 0.3301 | controlled only; HOTA unavailable |
| ScanNet | LoFTR corrected | FAPMatcher-LoFTR | held-out ScanNet-mini 6 pairs | AUC@20 72.0277, P 73.4875 | 0.2500 | external baseline; not original GMatcher |
| 3DMatch | GeoTransformer CPU-smoke | Locked Stage28 LLM/Student | 80 local recovered pairs | FMR 0.0875, IR 0.0180, RR 0.1250 | 0.6000 | CPU-smoke only; mixed metrics |
