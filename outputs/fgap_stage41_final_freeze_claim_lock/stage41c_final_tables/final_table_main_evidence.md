| task | method | benchmark_status | candidate_reduction | caveat |
| --- | --- | --- | --- | --- |
| MOT17 | baseline_full_gm_adapter | MOT17_CONTROLLED_SUBSET | 0.0 | controlled subset, not official MOTChallenge |
| MOT17 | FGAP_adaptive_k_affinity_motion_union | MOT17_CONTROLLED_SUBSET | 0.33008025653508455 | controlled subset, not official MOTChallenge |
| MOT17 | MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B | MOT17_CONTROLLED_SUBSET | 0.4979337026290337 | controlled subset, not official MOTChallenge |
| ScanNet | LoFTR corrected baseline | SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE | 0.0 | LoFTR-backed external baseline, not original GMatcher reproduction |
| ScanNet | FAPMatcher-LoFTR | SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE | 0.24996957783372645 | LoFTR-backed external baseline, not original GMatcher reproduction |
| 3DMatch | GeoTransformer CPU-smoke baseline | GEOTRANSFORMER_CPU_SMOKE | 0.0 | CPU-smoke only; PIR_proxy is not official PIR |
| 3DMatch | LOCAL_PROXY_ONLY | GEOTRANSFORMER_CPU_SMOKE | 0.5000054952372347 | CPU-smoke only; PIR_proxy is not official PIR |
| 3DMatch | LLM_STUDENT_LOCKED_STAGE28 | GEOTRANSFORMER_CPU_SMOKE | 0.5999977627442525 | CPU-smoke only; PIR_proxy is not official PIR |
| 3DMatch | LLM_STUDENT_STAGE27_FIXED_DIAGNOSTIC | GEOTRANSFORMER_CPU_SMOKE | 0.5999977627442525 | CPU-smoke only; PIR_proxy is not official PIR |
| 3DMatch | confidence_top_p | GEOTRANSFORMER_CPU_SMOKE | 0.5999977627442525 | CPU-smoke only; PIR_proxy is not official PIR |
| 3DMatch | random_pruning | GEOTRANSFORMER_CPU_SMOKE | 0.5999977627442525 | CPU-smoke only; PIR_proxy is not official PIR |
