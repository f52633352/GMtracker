# Stage 36B MOT17 Metric Recompute

- Blockers: `none`

| method | MOTA | IDF1 | FP | FN | IDs | Precision | Recall | Cand. Red. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_full_gm_adapter | 0.7330010478925109 | 0.7796627106328159 | 0.0 | 707.0 | 15.0 | 1.0 | 0.7387319108726289 | 0.0 |
| FGAP_adaptive_k_affinity_motion_union | 0.7333430548852284 | 0.7786159089044318 | 0.0 | 707.0 | 14.0 | 1.0 | 0.7387319108726289 | 0.33008025653508455 |
| MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B | 0.7253153373766115 | 0.7811231172656364 | 0.0 | 707.0 | 50.0 | 1.0 | 0.7387319108726289 | 0.4979337026290337 |
| confidence_top_p_same_retained | 0.7340803228049535 | 0.7911716273141465 | 0.0 | 707.0 | 12.0 | 1.0 | 0.7387319108726289 | same_retained |
| random_same_retained | 0.08526162096482356 | 0.13550712644448115 | 0.0 | 707.0 | 2021.0 | 1.0 | 0.7387319108726289 | same_retained |
