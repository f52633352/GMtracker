# Stage 36B MOT17 Metric Recompute

- Blockers: `none`

| method | MOTA | IDF1 | FP | FN | IDs | Precision | Recall | Cand. Red. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_full_gm_adapter | 0.7330010478925109 | 0.7796627106328159 | 0.0 | 707.0 | 15.0 | 1.0 | 0.7387319108726289 | 0.0 |
| FGAP_adaptive_k_affinity_motion_union | 0.7333430548852284 | 0.7786159089044318 | 0.0 | 707.0 | 14.0 | 1.0 | 0.7387319108726289 | 0.33008025653508455 |
| MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B | 0.8163806288571376 | 0.8671754758420839 | 0.0 | 214.0 | 2.0 | 1.0 | 0.8191430597963641 | 0.49891458941537536 |
| confidence_top_p_same_retained | 0.8149994133875244 | 0.8688094627701884 | 0.0 | 214.0 | 3.0 | 1.0 | 0.8191430597963641 | same_retained |
| random_same_retained | 0.12238022864755568 | 0.18791627778467154 | 0.0 | 214.0 | 823.0 | 1.0 | 0.8191430597963641 | same_retained |
