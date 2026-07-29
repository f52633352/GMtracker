MOT17 controlled subset, not official MOTChallenge.

| Method | IDF1 | HOTA | MOTA | MT | ML | FP | FN | IDs / IDSw | AssA | DetA | LocA | FPS | Candidate Reduction | Status / Caveat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_full_gm_adapter | 0.7796627106328159 | 79.962 | 0.7330010478925109 | 43 | 8 | 0.0 | 707.0 | 15.0 | 84.972 | 75.248 | 99.794 | NOT_RECORDED | 0.0 | controlled subset; not official MOTChallenge |
| FGAP_adaptive_k_affinity_motion_union | 0.7786159089044318 | 79.799 | 0.7333430548852284 | 43 | 8 | 0.0 | 707.0 | 14.0 | 84.352 | 75.492 | 99.824 | NOT_RECORDED | 0.33008025653508455 | practical MOT controlled row |
| MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B | 0.7811231172656364 | 78.597 | 0.7253153373766115 | 43 | 8 | 0.0 | 707.0 | 50.0 | 82.196 | 75.156 | 99.909 | NOT_RECORDED | 0.4979337026290337 | full-fidelity method-chain evidence; quality trade-off |
| confidence_top_p_same_retained | 0.7911716273141465 | 80.621 | 0.7340803228049535 | NA | NA | 0.0 | 707.0 | 12.0 | 85.677 | 75.864 | 99.967 | NOT_RECORDED | same_retained | same-retained diagnostic baseline |
| random_same_retained | 0.13550712644448115 | 18.92 | 0.08526162096482356 | NA | NA | 0.0 | 707.0 | 2021.0 | 4.7258 | 75.748 | 99.923 | NOT_RECORDED | same_retained | same-retained diagnostic baseline |
