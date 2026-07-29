| method | MOTA | IDF1 | FP | FN | IDs | Precision | Recall | MT | ML | PT | Cand.Red. | caveat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline_full_gm_adapter | 0.7330010478925109 | 0.7796627106328159 | 0.0 | 707.0 | 15.0 | 1.0 | 0.7387319108726289 | 43 | 8 | 17 | 0.0 | controlled subset; HOTA unavailable locally |
| FGAP_adaptive_k_affinity_motion_union | 0.7333430548852284 | 0.7786159089044318 | 0.0 | 707.0 | 14.0 | 1.0 | 0.7387319108726289 | 43 | 8 | 17 | 0.33008025653508455 | controlled subset; HOTA unavailable locally |
| MOT17_FULL_FIDELITY_FAPMATCHER_STAGE36B | 0.7253153373766115 | 0.7811231172656364 | 0.0 | 707.0 | 50.0 | 1.0 | 0.7387319108726289 | 43 | 8 | 17 | 0.4979337026290337 | controlled subset; HOTA unavailable locally |


## Controlled TrackEval HOTA summaries

- `D:\coding\C\GMTracker\outputs\fgap_stage37f_hota_attempt\stage37f_c_hota\trackeval_output\baseline_full_gm_adapter\pedestrian_summary.txt`: HOTA DetA AssA DetRe DetPr AssRe AssPr LocA OWTA HOTA(0) LocA(0) HOTALocA(0) Dets GT_Dets IDs GT_IDs
79.962 75.248 84.972 75.55 99.47 88.747 92.055 99.794 80.122 80.423 99.521 80.038 2233 2940 52 68
- `D:\coding\C\GMTracker\outputs\fgap_stage37f_hota_attempt\stage37f_c_hota\trackeval_output\confidence_top_p\pedestrian_summary.txt`: HOTA DetA AssA DetRe DetPr AssRe AssPr LocA OWTA HOTA(0) LocA(0) HOTALocA(0) Dets GT_Dets IDs GT_IDs
80.621 75.864 85.677 75.902 99.934 89.265 91.817 99.967 80.642 80.655 99.936 80.603 2233 2940 52 68
- `D:\coding\C\GMTracker\outputs\fgap_stage37f_hota_attempt\stage37f_c_hota\trackeval_output\random_same_retained\pedestrian_summary.txt`: HOTA DetA AssA DetRe DetPr AssRe AssPr LocA OWTA HOTA(0) LocA(0) HOTALocA(0) Dets GT_Dets IDs GT_IDs
18.92 75.748 4.7258 75.836 99.847 8.609 9.5966 99.923 18.931 18.961 99.848 18.932 2233 2940 52 68
- `D:\coding\C\GMTracker\outputs\fgap_stage37f_hota_attempt\stage37f_c_hota\trackeval_output\Stage33A_FGAP\pedestrian_summary.txt`: HOTA DetA AssA DetRe DetPr AssRe AssPr LocA OWTA HOTA(0) LocA(0) HOTALocA(0) Dets GT_Dets IDs GT_IDs
79.799 75.492 84.352 75.689 99.654 88.21 91.513 99.824 79.903 80.03 99.658 79.757 2233 2940 52 68
- `D:\coding\C\GMTracker\outputs\fgap_stage37f_hota_attempt\stage37f_c_hota\trackeval_output\Stage36B_38D_full_fidelity\pedestrian_summary.txt`: HOTA DetA AssA DetRe DetPr AssRe AssPr LocA OWTA HOTA(0) LocA(0) HOTALocA(0) Dets GT_Dets IDs GT_IDs
78.597 75.156 82.196 75.498 99.401 86.634 89.512 99.909 78.776 79.162 99.583 78.832 2233 2940 52 68
