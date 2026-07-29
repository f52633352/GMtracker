# final main table patched

Main evidence summary. MOT is controlled subset; ScanNet is LoFTR-backed metric-aligned external baseline; 3DMatch is GeoTransformer CPU-smoke.

| task | method | split/status | core metrics | caveat |
|---|---|---|---|---|
| MOT17 | baseline_full_gm_adapter | MOT_CONTROLLED_METRIC_ALIGNED_CORE | MOTA 0.7330010478925109, IDF1 0.7796627106328159, Cand.Red. 0.0 | controlled internal MOT-style evaluation, not official MOTChallenge; HOTA/MT/ML unavailable |
| MOT17 | FGAP_adaptive_k_affinity_motion_union | MOT_CONTROLLED_METRIC_ALIGNED_CORE | MOTA 0.7333430548852284, IDF1 0.7786159089044318, Cand.Red. 0.33008025653508455 | controlled internal MOT-style evaluation, not official MOTChallenge; HOTA/MT/ML unavailable |
| ScanNet | LoFTR corrected baseline | METRIC_ALIGNED_EXTERNAL_BASELINE | AUC@20 66.65039858029819, P 61.50829576922657, MS 61.50829576922657, Cand.Red. 0.0 | LoFTR-backed external baseline; not original GMatcher reproduction or full ScanNet benchmark. |
| ScanNet | FAPMatcher-LoFTR | FAPMATCHER_EXTERNAL_BASELINE_INTEGRATION | AUC@20 72.02774860695216, P 73.4875299265299, MS 64.3006781693149, Cand.Red. 0.24996957783372645 | Metric-aligned LoFTR external-baseline integration only. |
| 3DMatch | GeoTransformer CPU-smoke baseline | CPU_SMOKE_LOCAL_RECOVERED_PAIRS | IR 0.01723592887066461, RR 0.125, Cand.Red. 0.0 | CPU-smoke adapter only; not official GeoTransformer or full 3DMatch benchmark. |
| 3DMatch | LOCAL_PROXY_ONLY | CPU_SMOKE_LOCAL_RECOVERED_PAIRS | IR 0.017899961829385594, RR 0.125, Cand.Red. 0.5000054952372347 | CPU-smoke adapter only; not official GeoTransformer or full 3DMatch benchmark. |
| 3DMatch | Locked Stage28 LLM/Student | CPU_SMOKE_LOCAL_RECOVERED_PAIRS | IR 0.01798226546052337, RR 0.125, Cand.Red. 0.5999977627442525 | CPU-smoke adapter only; not official GeoTransformer or full 3DMatch benchmark. |
| 3DMatch | Stage27 fixed LLM/Student diagnostic | CPU_SMOKE_LOCAL_RECOVERED_PAIRS | IR 0.01806211860553156, RR 0.125, Cand.Red. 0.5999977627442525 | CPU-smoke adapter only; not official GeoTransformer or full 3DMatch benchmark. |
| 3DMatch | confidence top-p | CPU_SMOKE_LOCAL_RECOVERED_PAIRS | IR 0.017972005431135748, RR 0.125, Cand.Red. 0.5999977627442525 | CPU-smoke adapter only; not official GeoTransformer or full 3DMatch benchmark. |
| 3DMatch | random pruning | CPU_SMOKE_LOCAL_RECOVERED_PAIRS | IR 0.01717962383564966, RR 0.125, Cand.Red. 0.5999977627442525 | CPU-smoke adapter only; not official GeoTransformer or full 3DMatch benchmark. |
