# Runtime Bottleneck Report

Run: `MOT17-04 budgeted 30f cache`

## Summary

- Frames profiled: 30
- Total runtime: 698.45 sec
- Average frame time: 23281.67 ms
- Average GraphNet calls/frame: 9.67
- Average SCS calls/frame: 9.67
- Average probe runs/frame: 7.73
- Model loads: 1
- Checkpoint loads: 1
- Model cache hits/misses: 289/1
- CPU SCS fallback calls: 290

## Average Timing By Category

- baseline_full_gm_ms: 2152.36 ms/frame
- fgap_total_ms: 21127.94 ms/frame
- graphpack_clean_ms: 2171.09 ms/frame
- forgetting_probe_ms: 18919.69 ms/frame
- candidate_scoring_ms: 25.56 ms/frame
- component_build_ms: 8.79 ms/frame
- local_matching_ms: 2.47 ms/frame

## Top 10 Slowest Frames

- frame 6: 40878.00 ms, tracks=39, detections=38, probes=8
- frame 4: 40347.32 ms, tracks=39, detections=38, probes=8
- frame 5: 39414.76 ms, tracks=39, detections=38, probes=8
- frame 8: 38591.13 ms, tracks=39, detections=38, probes=8
- frame 7: 37899.66 ms, tracks=39, detections=38, probes=8
- frame 3: 36305.01 ms, tracks=39, detections=38, probes=8
- frame 9: 35398.03 ms, tracks=39, detections=38, probes=8
- frame 14: 25568.34 ms, tracks=39, detections=37, probes=8
- frame 28: 22407.08 ms, tracks=39, detections=37, probes=8
- frame 17: 22371.01 ms, tracks=39, detections=37, probes=8

## Top 10 Largest Graph Frames

- frame 2: candidates=1521, tracks=39, detections=39, total_ms=20439.60
- frame 3: candidates=1482, tracks=39, detections=38, total_ms=36305.01
- frame 4: candidates=1482, tracks=39, detections=38, total_ms=40347.32
- frame 5: candidates=1482, tracks=39, detections=38, total_ms=39414.76
- frame 6: candidates=1482, tracks=39, detections=38, total_ms=40878.00
- frame 7: candidates=1482, tracks=39, detections=38, total_ms=37899.66
- frame 8: candidates=1482, tracks=39, detections=38, total_ms=38591.13
- frame 9: candidates=1482, tracks=39, detections=38, total_ms=35398.03
- frame 10: candidates=1443, tracks=39, detections=37, total_ms=19114.40
- frame 11: candidates=1443, tracks=39, detections=37, total_ms=20429.79

## Diagnosis

The dominant measured category is `forgetting_probe_ms`. Exact sensitivity scales with one clean GraphNet call plus one perturbed GraphNet call per source and target node. If MOT17-04 frames have many active tracks and detections, this multiplies CVXPY/SCS calls and can dominate runtime.

Caching is exact-preserving for model/checkpoint reuse only; budgeted sensitivity is approximate and should not be mixed with exact controlled metric claims.
