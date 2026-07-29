# Runtime Bottleneck Report

Run: `MOT17-04 exact 10f cache`

## Summary

- Frames profiled: 10
- Total runtime: 2608.16 sec
- Average frame time: 260816.27 ms
- Average GraphNet calls/frame: 71.10
- Average SCS calls/frame: 71.10
- Average probe runs/frame: 69.30
- Model loads: 1
- Checkpoint loads: 1
- Model cache hits/misses: 710/1
- CPU SCS fallback calls: 711

## Average Timing By Category

- baseline_full_gm_ms: 3214.74 ms/frame
- fgap_total_ms: 257600.25 ms/frame
- graphpack_clean_ms: 3202.88 ms/frame
- forgetting_probe_ms: 254355.82 ms/frame
- candidate_scoring_ms: 28.21 ms/frame
- component_build_ms: 10.59 ms/frame
- local_matching_ms: 3.38 ms/frame

## Top 10 Slowest Frames

- frame 9: 364679.12 ms, tracks=39, detections=38, probes=77
- frame 8: 343570.74 ms, tracks=39, detections=38, probes=77
- frame 5: 314185.72 ms, tracks=39, detections=38, probes=77
- frame 4: 312846.29 ms, tracks=39, detections=38, probes=77
- frame 6: 302258.13 ms, tracks=39, detections=38, probes=77
- frame 3: 298771.69 ms, tracks=39, detections=38, probes=77
- frame 7: 291032.02 ms, tracks=39, detections=38, probes=77
- frame 10: 223102.93 ms, tracks=39, detections=37, probes=76
- frame 2: 157715.74 ms, tracks=39, detections=39, probes=78
- frame 1: 0.37 ms, tracks=0, detections=39, probes=0

## Top 10 Largest Graph Frames

- frame 2: candidates=1521, tracks=39, detections=39, total_ms=157715.74
- frame 3: candidates=1482, tracks=39, detections=38, total_ms=298771.69
- frame 4: candidates=1482, tracks=39, detections=38, total_ms=312846.29
- frame 5: candidates=1482, tracks=39, detections=38, total_ms=314185.72
- frame 6: candidates=1482, tracks=39, detections=38, total_ms=302258.13
- frame 7: candidates=1482, tracks=39, detections=38, total_ms=291032.02
- frame 8: candidates=1482, tracks=39, detections=38, total_ms=343570.74
- frame 9: candidates=1482, tracks=39, detections=38, total_ms=364679.12
- frame 10: candidates=1443, tracks=39, detections=37, total_ms=223102.93
- frame 1: candidates=0, tracks=0, detections=39, total_ms=0.37

## Diagnosis

The dominant measured category is `forgetting_probe_ms`. Exact sensitivity scales with one clean GraphNet call plus one perturbed GraphNet call per source and target node. If MOT17-04 frames have many active tracks and detections, this multiplies CVXPY/SCS calls and can dominate runtime.

Caching is exact-preserving for model/checkpoint reuse only; budgeted sensitivity is approximate and should not be mixed with exact controlled metric claims.
