# Runtime Bottleneck Report

Run: `MOT17-04 exact 5f cache`

## Summary

- Frames profiled: 5
- Total runtime: 1208.44 sec
- Average frame time: 241687.89 ms
- Average GraphNet calls/frame: 63.40
- Average SCS calls/frame: 63.40
- Average probe runs/frame: 61.80
- Model loads: 1
- Checkpoint loads: 1
- Model cache hits/misses: 316/1
- CPU SCS fallback calls: 317

## Average Timing By Category

- baseline_full_gm_ms: 3380.94 ms/frame
- fgap_total_ms: 238305.60 ms/frame
- graphpack_clean_ms: 3272.73 ms/frame
- forgetting_probe_ms: 234998.35 ms/frame
- candidate_scoring_ms: 24.11 ms/frame
- component_build_ms: 8.52 ms/frame
- local_matching_ms: 2.38 ms/frame

## Top 10 Slowest Frames

- frame 3: 353319.85 ms, tracks=39, detections=38, probes=77
- frame 4: 351753.01 ms, tracks=39, detections=38, probes=77
- frame 5: 312427.16 ms, tracks=39, detections=38, probes=77
- frame 2: 190938.80 ms, tracks=39, detections=39, probes=78
- frame 1: 0.62 ms, tracks=0, detections=39, probes=0

## Top 10 Largest Graph Frames

- frame 2: candidates=1521, tracks=39, detections=39, total_ms=190938.80
- frame 3: candidates=1482, tracks=39, detections=38, total_ms=353319.85
- frame 4: candidates=1482, tracks=39, detections=38, total_ms=351753.01
- frame 5: candidates=1482, tracks=39, detections=38, total_ms=312427.16
- frame 1: candidates=0, tracks=0, detections=39, total_ms=0.62

## Diagnosis

The dominant measured category is `forgetting_probe_ms`. Exact sensitivity scales with one clean GraphNet call plus one perturbed GraphNet call per source and target node. If MOT17-04 frames have many active tracks and detections, this multiplies CVXPY/SCS calls and can dominate runtime.

Caching is exact-preserving for model/checkpoint reuse only; budgeted sensitivity is approximate and should not be mixed with exact controlled metric claims.
