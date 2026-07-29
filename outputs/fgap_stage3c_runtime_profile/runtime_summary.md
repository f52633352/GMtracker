# Runtime Bottleneck Report

Run: `MOT17-04 exact 5f no-cache`

## Summary

- Frames profiled: 5
- Total runtime: 1128.32 sec
- Average frame time: 225664.79 ms
- Average GraphNet calls/frame: 63.40
- Average SCS calls/frame: 63.40
- Average probe runs/frame: 61.80
- Model loads: 317
- Checkpoint loads: 317
- Model cache hits/misses: 0/317
- CPU SCS fallback calls: 317

## Average Timing By Category

- baseline_full_gm_ms: 2987.46 ms/frame
- fgap_total_ms: 222676.07 ms/frame
- graphpack_clean_ms: 2946.75 ms/frame
- forgetting_probe_ms: 219697.74 ms/frame
- candidate_scoring_ms: 21.02 ms/frame
- component_build_ms: 7.74 ms/frame
- local_matching_ms: 2.29 ms/frame

## Top 10 Slowest Frames

- frame 4: 333698.15 ms, tracks=39, detections=38, probes=77
- frame 5: 322444.97 ms, tracks=39, detections=38, probes=77
- frame 3: 317863.68 ms, tracks=39, detections=38, probes=77
- frame 2: 154316.73 ms, tracks=39, detections=39, probes=78
- frame 1: 0.44 ms, tracks=0, detections=39, probes=0

## Top 10 Largest Graph Frames

- frame 2: candidates=1521, tracks=39, detections=39, total_ms=154316.73
- frame 3: candidates=1482, tracks=39, detections=38, total_ms=317863.68
- frame 4: candidates=1482, tracks=39, detections=38, total_ms=333698.15
- frame 5: candidates=1482, tracks=39, detections=38, total_ms=322444.97
- frame 1: candidates=0, tracks=0, detections=39, total_ms=0.44

## Diagnosis

The dominant measured category is `forgetting_probe_ms`. Exact sensitivity scales with one clean GraphNet call plus one perturbed GraphNet call per source and target node. If MOT17-04 frames have many active tracks and detections, this multiplies CVXPY/SCS calls and can dominate runtime.

Caching is exact-preserving for model/checkpoint reuse only; budgeted sensitivity is approximate and should not be mixed with exact controlled metric claims.
