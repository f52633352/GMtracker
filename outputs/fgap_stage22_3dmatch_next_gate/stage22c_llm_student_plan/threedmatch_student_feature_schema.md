# 3DMatch Student Feature Schema

- Candidate graph size features: source/target node counts, candidate count, density.
- Confidence features: mean/std/min/max and margin statistics from correspondence scores.
- Geometric features: local edge count, coordinate spread, redundancy/overlap proxies.
- Component features: connected component count and largest component ratio when available.

The MOT and ScanNet students are not reused directly because their feature schemas are task-specific.
