# Stage 6E Registration-Style Mini Metric

This is a controlled 3DMatch-mini registration-style metric, not an official registration benchmark.

| method | pairs | rotation error deg | translation error m | inlier ratio | recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| affinity_topk | 10 | 16.0255 | 0.3624 | 0.0955 | 0.4000 |
| full_matching | 10 | 30.5873 | 0.6914 | 0.0828 | 0.2000 |
| sensitivity_topk | 10 | 14.3329 | 0.3702 | 0.0933 | 0.4000 |

## Caveat

- SVD uses mini matched correspondences only; no RANSAC or official protocol is claimed.