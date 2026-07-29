# Stage 6C 3DMatch-mini Matching

This is a controlled 3DMatch-mini experiment, not a full 3DMatch benchmark.

- Feature modes: descriptor_official_3dmatch
- GT correspondences/transforms available: true
- Sensitivity minus random retention: 0.0600
- Sensitivity minus random accuracy: 0.0150
- Sensitivity minus affinity retention: 0.0050
- Sensitivity minus affinity accuracy: -0.0073

| method | k | pairs | candidate reduction | retention | accuracy | candidate GT retention | agreement | inlier ratio | runtime ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affinity_topk | 2 | 10 | 0.9879 | 0.0633 | 0.0250 | 0.0663 | 0.1577 | 0.0955 | 9.4925 |
| full_matching | 0 | 10 | 0.0000 | 1.0000 | 0.0240 | 1.0000 | 1.0000 | 0.0828 | 5.3518 |
| random_topk | 2 | 10 | 0.9892 | 0.0083 | 0.0027 | 0.0086 | 0.0020 | 0.0231 | 11.3833 |
| sensitivity_topk | 2 | 10 | 0.9862 | 0.0683 | 0.0178 | 0.0730 | 0.1249 | 0.0933 | 11.5304 |

## Caveat

- controlled 3DMatch-mini, not full benchmark.
- No model was trained and no full 3DMatch benchmark was run.