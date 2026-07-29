# Stage 6D 3DMatch-mini Ablation

This is a controlled 3DMatch-mini ablation, not a full 3DMatch benchmark.

- Best sensitivity_topk by retention: max_points=128, k=3, probe_budget_nodes=4, retention=0.1223, accuracy=0.0268.
- Best sensitivity_topk by accuracy: max_points=128, k=3, probe_budget_nodes=4, accuracy=0.0268, retention=0.1223.
- Sensitivity beats random consistently in retention: true.
- Sensitivity beats random consistently in accuracy: false.
- Sensitivity competitive with affinity: false (8/12 retention wins, 4/12 accuracy wins).
- Candidate reduction range for pruned methods: 0.9608 to 0.9941.
- Runtime: 4.1045 seconds.

| max points | k | probe budget | method | pairs | reduction | retention | accuracy | agreement | inlier ratio | runtime ms |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0 | 4 | full_matching | 10 | 0.0000 | 1.0000 | 0.0344 | 1.0000 | 0.0703 | 1.0877 |
| 128 | 0 | 8 | full_matching | 10 | 0.0000 | 1.0000 | 0.0344 | 1.0000 | 0.0703 | 1.1395 |
| 128 | 1 | 4 | affinity_topk | 10 | 0.9872 | 0.0482 | 0.0243 | 0.1525 | 0.0897 | 2.9144 |
| 128 | 1 | 4 | random_topk | 10 | 0.9883 | 0.0305 | 0.0239 | 0.0035 | 0.0308 | 3.2884 |
| 128 | 1 | 4 | sensitivity_topk | 10 | 0.9855 | 0.0530 | 0.0239 | 0.1087 | 0.0867 | 3.5858 |
| 128 | 1 | 8 | affinity_topk | 10 | 0.9872 | 0.0482 | 0.0243 | 0.1525 | 0.0897 | 3.3466 |
| 128 | 1 | 8 | random_topk | 10 | 0.9884 | 0.0204 | 0.0129 | 0.0044 | 0.0241 | 4.0844 |
| 128 | 1 | 8 | sensitivity_topk | 10 | 0.9855 | 0.0530 | 0.0239 | 0.1070 | 0.0879 | 4.1453 |
| 128 | 2 | 4 | affinity_topk | 10 | 0.9761 | 0.1042 | 0.0249 | 0.1886 | 0.0735 | 2.9806 |
| 128 | 2 | 4 | random_topk | 10 | 0.9784 | 0.0168 | 0.0135 | 0.0043 | 0.0282 | 3.3079 |
| 128 | 2 | 4 | sensitivity_topk | 10 | 0.9728 | 0.1018 | 0.0262 | 0.1435 | 0.0833 | 3.4096 |
| 128 | 2 | 8 | affinity_topk | 10 | 0.9761 | 0.1042 | 0.0249 | 0.1886 | 0.0735 | 2.7702 |
| 128 | 2 | 8 | random_topk | 10 | 0.9785 | 0.0311 | 0.0000 | 0.0048 | 0.0277 | 3.2769 |
| 128 | 2 | 8 | sensitivity_topk | 10 | 0.9728 | 0.1018 | 0.0262 | 0.1436 | 0.0835 | 3.2790 |
| 128 | 3 | 4 | affinity_topk | 10 | 0.9650 | 0.1203 | 0.0239 | 0.2395 | 0.0713 | 2.9559 |
| 128 | 3 | 4 | random_topk | 10 | 0.9692 | 0.0315 | 0.0161 | 0.0075 | 0.0297 | 3.4267 |
| 128 | 3 | 4 | sensitivity_topk | 10 | 0.9608 | 0.1223 | 0.0268 | 0.1724 | 0.0756 | 3.8781 |
| 128 | 3 | 8 | affinity_topk | 10 | 0.9650 | 0.1203 | 0.0239 | 0.2395 | 0.0713 | 3.1124 |
| 128 | 3 | 8 | random_topk | 10 | 0.9693 | 0.0161 | 0.0000 | 0.0075 | 0.0273 | 3.6389 |
| 128 | 3 | 8 | sensitivity_topk | 10 | 0.9608 | 0.1223 | 0.0268 | 0.1712 | 0.0757 | 3.4770 |
| 256 | 0 | 4 | full_matching | 10 | 0.0000 | 1.0000 | 0.0240 | 1.0000 | 0.0828 | 5.5731 |
| 256 | 0 | 8 | full_matching | 10 | 0.0000 | 1.0000 | 0.0240 | 1.0000 | 0.0828 | 5.4085 |
| 256 | 1 | 4 | affinity_topk | 10 | 0.9936 | 0.0392 | 0.0182 | 0.1216 | 0.1018 | 10.7858 |
| 256 | 1 | 4 | random_topk | 10 | 0.9941 | 0.0069 | 0.0039 | 0.0022 | 0.0209 | 12.9464 |
| 256 | 1 | 4 | sensitivity_topk | 10 | 0.9927 | 0.0365 | 0.0172 | 0.0926 | 0.1027 | 12.3113 |
| 256 | 1 | 8 | affinity_topk | 10 | 0.9936 | 0.0392 | 0.0182 | 0.1216 | 0.1018 | 10.6118 |
| 256 | 1 | 8 | random_topk | 10 | 0.9941 | 0.0097 | 0.0066 | 0.0019 | 0.0310 | 12.3278 |
| 256 | 1 | 8 | sensitivity_topk | 10 | 0.9927 | 0.0365 | 0.0172 | 0.0926 | 0.1027 | 12.8407 |
| 256 | 2 | 4 | affinity_topk | 10 | 0.9879 | 0.0633 | 0.0250 | 0.1577 | 0.0955 | 10.1538 |
| 256 | 2 | 4 | random_topk | 10 | 0.9892 | 0.0114 | 0.0054 | 0.0022 | 0.0298 | 11.5512 |
| 256 | 2 | 4 | sensitivity_topk | 10 | 0.9862 | 0.0683 | 0.0178 | 0.1249 | 0.0933 | 12.4450 |
| 256 | 2 | 8 | affinity_topk | 10 | 0.9879 | 0.0633 | 0.0250 | 0.1577 | 0.0955 | 9.9810 |
| 256 | 2 | 8 | random_topk | 10 | 0.9892 | 0.0083 | 0.0027 | 0.0020 | 0.0231 | 11.7051 |
| 256 | 2 | 8 | sensitivity_topk | 10 | 0.9862 | 0.0683 | 0.0178 | 0.1249 | 0.0933 | 11.1987 |
| 256 | 3 | 4 | affinity_topk | 10 | 0.9824 | 0.0880 | 0.0216 | 0.1739 | 0.0922 | 9.7556 |
| 256 | 3 | 4 | random_topk | 10 | 0.9845 | 0.0203 | 0.0062 | 0.0049 | 0.0348 | 12.2290 |
| 256 | 3 | 4 | sensitivity_topk | 10 | 0.9799 | 0.0957 | 0.0197 | 0.1484 | 0.0900 | 11.9766 |
| 256 | 3 | 8 | affinity_topk | 10 | 0.9824 | 0.0880 | 0.0216 | 0.1739 | 0.0922 | 10.1411 |
| 256 | 3 | 8 | random_topk | 10 | 0.9846 | 0.0166 | 0.0059 | 0.0037 | 0.0387 | 11.6414 |
| 256 | 3 | 8 | sensitivity_topk | 10 | 0.9799 | 0.0957 | 0.0197 | 0.1484 | 0.0900 | 12.7452 |

## Caveat

- controlled 3DMatch-mini, not full benchmark.