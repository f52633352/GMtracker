# 3DMatch Paper-Metric Alignment

This is a controlled 3DMatch-mini evaluation, not a full 3DMatch benchmark.

- Matching source: `outputs\fgap_stage6_3dmatch_all\stage6c_matching\3dmatch_mini_results.csv`
- Registration source: `outputs\fgap_stage6_3dmatch_all\stage6e_registration\registration_mini_results.csv`
- Collected/computed: RR, RRE, RTE, IR, FMR proxy, candidate reduction, correspondence retention, match accuracy.
- FMR note: uses a controlled proxy because the official 3DMatch FMR protocol was not run.

| method | RR | RRE | RTE | IR | FMR | reduction | retention | accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_matching | 0.2000 | 30.5873 | 0.6914 | 0.0828 | 1.0000 | 0.0000 | 1.0000 | 0.0240 |
| random_topk | NA | NA | NA | 0.0231 | 1.0000 | 0.9892 | 0.0083 | 0.0027 |
| affinity_topk | 0.4000 | 16.0255 | 0.3624 | 0.0955 | 1.0000 | 0.9879 | 0.0633 | 0.0250 |
| sensitivity_topk | 0.4000 | 14.3329 | 0.3702 | 0.0933 | 1.0000 | 0.9862 | 0.0683 | 0.0178 |

## Caveat

- controlled 3DMatch-mini, not full benchmark.