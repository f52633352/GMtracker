# Stage 6G 3DMatch Paper-Metric Completion

This is a controlled 3DMatch-mini metric completion run, not a full official 3DMatch benchmark.

- Command: `python experiments\fgap_stage6\run_stage6g_3dmatch_paper_metrics.py --stage6_output_dir outputs\fgap_stage6_3dmatch_all --pairs_manifest D:\coding\C\3dmatch_registration\pairs.jsonl --max_pairs 10 --max_points 256 --methods full_matching random_topk affinity_topk sensitivity_topk --k_values 2 --probe_budget_nodes 8 --tau_inlier 0.10 --tau_fmr 0.05 --tau_rre 15.0 --tau_rte 0.30 --output_dir outputs\fgap_stage6g_3dmatch_paper_metrics`
- Original GMTracker files modified: false
- Data source: `D:\coding\C\3dmatch_registration\pairs.jsonl`
- Pairs evaluated: 10
- GT transforms existed: true
- Exact PIR computable: false
- PIR_proxy used: true
- tau_inlier: 0.1
- tau_fmr: 0.05
- tau_rre: 15.0
- tau_rte: 0.3
- Runtime seconds: 1.29

## Summary

| method | pairs | PIR | PIR_proxy | FMR | IR | RR | RRE | RTE | cand. red. | retention | accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affinity_topk | 10 | NA | 0.0119 | 0.0000 | 0.0145 | 0.4000 | 16.0255 | 0.3624 | 0.9879 | 0.0633 | 0.0250 |
| best_sensitivity_setting | 10 | NA | 0.0084 | 0.0000 | 0.0061 | 0.2000 | 35.7882 | 0.8101 | 0.9608 | 0.1223 | 0.0268 |
| full_matching | 10 | NA | 0.0032 | 0.0000 | 0.0121 | 0.2000 | 30.5873 | 0.6914 | 0.0000 | 1.0000 | 0.0240 |
| random_topk | 10 | NA | 0.0028 | 0.0000 | 0.0043 | 0.0000 | 116.5458 | 2.2155 | 0.9892 | 0.0083 | 0.0027 |
| sensitivity_topk | 10 | NA | 0.0117 | 0.0000 | 0.0131 | 0.4000 | 14.3329 | 0.3702 | 0.9862 | 0.0683 | 0.0178 |

## Diagnostics

- sensitivity_topk vs random_topk: retention delta 0.0600, IR delta 0.0087, RR delta 0.4000.
- sensitivity_topk vs affinity_topk: retention delta 0.0050, IR delta -0.0014, RR delta 0.0000.
- PIR is reported as NA because official patch/superpoint overlap labels were not available locally.
- PIR_proxy is a controlled point-level proxy over retained candidate correspondences.
- RR/RRE/RTE use SVD over predicted correspondences; no network training and no official registration benchmark run were performed.

## Caveat

- controlled 3DMatch-mini metrics, not full official 3DMatch benchmark.