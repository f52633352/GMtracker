# Paper-Metric-Aligned Controlled FGAP Report

These are small controlled internal subsets, not official benchmarks.

Exact command run: `python experiments\fgap_paper_metrics\collect_paper_metric_tables.py --outputs_root outputs --superglue_root external\SuperGluePretrainedNetwork --output_dir outputs\fgap_paper_metric_aligned`

Original GMTracker source files modified: no.

## MOT Paper Metric Table

| method | sequence | MOTA | IDF1 | HOTA | FP | FN | IDs | MT | ML | Frag | Precision | Recall | reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_full_gm_adapter | MOT17-02 | 0.7231 | 0.8131 | NA | 0.0000 | 319.0000 | 0.0000 | NA | NA | 0.0000 | 1.0000 | 0.7231 | 0.0000 |
| FGAP_adaptive_k_affinity_motion_union | MOT17-02 | 0.7205 | 0.8121 | NA | 0.0000 | 319.0000 | 3.0000 | NA | NA | 0.0000 | 1.0000 | 0.7231 | 0.5497 |
| baseline_full_gm_adapter | MOT17-05 | 0.5315 | 0.5430 | NA | 0.0000 | 195.0000 | 6.0000 | NA | NA | 10.0000 | 1.0000 | 0.5455 | 0.0000 |
| FGAP_adaptive_k_affinity_motion_union | MOT17-05 | 0.5315 | 0.5430 | NA | 0.0000 | 195.0000 | 6.0000 | NA | NA | 10.0000 | 1.0000 | 0.5455 | 0.0493 |
| baseline_full_gm_adapter | MOT17-09 | 0.8125 | 0.8903 | NA | 0.0000 | 66.0000 | 0.0000 | NA | NA | 2.0000 | 1.0000 | 0.8125 | 0.0000 |
| FGAP_adaptive_k_affinity_motion_union | MOT17-09 | 0.8125 | 0.8903 | NA | 0.0000 | 66.0000 | 0.0000 | NA | NA | 2.0000 | 1.0000 | 0.8125 | 0.1244 |
| baseline_full_gm_adapter | MOT17-10 | 0.8649 | 0.8723 | NA | 0.0000 | 127.0000 | 9.0000 | NA | NA | 7.0000 | 1.0000 | 0.8739 | 0.0000 |
| FGAP_adaptive_k_affinity_motion_union | MOT17-10 | 0.8689 | 0.8691 | NA | 0.0000 | 127.0000 | 5.0000 | NA | NA | 7.0000 | 1.0000 | 0.8739 | 0.5969 |
| baseline_full_gm_adapter | OVERALL | 0.7330 | 0.7797 | NA | 0.0000 | 707.0000 | 15.0000 | NA | NA | 19.0000 | 1.0000 | 0.7387 | NA |
| FGAP_adaptive_k_affinity_motion_union | OVERALL | 0.7333 | 0.7786 | NA | 0.0000 | 707.0000 | 14.0000 | NA | NA | 19.0000 | 1.0000 | 0.7387 | NA |

## ScanNet Paper Metric Table

| method | max keypoints | k | probe | AUC@5 | AUC@10 | AUC@20 | MatchPrecision | MatchingScore | reduction | retention | accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_matching | 128 | 0 | 8 | NA | NA | NA | 0.0219 | 0.0219 | 0.0000 | 1.0000 | 0.1214 |
| full_matching | 128 | 0 | 8 | 0.0000 | 0.0000 | 0.0000 | 0.0219 | 0.0219 | 0.0000 | 1.0000 | 0.1214 |
| random_topk | 128 | 2 | 8 | 0.0000 | 0.0000 | 0.0000 | 0.0037 | 0.0036 | 0.9783 | 0.0239 | 0.0162 |
| affinity_topk | 128 | 2 | 8 | 0.0000 | 0.0000 | 0.0000 | 0.0218 | 0.0198 | 0.9754 | 0.2754 | 0.0823 |
| sensitivity_topk | 128 | 2 | 8 | 0.0000 | 0.0000 | 0.0000 | 0.0238 | 0.0214 | 0.9743 | 0.2472 | 0.1092 |
| full_matching | 128 | 0 | 8 | NA | NA | NA | 0.0219 | 0.0219 | 0.0000 | 1.0000 | 0.1214 |

## 3DMatch Paper Metric Table

| method | RR | RRE | RTE | IR | FMR | reduction | retention | accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_matching | 0.2000 | 30.5873 | 0.6914 | 0.0828 | 1.0000 | 0.0000 | 1.0000 | 0.0240 |
| random_topk | NA | NA | NA | 0.0231 | 1.0000 | 0.9892 | 0.0083 | 0.0027 |
| affinity_topk | 0.4000 | 16.0255 | 0.3624 | 0.0955 | 1.0000 | 0.9879 | 0.0633 | 0.0250 |
| sensitivity_topk | 0.4000 | 14.3329 | 0.3702 | 0.0933 | 1.0000 | 0.9862 | 0.0683 | 0.0178 |

## Missing Original-Paper Metric Entries

- MOT: HOTA; MT; ML (Controlled evaluator output is motmetrics-style and does not emit HOTA or mostly-tracked/lost trajectory counts.)
- ScanNet: Official ScanNet/SuperGlue benchmark protocol (Small SuperGlue ScanNet sample pairs only; pose AUC is best-effort from sample metadata and retained descriptor matches.)
- 3DMatch: Official 3DMatch FMR/RR protocol (Stage 6 uses controlled mini pairs and simple SVD registration-style diagnostics, not official full benchmark protocol.)

## Alignment Status

- Fully aligned tasks: none, because all three are controlled mini/internal subsets rather than official benchmark protocols.
- Partially aligned tasks: MOT, ScanNet, 3DMatch.

## Official Direct Comparison Requirements

- MOT: run official MOTChallenge/TrackEval protocol with full submitted tracker outputs to get HOTA, MT, ML, and official leaderboard-style metrics.
- ScanNet: run the full SuperGlue/ScanNet evaluation protocol with official pose AUC and matching definitions.
- 3DMatch: run the official 3DMatch registration/FMR/RR protocol at benchmark scale.

## Caveat

- small controlled subsets, not official benchmarks.