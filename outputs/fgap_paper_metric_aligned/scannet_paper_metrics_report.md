# ScanNet Paper-Metric Alignment

This is a controlled ScanNet-mini evaluation, not an official ScanNet benchmark.

- Descriptor source: `outputs\fgap_stage4d_scannet_descriptor_mini\descriptor_npz`
- Pair list: `external\SuperGluePretrainedNetwork\assets\scannet_sample_pairs_with_gt.txt`
- OpenCV pose estimation available: true
- Pose AUC is best-effort from sample-pair intrinsics/GT pose and method-retained descriptor matches.
- Match Precision and Matching Score use controlled GT-match labels from existing descriptor `.npz` files.

| method | max kpts | k | probe | AUC@5 | AUC@10 | AUC@20 | precision | matching score | reduction | retention | accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random_topk | 128 | 2 | 8 | 0.0000 | 0.0000 | 0.0000 | 0.0037 | 0.0036 | 0.9783 | 0.0239 | 0.0162 |
| affinity_topk | 128 | 2 | 8 | 0.0000 | 0.0000 | 0.0000 | 0.0218 | 0.0198 | 0.9754 | 0.2754 | 0.0823 |
| sensitivity_topk | 128 | 2 | 8 | 0.0000 | 0.0000 | 0.0000 | 0.0238 | 0.0214 | 0.9743 | 0.2472 | 0.1092 |

## Caveat

- controlled ScanNet-mini, not full benchmark.