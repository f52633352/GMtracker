# ScanNet Gap Analysis

## Evidence

- SuperGlue sanity on held-out eval: AUC@5=12.7086, AUC@10=25.0397, AUC@20=29.1865, P=79.0432, MS=20.7031.
- Stage8L balanced FAPMatcher: AUC@5/10/20=0.0/0.0/0.0, P/MS=21.875/21.875, Candidate Reduction=0.5.
- GraphNet-vs-SuperGlue diagnostic: mean overlap with SuperGlue matches=0.0260, SuperGlue recall from GraphNet matches=0.1405, mean SuperGlue confidence of GraphNet-selected matches=0.0144.

## Interpretation

The large gap is expected once we separate method-fidelity from original experiment reproduction. The current ScanNet path did not reproduce the original ScanNet graph-matching baseline. It uses a frozen GMTracker/GraphNet backbone, originally configured for MOT-style graph matching, through an external ScanNet keypoint adapter. That adapter produces correspondences with very low overlap with SuperGlue sanity matches, so FAPMatcher is compressing and partitioning a weak ScanNet matching backbone.

Likely causes:

1. The original ScanNet GMatcher / QuadTree-style image matching experiment has not been reproduced locally.
2. The frozen GraphNet checkpoint is MOT-style and not trained or calibrated for ScanNet image matching.
3. The external ScanNet graph adapter does not match the original paper's data distribution or feature construction.
4. Node/edge features are weak or incompatible for ScanNet geometry.
5. Only SuperGlue sample pairs are available locally, not the full ScanNet benchmark.
6. There is no ScanNet-specific GMatcher training/fine-tuning in the current pipeline.
7. FAPMatcher is currently built on a weak ScanNet matching backbone, so partition tuning alone is unlikely to recover original-paper-level AUC.

## Conclusion

If the original ScanNet baseline was not reproduced, the Stage 8 gap is not surprising. The next technical blocker is not only FAPMatcher partitioning; it is the lack of a reproduced or trained ScanNet graph matching backbone.
