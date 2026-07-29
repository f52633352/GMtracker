# Recommended Next Path

## Case 1: Strong Paper Claim / Original-Paper-Level Comparison

Required:

- Reproduce the original baseline on each target dataset.
- Use the original or correctly trained checkpoint.
- Run the same evaluation protocol and split.
- Add FAPMatcher to the reproduced baseline.
- Compare against the reproduced baseline under the same protocol.

For ScanNet, this means reproducing a true image-matching backbone path first, then applying FAPMatcher as candidate compression/adaptive partitioning.

## Case 2: Method-Fidelity Paper

Allowed:

- Use Stage 8 strict small-subset results.
- Report them as strict full-fidelity ScanNet-mini evidence.
- State clearly that this is not full ScanNet benchmark reproduction.
- Avoid claims of SOTA, official benchmark, or improvement over the original ScanNet paper.

## Case 3: Improve ScanNet Performance

Recommended:

- Train or fine-tune a ScanNet-specific graph matching backbone.
- Or integrate FAPMatcher with a true image-matching backbone.
- Or reproduce the original GMatcher / SuperGlue / QuadTree pipeline first, then add FAPMatcher as preprocessing or adaptive partitioning.
- Do not continue tuning partition hyperparameters on the weak frozen MOT GraphNet adapter as the main path.
