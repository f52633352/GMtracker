# FAPMatcher ScanNet Integration Options

## Option 1: Original GMatcher / QuadTree-style Baseline Available

Current asset availability: False

If available, integrate FAPMatcher as preprocessing/adaptive partitioning:

1. Run the original baseline alone on the same ScanNet pairs.
2. Build the original candidate graph.
3. Use LLM Teacher / ScanNet Student importance only to select forgetting probes.
4. Use diffusion node forgetting and edge forgetting.
5. Measure clean-vs-forgotten sensitivity from the original baseline score/distribution if accessible.
6. Partition by measured sensitivity.
7. Run the original local matcher inside partitions.
8. Aggregate local outputs.
9. Compare original baseline vs original baseline + FAPMatcher under identical protocol.

## Option 2: Only SuperGlue Available

Do not call a SuperGlue filter "FAPMatcher".

Possible route:

1. Build a candidate graph over SuperPoint/SuperGlue candidates.
2. Use SuperGlue confidence as candidate/node affinity input.
3. Run FAPMatcher's full importance -> forgetting -> sensitivity -> partition chain.
4. Use a graph/local matching module after partitioning.
5. Label this as a new SuperGlue-based integration, not original GMatcher reproduction.

## Option 3: No Suitable Baseline Available

Train or fine-tune a ScanNet-specific graph matching backbone before continuing performance claims. The frozen MOT GraphNet adapter is insufficient for original-paper-level ScanNet comparison.
