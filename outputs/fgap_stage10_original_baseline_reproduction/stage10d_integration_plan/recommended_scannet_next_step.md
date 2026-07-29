# Recommended ScanNet Next Step

Recommended option: Option 2 or 3

Reason: Original ScanNet baseline assets are incomplete, so FAPMatcher cannot yet be applied to a reproduced original baseline.

Immediate next work:

1. Locate or add the original ScanNet GMatcher / QuadTree-style code and checkpoint, or choose a legitimate ScanNet image-matching backbone to reproduce.
2. Reproduce that baseline on the recovered valid-pair protocol first.
3. Only then integrate FAPMatcher into that baseline pipeline.
4. Do not continue partition-only tuning on the frozen MOT GraphNet adapter for original-paper-level ScanNet claims.
