# Stage 19: Metric-Aligned External Baselines

This stage accepts that the exact original ScanNet/3DMatch tracks are not
available locally and evaluates legitimate external baselines under aligned
metric structures.

The main ScanNet target is corrected LoFTR versus FAPMatcher-LoFTR on the same
fixed valid-pair split. MOT17 is skipped. 3DMatch is checked for readiness only
unless the external baseline assets are already runnable.

